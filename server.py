"""C137-RM100 主服务端：HTTP 路由分发、静态 PWA 托管、AG-UI/SSE 事件流与二进制 PCM 语音网关。"""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import queue
import ssl
import threading
import time
from urllib.parse import quote, urlparse

from core import WEB_DIR, agui, speech, webpush_store
from core.runtime import HERDR_ENABLED, RobotRuntime

HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "8080"))
SSL_CERT = os.getenv("SSL_CERT", "").strip()
SSL_KEY = os.getenv("SSL_KEY", "").strip()

MAX_JSON_BYTES = 1 * 1024 * 1024
MAX_AUDIO_BYTES = 20 * 1024 * 1024

STATIC_ASSETS = {
    "/manifest.json": ("manifest.json", "application/manifest+json; charset=utf-8"),
    "/sw.js": ("sw.js", "application/javascript; charset=utf-8"),
    "/icon.svg": ("icon.svg", "image/svg+xml"),
    "/icon-180.png": ("icon-180.png", "image/png"),
    "/icon-192.png": ("icon-192.png", "image/png"),
    "/icon-512.png": ("icon-512.png", "image/png"),
}

runtime = RobotRuntime()


class RobotServerHandler(BaseHTTPRequestHandler):
    """精简路由分发式 HTTP 请求处理器。"""

    def send_cors_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Expose-Headers", "X-Emotion, X-User-Text, X-TTS-Engine")

    def send_json(self, code: int, payload: dict):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_cors_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_json_error(self, code: int, msg: str):
        self.send_json(code, {"error": msg})

    def send_empty_ok(self):
        self.send_response(200)
        self.send_cors_headers()
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", "0")
        self.send_header("X-Emotion", "normal")
        self.send_header("Connection", "close")
        self.end_headers()

    def _read_body(self, max_bytes: int) -> bytes | None:
        raw_len = self.headers.get("Content-Length", "0")
        try:
            content_len = max(0, int(raw_len))
        except ValueError:
            self.send_json_error(400, "invalid Content-Length")
            return None
        if content_len > max_bytes:
            self.send_json_error(413, f"payload too large (max {max_bytes} bytes)")
            return None
        return self.rfile.read(content_len) if content_len > 0 else b""

    def _read_json(self) -> dict | None:
        raw = self._read_body(MAX_JSON_BYTES)
        if raw is None:
            return None
        try:
            data = json.loads(raw.decode("utf-8") or "{}")
        except Exception as e:
            self.send_json_error(400, f"invalid json: {e}")
            return None
        if not isinstance(data, dict):
            self.send_json_error(400, "json body must be an object")
            return None
        return data

    def _serve_file(self, fpath: str, ctype: str, no_cache: bool = False):
        if not os.path.exists(fpath):
            self.send_json_error(404, f"{os.path.basename(fpath)} not found")
            return
        with open(fpath, "rb") as f:
            body = f.read()
        self.send_response(200)
        self.send_cors_headers()
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        if no_cache:
            self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(body)

    def _serve_sse_stream(self, client_q: queue.Queue, initial_line: bytes, cleanup_fn):
        self.send_response(200)
        self.send_cors_headers()
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        try:
            self.wfile.write(initial_line)
            self.wfile.flush()
            while True:
                try:
                    msg = client_q.get(timeout=15.0)
                    self.wfile.write(f"data: {msg}\n\n".encode("utf-8"))
                except queue.Empty:
                    self.wfile.write(b": ping\n\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            cleanup_fn(client_q)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_cors_headers()
        self.end_headers()

    def do_GET(self):
        path = urlparse(self.path).path
        if path in STATIC_ASSETS:
            fname, ctype = STATIC_ASSETS[path]
            self._serve_file(os.path.join(WEB_DIR, fname), ctype, no_cache=(fname == "sw.js"))
            return

        if path in ("/", "/index.html", "/test.html"):
            html_path = os.path.join(WEB_DIR, "index.html")
            if not os.path.exists(html_path):
                html_path = os.path.join(WEB_DIR, "test.html")
            self._serve_file(html_path, "text/html; charset=utf-8", no_cache=True)
            return

        get_json_routes = {
            "/debug/tools": lambda: {"items": runtime.get_tool_history()},
            "/chat/history": lambda: {"items": runtime.get_chat_history()},
            "/push/config": webpush_store.get_config,
            "/agent/info": runtime.get_agent_status,
        }
        handler = get_json_routes.get(path)
        if handler is not None:
            self.send_json(200, handler())
            return

        if path == "/agui/events":
            client_q = runtime.agui_bus.subscribe()
            snap = json.dumps(runtime.build_state_snapshot(), ensure_ascii=False)
            self._serve_sse_stream(client_q, f"data: {snap}\n\n".encode("utf-8"), runtime.agui_bus.unsubscribe)
            return

        if path == "/events":
            client_q = runtime.subscribe_legacy_sse()
            self._serve_sse_stream(client_q, b": connected\n\n", runtime.unsubscribe_legacy_sse)
            return

        self.send_json_error(404, "not found")

    def do_POST(self):
        path = urlparse(self.path).path
        if path == "/chat":
            self._handle_chat_audio()
            return

        post_routes = {
            "/tts": self._handle_tts,
            "/chat/text": self._handle_chat_text,
            "/chat/clear": self._handle_chat_clear,
            "/push/subscribe": self._handle_push_subscribe,
            "/push/unsubscribe": self._handle_push_unsubscribe,
            "/push/test": self._handle_push_test,
            "/agent/switch": self._handle_agent_switch,
            "/agui/permission": self._handle_agui_permission,
        }
        handler = post_routes.get(path)
        if handler is not None:
            handler()
            return

        self.send_json_error(404, "not found")

    def _stream_agent_audio(self, user_text: str, t0: float):
        cancel_event = threading.Event()
        headers_sent = False
        emotion_box, emotion_ready, sentence_q, emit_emotion, finish_turn = runtime.start_tracked_turn(
            user_text, cancel_event=cancel_event
        )
        try:
            emotion_ready.wait(timeout=30.0)
            emit_emotion()

            self.send_response(200)
            self.send_cors_headers()
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("X-Emotion", emotion_box["emotion"])
            self.send_header("X-User-Text", quote(user_text))
            self.send_header("Connection", "close")
            self.end_headers()
            headers_sent = True

            first_audio_sent = False
            total_bytes = 0
            reply_parts = []
            while True:
                seg = sentence_q.get()
                if seg is None:
                    break
                reply_parts.append(seg)
                t_seg = time.time()
                pcm_chunk, engine = speech.synth_pcm_with_fallback(seg, speech.DEFAULT_VOICE)
                if pcm_chunk:
                    self.wfile.write(pcm_chunk)
                    self.wfile.flush()
                    total_bytes += len(pcm_chunk)
                    if not first_audio_sent:
                        first_audio_sent = True
                        print(f"[Chat] 首句出声 TTFA: {time.time() - t0:.2f}s [{engine}] | 首句: 「{seg}」({len(pcm_chunk)}B)")
                    else:
                        print(f"[Chat] 续句推送 ({time.time() - t_seg:.2f}s) [{engine}]: 「{seg}」({len(pcm_chunk)}B)")

            finish_turn("".join(reply_parts))
            print(f"[Chat] 流式结束 | 总耗时: {time.time() - t0:.2f}s | 总音频: {total_bytes} bytes\n")
        except (BrokenPipeError, ConnectionResetError):
            cancel_event.set()
            finish_turn("", error_msg="client disconnected")
            raise
        except Exception as e:
            cancel_event.set()
            finish_turn("", error_msg=str(e))
            if not headers_sent:
                self.send_json_error(500, str(e))
            else:
                print(f"[Chat] 流式推送异常: {e}")

    def _handle_tts(self):
        data = self._read_json()
        if data is None:
            return
        try:
            text = str(data.get("text", "")).strip()
            voice = str(data.get("voice", speech.DEFAULT_VOICE)).strip() or speech.DEFAULT_VOICE
            if not text:
                return self.send_json_error(400, "text is required")
            pcm_data, engine = speech.synth_pcm_with_fallback(text, voice)
            self.send_response(200)
            self.send_cors_headers()
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(pcm_data)))
            self.send_header("X-Emotion", "happy")
            self.send_header("X-TTS-Engine", engine)
            self.end_headers()
            self.wfile.write(pcm_data)
        except BrokenPipeError:
            pass
        except Exception as e:
            self.send_json_error(500, str(e))

    def _handle_chat_text(self):
        t0 = time.time()
        data = self._read_json()
        if data is None:
            return
        try:
            user_text = speech.apply_hotwords(str(data.get("text", "")).strip())
            want_audio = bool(data.get("audio", False))
            if not user_text:
                return self.send_json_error(400, "text is required")

            print(f"[Chat/Text] 输入: {user_text} (audio={want_audio})")
            if want_audio:
                self._stream_agent_audio(user_text, t0)
                return

            emotion_box, emotion_ready, sentence_q, emit_emotion, finish_turn = runtime.start_tracked_turn(user_text)
            emotion_ready.wait(timeout=30.0)
            emit_emotion()
            chunks = []
            while True:
                seg = sentence_q.get()
                if seg is None:
                    break
                chunks.append(seg)
            reply_text = "".join(chunks).strip()
            finish_turn(reply_text)

            self.send_json(200, {
                "user_text": user_text,
                "emotion": emotion_box["emotion"],
                "reply": reply_text,
                "elapsed_sec": round(time.time() - t0, 2),
            })
        except BrokenPipeError:
            print("[Chat/Text] 客户端提前断开连接")
        except Exception as e:
            self.send_json_error(500, str(e))

    def _handle_chat_audio(self):
        raw_body = self._read_body(MAX_AUDIO_BYTES)
        if raw_body is None:
            return
        if len(raw_body) < 44:
            self.send_json_error(400, "invalid wav audio")
            return

        t0 = time.time()
        try:
            user_text = speech.transcribe_wav(raw_body)
            print(f"[Chat] ASR ({time.time() - t0:.2f}s): {user_text}")
            if not user_text:
                print("[Chat] 识别为空，静默忽略\n")
                self.send_empty_ok()
                return
            self._stream_agent_audio(user_text, t0)
        except (BrokenPipeError, ConnectionResetError):
            print("[Chat] 客户端提前断开连接")
        except Exception as e:
            print(f"[Chat] Error: {e}")
            self.send_json_error(500, str(e))

    def _handle_chat_clear(self):
        runtime.clear_chat()
        self.send_json(200, {"ok": True})

    def _handle_push_subscribe(self):
        data = self._read_json()
        if data is None:
            return
        try:
            sub = data.get("subscription") if isinstance(data.get("subscription"), dict) else data
            cnt = webpush_store.save_subscription(
                sub,
                notify_types=data.get("notify_types", "all"),
                skip_if_focused=data.get("skip_if_focused", True),
            )
            self.send_json(200, {"ok": True, "subscriptionCount": cnt})
        except ValueError as e:
            self.send_json_error(400, str(e))
        except Exception as e:
            self.send_json_error(500, str(e))

    def _handle_push_unsubscribe(self):
        data = self._read_json()
        if data is None:
            return
        try:
            cnt = webpush_store.remove_subscription(data.get("endpoint", ""))
            self.send_json(200, {"ok": True, "subscriptionCount": cnt})
        except Exception as e:
            self.send_json_error(500, str(e))

    def _handle_push_test(self):
        data = self._read_json()
        if data is None:
            return
        try:
            result = webpush_store.send_test_push(
                endpoint=data.get("endpoint", ""),
                body=data.get("body", ""),
            )
            self.send_json(200 if result.get("ok") else 400, result)
        except Exception as e:
            self.send_json_error(500, str(e))

    def _handle_agent_switch(self):
        data = self._read_json()
        if data is None:
            return
        try:
            status = runtime.switch_agent_driver(data)
            self.send_json(200, {"ok": True, **status})
        except ValueError as e:
            self.send_json_error(400, str(e))
        except Exception as e:
            self.send_json_error(500, str(e))

    def _handle_agui_permission(self):
        data = self._read_json()
        if data is None:
            return
        try:
            perm_id = str(data.get("permissionId", "")).strip()
            allow = bool(data.get("allow", False))
            option_id = str(data.get("optionId", "")).strip()
            if not perm_id:
                return self.send_json_error(400, "permissionId is required")
            ag = runtime.get_agent()
            ok = ag.resolve_permission(perm_id, allow=allow, option_id=option_id) if hasattr(ag, "resolve_permission") else False
            if not ok:
                return self.send_json_error(404, "permission request not found or expired")
            runtime.agui_bus.emit(agui.custom("c137:permission_resolved", {"permissionId": perm_id, "allow": allow}))
            self.send_json(200, {"ok": True})
        except Exception as e:
            self.send_json_error(500, str(e))

    def log_message(self, format, *args):
        print(f"[HTTP] {self.address_string()} - {format % args}")


def main():
    speech.init_models()
    webpush_store.init_webpush()
    if HERDR_ENABLED:
        threading.Thread(target=runtime.herdr_monitor_loop, daemon=True).start()
        print("[Herdr] 后台状态监控已启动 (2.5s 轮询)")

    server = ThreadingHTTPServer((HOST, PORT), RobotServerHandler)
    scheme = "http"
    if SSL_CERT and SSL_KEY:
        if os.path.exists(SSL_CERT) and os.path.exists(SSL_KEY):
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ctx.load_cert_chain(certfile=SSL_CERT, keyfile=SSL_KEY)
            server.socket = ctx.wrap_socket(server.socket, server_side=True)
            scheme = "https"
        else:
            print(f"[SSL] 警告：未找到证书或私钥 ({SSL_CERT}, {SSL_KEY})，已回退为 HTTP")
    elif SSL_CERT or SSL_KEY:
        print("[SSL] 警告：SSL_CERT 与 SSL_KEY 需同时配置，已回退为 HTTP")

    print(f"Robot streaming server running on {scheme}://{HOST}:{PORT}")
    print(f"Web console: {scheme}://127.0.0.1:{PORT}/")
    print(f"[Agent] 内核驱动: {runtime.get_agent_status()}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        runtime.close()
        server.server_close()


if __name__ == "__main__":
    main()
