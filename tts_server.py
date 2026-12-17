import asyncio
import io
import json
import os
import queue
import re
import ssl
import subprocess
import threading
import time
import wave
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import quote, urlparse

import numpy as np
import sherpa_onnx

try:
    import edge_tts
except ImportError:
    edge_tts = None

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# ================= 0. 零依赖加载 .env =================
def load_env_file(env_path: str):
    if not os.path.exists(env_path):
        print(f"[ENV] 未找到 {env_path}，使用默认配置或系统环境变量")
        return
    with open(env_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            os.environ.setdefault(key, val)
    print(f"[ENV] 已加载配置: {env_path}")


load_env_file(os.path.join(BASE_DIR, ".env"))

import herdr_bridge
import webpush_store
from agent import VoiceAgent

# ================= 1. 基础配置 =================
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "8080"))
SSL_CERT = os.getenv("SSL_CERT", "").strip()
SSL_KEY = os.getenv("SSL_KEY", "").strip()
DEFAULT_VOICE = os.getenv("DEFAULT_VOICE", "zh-CN-XiaoxiaoNeural")
TTS_PRIMARY = os.getenv("TTS_PRIMARY", "melo").lower()
HERDR_ENABLED = os.getenv("HERDR_ENABLED", "true").lower() == "true"

ASR_MODEL_DIR = os.path.join(BASE_DIR, "models/sherpa-onnx-paraformer-zh-int8-2025-10-07")
PARAFORMER_MODEL = os.path.join(ASR_MODEL_DIR, "model.int8.onnx")
PARAFORMER_TOKENS = os.path.join(ASR_MODEL_DIR, "tokens.txt")
ASR_CPU_THREADS = int(os.getenv("ASR_CPU_THREADS", "4"))

TTS_MODEL_DIR = os.path.join(BASE_DIR, "models/vits-melo-tts-zh_en")
TTS_CPU_THREADS = int(os.getenv("TTS_CPU_THREADS", "4"))
TTS_LOCAL_SPEED = float(os.getenv("TTS_LOCAL_SPEED", "1.05"))
EDGE_TTS_TIMEOUT = float(os.getenv("EDGE_TTS_TIMEOUT", "4.0"))

HOTWORD_REPLACE = {
    "小爱": "小艾",
    "一二三二": "ESP32",
    "赫德": "herdr",
    "喝的": "herdr",
    "喝了": "herdr",
    "黑的": "herdr",
    "赫德尔": "herdr",
}

SYSTEM_PROMPT = os.getenv(
    "SYSTEM_PROMPT",
    "你是一个桌面小机器人助手，负责帮用户查看和控制 Herdr 中的 Coding Agent。"
    "规则1：用户问当前状态或进度时，直接根据【当前 Herdr 实时状态】作答，不要说“正在查看”，严禁调用 herdr_send_keys 或 herdr_prompt_agent。"
    "规则2：需要读取详细输出、派发任务或发送按键时，直接发起 tool_calls，target 必须优先传 pane_id（如 w2:p1），不要传 agy 等类型名。"
    "规则3：最终回复必须口语化、严格控制在40字以内，不要输出任何 XML/Markdown/代码，并在最开头加上 [normal]、[happy] 或 [thinking] 之一。",
)

asr_recognizer = None
local_tts_engine = None
asr_lock = threading.Lock()
tts_lock = threading.Lock()
sse_clients: list[queue.Queue] = []
sse_lock = threading.Lock()

# 最近 30 条工具调用历史（供 GET /debug/tools 回溯）
tool_history: deque[dict] = deque(maxlen=30)
tool_history_lock = threading.Lock()

# 最近 60 条对话历史（供 GET /chat/history 回溯）
chat_history: deque[dict] = deque(maxlen=60)
chat_history_lock = threading.Lock()
chat_seq = 0


# ================= 2. SSE 广播与工具调用追踪 =================
def append_chat_history(role: str, text: str, emotion: str = "normal", source: str = "chat") -> dict:
    global chat_seq
    with chat_history_lock:
        chat_seq += 1
        entry = {
            "id": chat_seq,
            "role": role,
            "text": text,
            "emotion": emotion,
            "source": source,
            "ts": time.strftime("%H:%M"),
            "timestamp": int(time.time() * 1000),
        }
        chat_history.append(entry)
        return dict(entry)


def broadcast_sse(event_data: dict):
    msg = json.dumps(event_data, ensure_ascii=False)
    with sse_lock:
        for q in list(sse_clients):
            try:
                q.put_nowait(msg)
            except queue.Full:
                pass


def handle_tool_event(ev: dict):
    with tool_history_lock:
        call_id = ev.get("call_id")
        updated = False
        if call_id:
            for item in tool_history:
                if item.get("call_id") == call_id:
                    item.update(ev)
                    updated = True
                    break
        if not updated:
            tool_history.append(dict(ev))
    broadcast_sse({"type": "tool_call", **ev})


# ================= 3. 组装通用 VoiceAgent =================
voice_agent = VoiceAgent(
    base_url=os.getenv("LLM_BASE_URL", "https://api.siliconflow.cn/v1"),
    api_key=os.getenv("LLM_API_KEY", ""),
    model=os.getenv("LLM_MODEL", "Qwen/Qwen2.5-7B-Instruct"),
    system_prompt=SYSTEM_PROMPT,
    temperature=float(os.getenv("LLM_TEMPERATURE", "0.7")),
    max_tokens=int(os.getenv("LLM_MAX_TOKENS", "150")),
    max_history=int(os.getenv("MAX_HISTORY", "12")),
    max_tool_steps=int(os.getenv("MAX_TOOL_STEPS", "2")),
    on_tool_event=handle_tool_event,
)


def _herdr_context_provider() -> str:
    agents = herdr_bridge.get_snapshot_agents()
    if not agents:
        return "【当前 Herdr 实时状态】\n当前没有运行中的 Agent。"
    lines = [
        f"- 项目:{a['workspace']} | Agent:{a['agent']} | pane_id:{a['pane_id']} | 状态:{a['status']}"
        for a in agents
    ]
    return "【当前 Herdr 实时状态】\n" + "\n".join(lines)


if HERDR_ENABLED:
    voice_agent.register_tools(herdr_bridge.HERDR_TOOLS, herdr_bridge.execute_tool)
    voice_agent.add_context_provider(_herdr_context_provider)


def herdr_monitor_loop():
    last_states: dict[str, str] = {}
    initialized = False

    while True:
        try:
            agents = herdr_bridge.get_snapshot_agents()
            current_ids = set()
            for a in agents:
                pid = a["pane_id"]
                status = a["status"]
                current_ids.add(pid)

                if initialized:
                    prev = last_states.get(pid)
                    if status == "blocked" and prev != "blocked":
                        text = f"{a['workspace']} 的 {a['agent']} 卡住了，等你确认。"
                        print(f"[Herdr Alert] {text} ({pid})")
                        entry = append_chat_history("assistant", text, emotion="thinking", source="herdr_alert")
                        broadcast_sse({"type": "herdr_alert", "emotion": "thinking", "text": text, "pane_id": pid, **entry})
                        webpush_store.dispatch_herdr_alert_async("blocked", text, "thinking", pid)
                    elif prev == "working" and status in ("done", "idle"):
                        text = f"{a['workspace']} 的 {a['agent']} 已经跑完了。"
                        print(f"[Herdr Alert] {text} ({pid})")
                        entry = append_chat_history("assistant", text, emotion="happy", source="herdr_alert")
                        broadcast_sse({"type": "herdr_alert", "emotion": "happy", "text": text, "pane_id": pid, **entry})
                        webpush_store.dispatch_herdr_alert_async("done", text, "happy", pid)

                last_states[pid] = status

            for gone in list(last_states.keys()):
                if gone not in current_ids:
                    del last_states[gone]
            initialized = True
        except Exception as e:
            print(f"[Herdr Monitor] Error: {e}")

        time.sleep(2.5)


# ================= 4. 初始化本地 ASR 与本地 TTS =================
def init_models():
    global asr_recognizer, local_tts_engine

    if asr_recognizer is None:
        if not os.path.exists(PARAFORMER_MODEL) or not os.path.exists(PARAFORMER_TOKENS):
            raise FileNotFoundError(f"未找到 Paraformer 模型文件: {PARAFORMER_MODEL}")

        print("[ASR] 正在加载 Paraformer-zh (int8)...")
        asr_recognizer = sherpa_onnx.OfflineRecognizer.from_paraformer(
            paraformer=PARAFORMER_MODEL,
            tokens=PARAFORMER_TOKENS,
            num_threads=ASR_CPU_THREADS,
            decoding_method="greedy_search",
            provider="cpu",
        )
        print("[ASR] 加载完成")

    if local_tts_engine is None:
        model_path = os.path.join(TTS_MODEL_DIR, "model.onnx")
        lexicon_path = os.path.join(TTS_MODEL_DIR, "lexicon.txt")
        tokens_path = os.path.join(TTS_MODEL_DIR, "tokens.txt")
        dict_dir = os.path.join(TTS_MODEL_DIR, "dict")

        if not os.path.exists(model_path):
            print(f"[TTS] 警告：未找到本地模型 {model_path}，将回退使用线上 Edge-TTS")
            return

        fst_candidates = ["phone.fst", "date.fst", "number.fst"]
        existing_fsts = [
            os.path.join(TTS_MODEL_DIR, f)
            for f in fst_candidates
            if os.path.exists(os.path.join(TTS_MODEL_DIR, f))
        ]

        print("[TTS] 正在预加载本地引擎 MeloTTS (zh_en)...")
        tts_config = sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(
                vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                    model=model_path,
                    lexicon=lexicon_path,
                    tokens=tokens_path,
                    dict_dir=dict_dir if os.path.isdir(dict_dir) else "",
                ),
                provider="cpu",
                num_threads=TTS_CPU_THREADS,
            ),
            rule_fsts=",".join(existing_fsts),
            max_num_sentences=1,
        )
        local_tts_engine = sherpa_onnx.OfflineTts(tts_config)
        print(f"[TTS] 本地引擎加载完成 (原生采样率: {local_tts_engine.sample_rate}Hz, 主引擎: {TTS_PRIMARY}, Herdr: {HERDR_ENABLED})")


# ================= 5. 本地 ASR 与双引擎 TTS =================
def apply_hotwords(text: str) -> str:
    for wrong, right in HOTWORD_REPLACE.items():
        if wrong in text:
            text = text.replace(wrong, right)
    return text


def _decode_wav_to_16k_mono(wav_bytes: bytes) -> np.ndarray:
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as w:
            nchannels = w.getnchannels()
            sampwidth = w.getsampwidth()
            framerate = w.getframerate()
            frames = w.readframes(w.getnframes())
        if not frames:
            return np.empty(0, dtype=np.float32)
        if sampwidth == 2:
            audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        elif sampwidth == 1:
            audio = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        elif sampwidth == 4:
            audio = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0
        else:
            raise ValueError(f"unsupported sampwidth={sampwidth}")
        if nchannels > 1:
            valid = (audio.size // nchannels) * nchannels
            if valid == 0:
                return np.empty(0, dtype=np.float32)
            audio = audio[:valid].reshape(-1, nchannels).mean(axis=1)
        if framerate != 16000 and audio.size > 0:
            target_len = max(1, int(audio.size * 16000 / framerate))
            x_old = np.linspace(0.0, 1.0, audio.size, endpoint=False)
            x_new = np.linspace(0.0, 1.0, target_len, endpoint=False)
            audio = np.interp(x_new, x_old, audio).astype(np.float32)
        return audio
    except (wave.Error, ValueError):
        proc = subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error",
                "-i", "pipe:0", "-f", "s16le", "-acodec", "pcm_s16le",
                "-ar", "16000", "-ac", "1", "pipe:1",
            ],
            input=wav_bytes,
            capture_output=True,
            check=True,
            timeout=5,
        )
        pcm = proc.stdout
        pcm = pcm[: len(pcm) - (len(pcm) % 2)]
        if not pcm:
            return np.empty(0, dtype=np.float32)
        return np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0


def transcribe_wav(wav_bytes: bytes) -> str:
    if asr_recognizer is None:
        raise RuntimeError("ASR recognizer not initialized")
    audio = _decode_wav_to_16k_mono(wav_bytes)
    if audio.size == 0:
        return ""

    audio = audio - np.mean(audio)
    peak = float(np.max(np.abs(audio)))
    if peak > 1e-4:
        audio = audio / peak * 0.85

    with asr_lock:
        stream = asr_recognizer.create_stream()
        stream.accept_waveform(16000, audio)
        asr_recognizer.decode_stream(stream)
        text = stream.result.text.strip()
    return apply_hotwords(text)


async def _synth_edge_tts(text: str, voice: str) -> bytes:
    if edge_tts is None:
        raise RuntimeError("edge_tts not installed")
    mp3_buf = bytearray()
    communicate = edge_tts.Communicate(text=text, voice=voice)
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            mp3_buf.extend(chunk["data"])
    if not mp3_buf:
        raise RuntimeError("Edge-TTS returned empty audio")

    proc = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-i", "pipe:0", "-f", "s16le", "-acodec", "pcm_s16le",
            "-ar", "16000", "-ac", "1", "pipe:1",
        ],
        input=bytes(mp3_buf),
        capture_output=True,
        check=True,
        timeout=5,
    )
    return proc.stdout


def synth_local_melo(text: str) -> bytes:
    if local_tts_engine is None or not text:
        return b""
    with tts_lock:
        audio = local_tts_engine.generate(text, sid=0, speed=TTS_LOCAL_SPEED)
    samples = np.asarray(audio.samples, dtype=np.float32)
    if samples.size == 0:
        return b""

    src_sr = audio.sample_rate
    if src_sr != 16000:
        target_len = int(samples.size * 16000 / src_sr)
        x_old = np.linspace(0.0, 1.0, samples.size, endpoint=False)
        x_new = np.linspace(0.0, 1.0, target_len, endpoint=False)
        samples = np.interp(x_new, x_old, samples).astype(np.float32)

    pcm_int16 = np.clip(samples * 32767.0, -32768, 32767).astype(np.int16)
    return pcm_int16.tobytes()


def synth_pcm_with_fallback(text: str, voice: str = DEFAULT_VOICE) -> tuple[bytes, str]:
    text = re.sub(r"<tool_call>[\s\S]*?</tool_call>", "", text)
    text = re.sub(r"<[^>]+>", "", text).strip()
    if not text:
        return b"", "none"
    if TTS_PRIMARY == "melo" and local_tts_engine is not None:
        pcm = synth_local_melo(text)
        if pcm:
            return pcm, "melo"
    try:
        pcm = asyncio.run(asyncio.wait_for(_synth_edge_tts(text, voice), timeout=EDGE_TTS_TIMEOUT))
        if pcm:
            return pcm, "edge"
        raise RuntimeError("Empty PCM from Edge-TTS")
    except Exception as e:
        print(f"[TTS Fallback] Edge-TTS 失败 ({type(e).__name__}: {e}) -> 降级本地 MeloTTS")
        if local_tts_engine is not None:
            return synth_local_melo(text), "melo"
        return b"", "failed"


# ================= 6. HTTP 路由处理 =================
class RobotServerHandler(BaseHTTPRequestHandler):
    def send_cors_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Expose-Headers", "X-Emotion, X-User-Text, X-TTS-Engine")

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_cors_headers()
        self.end_headers()

    def do_GET(self):
        path = urlparse(self.path).path
        static_files = {
            "/manifest.json": ("manifest.json", "application/manifest+json; charset=utf-8"),
            "/sw.js": ("sw.js", "application/javascript; charset=utf-8"),
            "/icon.svg": ("icon.svg", "image/svg+xml"),
            "/icon-180.png": ("icon-180.png", "image/png"),
            "/icon-192.png": ("icon-192.png", "image/png"),
            "/icon-512.png": ("icon-512.png", "image/png"),
        }
        if path in static_files:
            fname, ctype = static_files[path]
            fpath = os.path.join(BASE_DIR, fname)
            if not os.path.exists(fpath):
                self.send_json_error(404, f"{fname} not found")
                return
            with open(fpath, "rb") as f:
                body = f.read()
            self.send_response(200)
            self.send_cors_headers()
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            if fname == "sw.js":
                self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(body)
            return

        if path == "/debug/tools":
            with tool_history_lock:
                items = list(tool_history)
            body = json.dumps({"items": items}, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_cors_headers()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if path == "/chat/history":
            with chat_history_lock:
                items = list(chat_history)
            self.send_json(200, {"items": items})
            return

        if path == "/push/config":
            self.send_json(200, webpush_store.get_config())
            return

        if path == "/events":
            self.send_response(200)
            self.send_cors_headers()
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()

            client_q: queue.Queue = queue.Queue(maxsize=20)
            with sse_lock:
                sse_clients.append(client_q)
            try:
                self.wfile.write(b": connected\n\n")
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
                with sse_lock:
                    if client_q in sse_clients:
                        sse_clients.remove(client_q)
            return

        if path in ("/", "/index.html", "/test.html"):
            html_path = os.path.join(BASE_DIR, "index.html")
            if not os.path.exists(html_path):
                html_path = os.path.join(BASE_DIR, "test.html")
            if not os.path.exists(html_path):
                self.send_json_error(404, "index.html / test.html not found")
                return
            with open(html_path, "rb") as f:
                body = f.read()
            self.send_response(200)
            self.send_cors_headers()
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(body)
            return

        self.send_json_error(404, "not found")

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

    def _stream_agent_audio(self, user_text: str, t0: float):
        """公共方法：将 Agent 流式输出实时合成为 PCM 并推给客户端"""
        user_entry = append_chat_history("user", user_text)
        broadcast_sse({"type": "chat_message", **user_entry})

        cancel_event = threading.Event()
        headers_sent = False
        emotion_box, emotion_ready, sentence_q = voice_agent.start_chat(
            user_text, cancel_event=cancel_event
        )
        try:
            emotion_ready.wait(timeout=30.0)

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
                pcm_chunk, engine = synth_pcm_with_fallback(seg, DEFAULT_VOICE)
                if pcm_chunk:
                    self.wfile.write(pcm_chunk)
                    self.wfile.flush()
                    total_bytes += len(pcm_chunk)
                    if not first_audio_sent:
                        first_audio_sent = True
                        print(f"[Chat] 首句出声 TTFA: {time.time() - t0:.2f}s [{engine}] | 首句: 「{seg}」({len(pcm_chunk)}B)")
                    else:
                        print(f"[Chat] 续句推送 ({time.time() - t_seg:.2f}s) [{engine}]: 「{seg}」({len(pcm_chunk)}B)")

            full_reply = "".join(reply_parts).strip()
            if full_reply:
                ai_entry = append_chat_history("assistant", full_reply, emotion=emotion_box["emotion"])
                broadcast_sse({
                    "type": "llm_reply",
                    "emotion": emotion_box["emotion"],
                    "text": full_reply,
                    "id": ai_entry["id"],
                    "ts": ai_entry["ts"],
                    "timestamp": ai_entry["timestamp"],
                })
            print(f"[Chat] 流式结束 | 总耗时: {time.time() - t0:.2f}s | 总音频: {total_bytes} bytes\n")
        except (BrokenPipeError, ConnectionResetError):
            cancel_event.set()
            raise
        except Exception as e:
            cancel_event.set()
            if not headers_sent:
                self.send_json_error(500, str(e))
            else:
                print(f"[Chat] 流式推送异常: {e}")

    def do_POST(self):
        path = urlparse(self.path).path
        content_len = int(self.headers.get("Content-Length", "0"))
        raw_body = self.rfile.read(content_len) if content_len > 0 else b""

        if path == "/tts":
            try:
                data = json.loads(raw_body.decode("utf-8"))
                text = str(data.get("text", "")).strip()
                voice = str(data.get("voice", DEFAULT_VOICE)).strip() or DEFAULT_VOICE
                if not text:
                    return self.send_json_error(400, "text is required")
                pcm_data, engine = synth_pcm_with_fallback(text, voice)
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
            return

        if path == "/chat/text":
            t0 = time.time()
            try:
                data = json.loads(raw_body.decode("utf-8"))
                user_text = apply_hotwords(str(data.get("text", "")).strip())
                want_audio = bool(data.get("audio", False))
                if not user_text:
                    return self.send_json_error(400, "text is required")

                print(f"[Chat/Text] 输入: {user_text} (audio={want_audio})")

                if want_audio:
                    self._stream_agent_audio(user_text, t0)
                    return

                user_entry = append_chat_history("user", user_text)
                broadcast_sse({"type": "chat_message", **user_entry})

                emotion_box, emotion_ready, sentence_q = voice_agent.start_chat(user_text)
                emotion_ready.wait(timeout=30.0)
                chunks = []
                while True:
                    seg = sentence_q.get()
                    if seg is None:
                        break
                    chunks.append(seg)

                reply_text = "".join(chunks).strip()
                if reply_text:
                    ai_entry = append_chat_history("assistant", reply_text, emotion=emotion_box["emotion"])
                    broadcast_sse({
                        "type": "llm_reply",
                        "emotion": emotion_box["emotion"],
                        "text": reply_text,
                        "id": ai_entry["id"],
                        "ts": ai_entry["ts"],
                        "timestamp": ai_entry["timestamp"],
                    })

                resp_body = json.dumps(
                    {
                        "user_text": user_text,
                        "emotion": emotion_box["emotion"],
                        "reply": reply_text,
                        "elapsed_sec": round(time.time() - t0, 2),
                    },
                    ensure_ascii=False,
                ).encode("utf-8")

                self.send_response(200)
                self.send_cors_headers()
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(resp_body)))
                self.end_headers()
                self.wfile.write(resp_body)
            except BrokenPipeError:
                print("[Chat/Text] 客户端提前断开连接")
            except Exception as e:
                self.send_json_error(500, str(e))
            return

        if path == "/push/subscribe":
            try:
                data = json.loads(raw_body.decode("utf-8") or "{}")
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
            return

        if path == "/push/unsubscribe":
            try:
                data = json.loads(raw_body.decode("utf-8") or "{}")
                cnt = webpush_store.remove_subscription(data.get("endpoint", ""))
                self.send_json(200, {"ok": True, "subscriptionCount": cnt})
            except Exception as e:
                self.send_json_error(500, str(e))
            return

        if path == "/push/test":
            try:
                data = json.loads(raw_body.decode("utf-8") or "{}")
                result = webpush_store.send_test_push(
                    endpoint=data.get("endpoint", ""),
                    body=data.get("body", ""),
                )
                self.send_json(200 if result.get("ok") else 400, result)
            except Exception as e:
                self.send_json_error(500, str(e))
            return

        if path == "/chat/clear":
            with chat_history_lock:
                chat_history.clear()
            voice_agent.clear_history()
            broadcast_sse({"type": "chat_cleared"})
            body = json.dumps({"ok": True}).encode("utf-8")
            self.send_response(200)
            self.send_cors_headers()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if path == "/chat":
            if len(raw_body) < 44:
                return self.send_json_error(400, "invalid wav audio")

            t0 = time.time()
            try:
                user_text = transcribe_wav(raw_body)
                t1 = time.time()
                print(f"[Chat] ASR ({t1 - t0:.2f}s): {user_text}")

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
            return

        self.send_json_error(404, "not found")

    def log_message(self, format, *args):
        print(f"[HTTP] {self.address_string()} - {format % args}")


if __name__ == "__main__":
    init_models()
    webpush_store.init_webpush()
    if HERDR_ENABLED:
        threading.Thread(target=herdr_monitor_loop, daemon=True).start()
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
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
