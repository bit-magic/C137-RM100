"""基于 Agent Client Protocol (ACP, JSON-RPC over stdio) 的可插拔 Agent 内核驱动。"""

import json
import os
import queue
import shlex
import subprocess
import sys
import threading
import time
from typing import Any, Callable

from . import BaseAgent, SpeechStreamParser
from core import ROOT_DIR
from core.herdr_mcp import HerdrMcpHttpServer
from core.mcp_client import McpClientManager

BASE_DIR = ROOT_DIR
_READONLY_TOOL_KINDS = {"read", "search", "fetch", "think"}


class ACPAgent(BaseAgent):
    """通过标准 ACP (Agent Client Protocol) 驱动 agy acp / gemini / codex-acp 等后端 Agent。"""

    driver_name = "acp"

    def __init__(
        self,
        system_prompt: str = "",
        acp_cmd: str = "agy acp",
        acp_cwd: str = "",
        permission_mode: str = "readonly",
        timeout: float = 180.0,
        permission_timeout: float = 60.0,
        enable_herdr_mcp: bool = True,
        extra_mcp_configs: list[dict[str, Any]] | None = None,
        on_tool_event: Callable[[dict[str, Any]], None] | None = None,
        on_permission_request: Callable[[dict[str, Any]], None] | None = None,
    ):
        super().__init__(system_prompt=system_prompt, on_tool_event=on_tool_event)
        self.acp_cmd = acp_cmd
        self.acp_cwd = os.path.abspath(acp_cwd or os.getcwd())
        self.permission_mode = permission_mode if permission_mode in ("readonly", "auto_allow", "deny", "ask") else "readonly"
        self.timeout = timeout
        self.permission_timeout = permission_timeout
        self.enable_herdr_mcp = enable_herdr_mcp
        self.extra_mcp_configs = list(extra_mcp_configs or [])
        self.on_permission_request = on_permission_request

        self._proc: subprocess.Popen | None = None
        self._proc_lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._turn_lock = threading.Lock()
        self._pending_lock = threading.Lock()
        self._pending: dict[int, queue.Queue] = {}
        self._next_id = 0

        self._initialized = False
        self._agent_info: dict[str, Any] = {}
        self._agent_caps: dict[str, Any] = {}
        self._session_id: str = ""
        self._session_primed = False
        self._mcp_http: HerdrMcpHttpServer | None = None
        self._mcp_mode: str = "pending" if enable_herdr_mcp else "disabled"

        self._active_update_q: queue.Queue | None = None
        self._active_cancel_event: threading.Event | None = None

        self._perm_lock = threading.Lock()
        self._perm_pending: dict[str, dict[str, Any]] = {}

    def _alloc_id(self) -> int:
        with self._pending_lock:
            self._next_id += 1
            return self._next_id

    def _send_json(self, msg: dict[str, Any]):
        proc = self._proc
        if proc is None or proc.stdin is None or proc.poll() is not None:
            raise RuntimeError("ACP 子进程未运行")
        line = json.dumps(msg, ensure_ascii=False) + "\n"
        with self._write_lock:
            proc.stdin.write(line)
            proc.stdin.flush()

    def _rpc_call(self, method: str, params: dict[str, Any], timeout: float | None = None) -> Any:
        req_id = self._alloc_id()
        resp_q: queue.Queue = queue.Queue(maxsize=1)
        with self._pending_lock:
            self._pending[req_id] = resp_q

        try:
            self._send_json({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params})
            msg = resp_q.get(timeout=timeout or self.timeout)
        finally:
            with self._pending_lock:
                self._pending.pop(req_id, None)

        if "error" in msg and msg["error"] is not None:
            err = msg["error"]
            raise RuntimeError(f"ACP {method} 失败: {err.get('message') or err}")
        return msg.get("result")

    def _send_notification(self, method: str, params: dict[str, Any]):
        try:
            self._send_json({"jsonrpc": "2.0", "method": method, "params": params})
        except Exception:
            pass

    def _spawn_process(self):
        argv = shlex.split(self.acp_cmd)
        if not argv:
            raise RuntimeError("ACP_CMD 不能为空")

        proc = subprocess.Popen(
            argv,
            cwd=self.acp_cwd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        self._proc = proc
        self._initialized = False
        self._session_id = ""
        self._session_primed = False

        threading.Thread(target=self._reader_loop, args=(proc,), daemon=True).start()
        threading.Thread(target=self._stderr_loop, args=(proc,), daemon=True).start()
        print(f"[ACPAgent] 已启动子进程 ({self.acp_cmd}) pid={proc.pid}")

    def _stderr_loop(self, proc: subprocess.Popen):
        if proc.stderr is None:
            return
        try:
            for line in proc.stderr:
                clean = line.strip()
                if clean:
                    print(f"[ACPAgent stderr] {clean[:240]}")
        except Exception:
            pass

    def _reader_loop(self, proc: subprocess.Popen):
        if proc.stdout is None:
            return
        try:
            for raw_line in proc.stdout:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(msg, dict):
                    continue

                if "id" in msg and "method" not in msg:
                    req_id = msg["id"]
                    with self._pending_lock:
                        q = self._pending.get(req_id)
                    if q is not None:
                        q.put(msg)
                    continue

                method = msg.get("method", "")
                if "id" in msg and method:
                    threading.Thread(
                        target=self._handle_incoming_request,
                        args=(msg["id"], method, msg.get("params") or {}),
                        daemon=True,
                    ).start()
                    continue

                if method == "session/update":
                    q = self._active_update_q
                    if q is not None:
                        q.put(msg.get("params") or {})
        finally:
            if self._proc is proc:
                with self._pending_lock:
                    for q in self._pending.values():
                        try:
                            q.put_nowait({"error": {"message": "ACP 子进程连接已断开"}})
                        except queue.Full:
                            pass
                if self._active_update_q is not None:
                    self._active_update_q.put(None)

    def _pick_option(self, options: list[dict[str, Any]], kinds: tuple[str, ...]) -> str | None:
        for opt in options:
            if opt.get("kind") in kinds and opt.get("optionId"):
                return str(opt["optionId"])
        return None

    def _handle_incoming_request(self, req_id: Any, method: str, params: dict[str, Any]):
        try:
            if method == "session/request_permission":
                result = self._resolve_permission_request(params)
                self._send_json({"jsonrpc": "2.0", "id": req_id, "result": result})
                return
            self._send_json({
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Unsupported client method: {method}"},
            })
        except Exception as e:
            try:
                self._send_json({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32000, "message": str(e)},
                })
            except Exception:
                pass

    def _resolve_permission_request(self, params: dict[str, Any]) -> dict[str, Any]:
        options = params.get("options") or []
        tool_call = params.get("toolCall") or {}
        tool_kind = str(tool_call.get("kind") or "other").lower()
        title = str(tool_call.get("title") or tool_kind)

        if self.permission_mode == "auto_allow":
            opt_id = self._pick_option(options, ("allow_once", "allow_always"))
            return {"outcome": {"outcome": "selected", "optionId": opt_id}} if opt_id else {"outcome": {"outcome": "cancelled"}}

        if self.permission_mode == "deny":
            opt_id = self._pick_option(options, ("reject_once", "reject_always"))
            return {"outcome": {"outcome": "selected", "optionId": opt_id}} if opt_id else {"outcome": {"outcome": "cancelled"}}

        if self.permission_mode == "readonly":
            if tool_kind in _READONLY_TOOL_KINDS:
                opt_id = self._pick_option(options, ("allow_once", "allow_always"))
                if opt_id:
                    return {"outcome": {"outcome": "selected", "optionId": opt_id}}
            opt_id = self._pick_option(options, ("reject_once", "reject_always"))
            return {"outcome": {"outcome": "selected", "optionId": opt_id}} if opt_id else {"outcome": {"outcome": "cancelled"}}

        # interactive ask mode
        perm_id = f"perm_{int(time.time() * 1000)}_{self._alloc_id()}"
        done_ev = threading.Event()
        holder: dict[str, Any] = {"optionId": None, "allow": False}
        entry = {
            "permissionId": perm_id,
            "title": title,
            "kind": tool_kind,
            "options": options,
            "rawInput": tool_call.get("rawInput"),
            "event": done_ev,
            "holder": holder,
            "createdAt": int(time.time() * 1000),
        }
        with self._perm_lock:
            self._perm_pending[perm_id] = entry

        if self.on_permission_request:
            try:
                self.on_permission_request({
                    "permissionId": perm_id,
                    "title": title,
                    "kind": tool_kind,
                    "options": [{"optionId": o.get("optionId"), "name": o.get("name"), "kind": o.get("kind")} for o in options],
                })
            except Exception as e:
                print(f"[ACPAgent] on_permission_request 回调异常: {e}")

        deadline = time.time() + self.permission_timeout
        while not done_ev.is_set() and time.time() < deadline:
            if self._active_cancel_event and self._active_cancel_event.is_set():
                break
            done_ev.wait(timeout=0.25)

        with self._perm_lock:
            self._perm_pending.pop(perm_id, None)

        if not done_ev.is_set():
            return {"outcome": {"outcome": "cancelled"}}

        chosen = holder.get("optionId")
        if not chosen:
            kinds = ("allow_once", "allow_always") if holder.get("allow") else ("reject_once", "reject_always")
            chosen = self._pick_option(options, kinds)
        return {"outcome": {"outcome": "selected", "optionId": chosen}} if chosen else {"outcome": {"outcome": "cancelled"}}

    def resolve_permission(self, permission_id: str, allow: bool = False, option_id: str = "") -> bool:
        with self._perm_lock:
            entry = self._perm_pending.get(permission_id)
            if not entry:
                return False
            entry["holder"]["allow"] = bool(allow)
            entry["holder"]["optionId"] = option_id or None
            entry["event"].set()
            return True

    def get_pending_permissions(self) -> list[dict[str, Any]]:
        with self._perm_lock:
            return [
                {
                    "permissionId": v["permissionId"],
                    "title": v["title"],
                    "kind": v["kind"],
                    "options": [{"optionId": o.get("optionId"), "name": o.get("name"), "kind": o.get("kind")} for o in v["options"]],
                }
                for v in self._perm_pending.values()
            ]

    def _ensure_session(self) -> str:
        with self._proc_lock:
            if self._proc is None or self._proc.poll() is not None:
                self._spawn_process()

            if not self._initialized:
                init_res = self._rpc_call(
                    "initialize",
                    {
                        "protocolVersion": 1,
                        "clientCapabilities": {
                            "fs": {"readTextFile": False, "writeTextFile": False},
                            "terminal": False,
                        },
                        "clientInfo": {"name": "c137-rm100", "version": "1.0.0"},
                    },
                    timeout=30.0,
                )
                self._initialized = True
                if isinstance(init_res, dict):
                    self._agent_info = init_res.get("agentInfo") or {}
                    self._agent_caps = init_res.get("agentCapabilities") or {}

            if not self._session_id:
                mcp_servers = self._build_mcp_servers()
                try:
                    sess_res = self._rpc_call(
                        "session/new",
                        {"cwd": self.acp_cwd, "mcpServers": mcp_servers},
                        timeout=30.0,
                    )
                except Exception as mcp_err:
                    if mcp_servers:
                        print(f"[ACPAgent] 挂载 Herdr MCP 失败，回退无 MCP 模式 ({mcp_err})")
                        self._mcp_mode = "fallback_none"
                        sess_res = self._rpc_call(
                            "session/new",
                            {"cwd": self.acp_cwd, "mcpServers": []},
                            timeout=30.0,
                        )
                    else:
                        raise
                if not isinstance(sess_res, dict) or not sess_res.get("sessionId"):
                    raise RuntimeError(f"ACP session/new 未返回 sessionId: {sess_res}")
                self._session_id = str(sess_res["sessionId"])
                self._session_primed = False
                print(f"[ACPAgent] 新建会话 sessionId={self._session_id} (Herdr MCP={self._mcp_mode})")

            return self._session_id

    def _build_mcp_servers(self) -> list[dict[str, Any]]:
        servers: list[dict[str, Any]] = []
        mcp_caps = self._agent_caps.get("mcpCapabilities") or self._agent_caps.get("mcp_capabilities") or {}
        supports_http = isinstance(mcp_caps, dict) and bool(mcp_caps.get("http"))

        if self.enable_herdr_mcp:
            if supports_http:
                if self._mcp_http is None:
                    self._mcp_http = HerdrMcpHttpServer()
                    self._mcp_http.start()
                self._mcp_mode = "http"
                servers.append({"type": "http", "name": "herdr", "url": self._mcp_http.url, "headers": []})
            else:
                mcp_script = os.path.join(BASE_DIR, "core", "herdr_mcp.py")
                if os.path.exists(mcp_script):
                    self._mcp_mode = "stdio"
                    servers.append({"name": "herdr", "command": sys.executable, "args": ["-m", "core.herdr_mcp"], "env": []})
                else:
                    self._mcp_mode = "unavailable"
        else:
            self._mcp_mode = "disabled"

        if self.extra_mcp_configs:
            servers.extend(McpClientManager.to_acp_mcp_servers(self.extra_mcp_configs, supports_http=supports_http))
        return servers

    @staticmethod
    def _extract_chunk_text(content: Any) -> str:
        if isinstance(content, dict):
            return str(content.get("text") or "") if content.get("type") == "text" else ""
        if isinstance(content, list):
            parts = []
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    parts.append(str(block.get("text") or ""))
            return "".join(parts)
        return ""

    def _build_prompt_payload(self, user_text: str) -> str:
        ctx = self.build_context_text()
        if not self._session_primed:
            self._session_primed = True
            return (
                f"{ctx}\n\n"
                f"【当前用户语音/文字输入】\n{user_text}\n\n"
                "请严格按以上口语风格要求（简短口语、不带 Markdown/代码、开头带 [normal]/[happy]/[thinking] 之一）回答。"
            )
        # 后续轮次仅附带动态状态快照，避免重复冗长 system prompt
        dyn_parts = []
        for provider in self._context_providers:
            try:
                val = (provider() or "").strip()
                if val:
                    dyn_parts.append(val)
            except Exception:
                pass
        dyn_ctx = "\n\n".join(dyn_parts)
        if dyn_ctx:
            return f"{dyn_ctx}\n\n用户说：{user_text}\n（请简短口语回复，开头加 [normal]/[happy]/[thinking] 之一）"
        return f"用户说：{user_text}\n（请简短口语回复，开头加 [normal]/[happy]/[thinking] 之一）"

    def _run_loop(
        self,
        user_text: str,
        emotion_box: dict[str, str],
        emotion_ready: threading.Event,
        sentence_q: queue.Queue,
        cancel_event: threading.Event | None = None,
        on_text_delta: Callable[[str], None] | None = None,
    ):
        parser = SpeechStreamParser(
            emotion_box=emotion_box,
            emotion_ready=emotion_ready,
            sentence_q=sentence_q,
            on_text_delta=on_text_delta,
        )
        with self._turn_lock:
            update_q: queue.Queue = queue.Queue()
            self._active_update_q = update_q
            self._active_cancel_event = cancel_event
            tool_meta: dict[str, dict[str, Any]] = {}
            tool_step = 0

            try:
                session_id = self._ensure_session()
                prompt_text = self._build_prompt_payload(user_text)

                prompt_done = threading.Event()
                prompt_error: dict[str, Exception | None] = {"err": None}

                def _do_prompt():
                    try:
                        self._rpc_call(
                            "session/prompt",
                            {
                                "sessionId": session_id,
                                "prompt": [{"type": "text", "text": prompt_text}],
                            },
                            timeout=self.timeout,
                        )
                    except Exception as exc:
                        prompt_error["err"] = exc
                    finally:
                        prompt_done.set()
                        update_q.put(None)

                threading.Thread(target=_do_prompt, daemon=True).start()

                cancel_sent = False
                while True:
                    if cancel_event and cancel_event.is_set() and not cancel_sent:
                        cancel_sent = True
                        self._send_notification("session/cancel", {"sessionId": session_id})

                    try:
                        notif = update_q.get(timeout=0.1)
                    except queue.Empty:
                        if prompt_done.is_set():
                            break
                        continue

                    if notif is None:
                        break

                    upd = notif.get("update") if isinstance(notif.get("update"), dict) else notif
                    kind = upd.get("sessionUpdate", "")

                    if kind == "agent_message_chunk":
                        if not (cancel_event and cancel_event.is_set()):
                            chunk = self._extract_chunk_text(upd.get("content"))
                            if chunk:
                                parser.feed(chunk)
                    elif kind == "tool_call":
                        tc_id = str(upd.get("toolCallId") or f"acp_tc_{tool_step + 1}")
                        if tc_id not in tool_meta:
                            tool_step += 1
                            name = str(upd.get("title") or upd.get("kind") or "tool")
                            args = upd.get("rawInput") if isinstance(upd.get("rawInput"), dict) else {"raw": upd.get("rawInput")}
                            ts_str = time.strftime("%H:%M:%S")
                            tool_meta[tc_id] = {"t0": time.time(), "step": tool_step, "name": name, "args": args, "ts": ts_str}
                            self.emit_tool_event({
                                "phase": "start",
                                "call_id": tc_id,
                                "step": tool_step,
                                "name": name,
                                "args": args,
                                "ts": ts_str,
                            })
                    elif kind == "tool_call_update":
                        tc_id = str(upd.get("toolCallId") or "")
                        status = str(upd.get("status") or "").lower()
                        if status in ("completed", "failed", "cancelled") and tc_id in tool_meta:
                            meta = tool_meta.pop(tc_id)
                            elapsed_ms = int((time.time() - meta["t0"]) * 1000)
                            raw_out = upd.get("rawOutput")
                            out_text = json.dumps(raw_out, ensure_ascii=False) if isinstance(raw_out, (dict, list)) else str(raw_out or status)
                            preview = out_text[:400] + ("..." if len(out_text) > 400 else "")
                            self.emit_tool_event({
                                "phase": "end",
                                "call_id": tc_id,
                                "step": meta["step"],
                                "name": meta["name"],
                                "args": meta["args"],
                                "elapsed_ms": elapsed_ms,
                                "result_len": len(out_text),
                                "result_preview": preview,
                                "ts": meta["ts"],
                            })

                if prompt_error["err"] is not None:
                    raise prompt_error["err"]

                final_text = parser.flush()
                if final_text and not (cancel_event and cancel_event.is_set()):
                    print(f"[ACPAgent] 完成 [{emotion_box['emotion']}]: {final_text}")

            except Exception as e:
                print(f"[ACPAgent] 运行异常: {e}")
                emotion_ready.set()
            finally:
                self._active_update_q = None
                self._active_cancel_event = None
                emotion_ready.set()
                if not parser.sent_any and not (cancel_event and cancel_event.is_set()):
                    msg = "抱歉，ACP 代理处理失败，请检查日志或重试。"
                    if on_text_delta:
                        on_text_delta(msg)
                    sentence_q.put(msg)
                sentence_q.put(None)

    def start_chat(
        self,
        user_text: str,
        cancel_event: threading.Event | None = None,
        on_text_delta: Callable[[str], None] | None = None,
    ) -> tuple[dict[str, str], threading.Event, queue.Queue]:
        emotion_box = {"emotion": "normal"}
        emotion_ready = threading.Event()
        sentence_q: queue.Queue = queue.Queue()
        threading.Thread(
            target=self._run_loop,
            args=(user_text, emotion_box, emotion_ready, sentence_q, cancel_event, on_text_delta),
            daemon=True,
        ).start()
        return emotion_box, emotion_ready, sentence_q

    def clear_history(self):
        self._session_id = ""
        self._session_primed = False
        print("[ACPAgent] 已重置会话，下轮将新建 ACP session")

    def get_info(self) -> dict[str, Any]:
        return {
            "driver": self.driver_name,
            "cmd": self.acp_cmd,
            "cwd": self.acp_cwd,
            "permission_mode": self.permission_mode,
            "session_id": self._session_id,
            "agent_info": self._agent_info,
            "mcp_herdr": self._mcp_mode if self.enable_herdr_mcp else "disabled",
            "mcp_url": self._mcp_http.url if self._mcp_http else "",
            "external_mcp": [
                {"name": c["name"], "transport": c["transport"], "connected": True}
                for c in self.extra_mcp_configs
            ],
            "alive": bool(self._proc and self._proc.poll() is None),
        }

    def close(self):
        super().close()
        if self._mcp_http is not None:
            self._mcp_http.stop()
            self._mcp_http = None
        proc = self._proc
        self._proc = None
        if proc is not None:
            if proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=3.0)
                except Exception:
                    try:
                        proc.kill()
                        proc.wait(timeout=1.0)
                    except Exception:
                        pass
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass
