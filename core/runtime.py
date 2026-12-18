"""C137-RM100 服务端核心运行态：Agent 调度、热切换、对话/工具历史、AG-UI/SSE 广播与 Herdr 监控。"""

from collections import deque
import json
import os
import queue
import shutil
import threading
import time
from typing import Any

from core import agui, herdr_bridge, mcp_client, webpush_store
from core.agents import BaseAgent, create_agent

HERDR_ENABLED = os.getenv("HERDR_ENABLED", "true").lower() == "true"

SYSTEM_PROMPT = os.getenv(
    "SYSTEM_PROMPT",
    "你是一个桌面小机器人助手，负责帮用户查看和控制 Herdr 中的 Coding Agent。"
    "规则1：用户问当前状态或进度时，直接根据【当前 Herdr 实时状态】作答，不要说“正在查看”，严禁调用 herdr_send_keys 或 herdr_prompt_agent。"
    "规则2：需要读取详细输出、派发任务或发送按键时，直接发起 tool_calls，target 必须优先传 pane_id（如 w2:p1），不要传 agy 等类型名。"
    "规则3：最终回复必须口语化、严格控制在40字以内，不要输出任何 XML/Markdown/代码，并在最开头加上 [normal]、[happy] 或 [thinking] 之一。",
)


class RobotRuntime:
    """集中管理可插拔 Agent、会话/工具历史、事件广播和 Herdr 状态监控。"""

    def __init__(self):
        self._run_seq = 0
        self._run_seq_lock = threading.Lock()

        self.sse_clients: list[queue.Queue] = []
        self.sse_lock = threading.Lock()
        self.agui_bus = agui.AGUIBroadcaster()

        self.tool_history: deque[dict] = deque(maxlen=30)
        self.tool_history_lock = threading.Lock()
        self.chat_history: deque[dict] = deque(maxlen=60)
        self.chat_history_lock = threading.Lock()
        self.chat_seq = 0

        self._agent_lock = threading.Lock()
        self._agent_cfg = {
            "driver": os.getenv("AGENT_DRIVER", "simple").strip().lower() or "simple",
            "acp_cmd": os.getenv("ACP_CMD", "agy acp").strip() or "agy acp",
            "acp_cwd": os.getenv("ACP_CWD", "").strip(),
            "permission_mode": os.getenv("ACP_PERMISSION_MODE", "readonly").strip().lower() or "readonly",
            "enable_herdr_mcp": HERDR_ENABLED,
        }
        self._voice_agent: BaseAgent = self._build_configured_agent(self._agent_cfg)

    def next_id(self, prefix: str) -> str:
        with self._run_seq_lock:
            self._run_seq += 1
            return f"{prefix}_{int(time.time() * 1000)}_{self._run_seq}"

    def append_chat_history(self, role: str, text: str, emotion: str = "normal", source: str = "chat") -> dict:
        with self.chat_history_lock:
            self.chat_seq += 1
            entry = {
                "id": self.chat_seq,
                "role": role,
                "text": text,
                "emotion": emotion,
                "source": source,
                "ts": time.strftime("%H:%M"),
                "timestamp": int(time.time() * 1000),
            }
            self.chat_history.append(entry)
            return dict(entry)

    def get_chat_history(self) -> list[dict]:
        with self.chat_history_lock:
            return list(self.chat_history)

    def get_tool_history(self) -> list[dict]:
        with self.tool_history_lock:
            return list(self.tool_history)

    def clear_chat(self):
        with self.chat_history_lock:
            self.chat_history.clear()
        self.get_agent().clear_history()
        self.broadcast_sse({"type": "chat_cleared"})
        self.agui_bus.emit(agui.custom("c137:chat_cleared", {}))

    def broadcast_sse(self, event_data: dict):
        msg = json.dumps(event_data, ensure_ascii=False)
        with self.sse_lock:
            targets = list(self.sse_clients)
        for q in targets:
            try:
                q.put_nowait(msg)
            except queue.Full:
                pass

    def subscribe_legacy_sse(self, maxsize: int = 20) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=maxsize)
        with self.sse_lock:
            self.sse_clients.append(q)
        return q

    def unsubscribe_legacy_sse(self, q: queue.Queue):
        with self.sse_lock:
            if q in self.sse_clients:
                self.sse_clients.remove(q)

    def handle_tool_event(self, ev: dict):
        with self.tool_history_lock:
            call_id = ev.get("call_id")
            updated = False
            if call_id:
                for item in self.tool_history:
                    if item.get("call_id") == call_id:
                        item.update(ev)
                        updated = True
                        break
            if not updated:
                self.tool_history.append(dict(ev))
        self.broadcast_sse({"type": "tool_call", **ev})

        tc_id = str(ev.get("call_id") or "")
        phase = ev.get("phase")
        if tc_id and phase == "start":
            self.agui_bus.emit(agui.tool_call_start(tc_id, str(ev.get("name") or "tool")))
            args_str = json.dumps(ev.get("args") or {}, ensure_ascii=False)
            if args_str and args_str != "{}":
                self.agui_bus.emit(agui.tool_call_args(tc_id, args_str))
        elif tc_id and phase == "end":
            self.agui_bus.emit(agui.tool_call_end(tc_id))
            self.agui_bus.emit(agui.tool_call_result(f"tr_{tc_id}", tc_id, str(ev.get("result_preview") or "")))

    def handle_permission_request(self, perm: dict):
        self.agui_bus.emit(agui.custom("c137:permission_request", perm))
        title = perm.get("title") or "操作确认"
        webpush_store.dispatch_herdr_alert_async("blocked", f"ACP 请求确认：{title}", "thinking", "acp")

    @staticmethod
    def _herdr_context_provider() -> str:
        agents = herdr_bridge.get_snapshot_agents()
        if not agents:
            return "【当前 Herdr 实时状态】\n当前没有运行中的 Agent。"
        lines = [
            f"- 项目:{a['workspace']} | Agent:{a['agent']} | pane_id:{a['pane_id']} | 状态:{a['status']}"
            for a in agents
        ]
        return "【当前 Herdr 实时状态】\n" + "\n".join(lines)

    def _build_configured_agent(self, cfg: dict) -> BaseAgent:
        extra_mcp_configs = mcp_client.load_mcp_configs()
        ag = create_agent(
            system_prompt=SYSTEM_PROMPT,
            on_tool_event=self.handle_tool_event,
            on_permission_request=self.handle_permission_request,
            driver=cfg.get("driver"),
            acp_cmd=cfg.get("acp_cmd"),
            acp_cwd=cfg.get("acp_cwd"),
            permission_mode=cfg.get("permission_mode"),
            enable_herdr_mcp=bool(cfg.get("enable_herdr_mcp", HERDR_ENABLED)),
            extra_mcp_configs=extra_mcp_configs,
        )
        if HERDR_ENABLED:
            ag.register_tools(herdr_bridge.HERDR_TOOLS, herdr_bridge.execute_tool)
            ag.add_context_provider(self._herdr_context_provider)

        if ag.driver_name == "simple" and extra_mcp_configs:
            mgr = mcp_client.McpClientManager(extra_mcp_configs)
            schemas, mcp_status = mgr.connect_all()
            if schemas:
                ag.register_tools(schemas, mgr.execute_tool)
            ag.add_cleanup(mgr.close)
            ag.external_mcp_status = mcp_status
        return ag

    def get_agent(self) -> BaseAgent:
        with self._agent_lock:
            return self._voice_agent

    @staticmethod
    def detect_acp_presets() -> list[dict]:
        candidates = [
            ("agy acp", "Antigravity (agy acp)", "agy"),
            ("gemini --experimental-acp", "Gemini CLI (ACP)", "gemini"),
            ("codex-acp", "Codex ACP 适配器", "codex-acp"),
            ("claude-code-acp", "Claude Code ACP", "claude-code-acp"),
        ]
        return [
            {"cmd": cmd, "label": label, "installed": bool(shutil.which(binary))}
            for cmd, label, binary in candidates
        ]

    def get_agent_status(self) -> dict:
        with self._agent_lock:
            info = self._voice_agent.get_info()
            ext_mcp = getattr(self._voice_agent, "external_mcp_status", None)
            cfg_copy = dict(self._agent_cfg)
        if ext_mcp is None:
            ext_mcp = info.get("external_mcp") or []
        return {
            **info,
            "herdr_enabled": HERDR_ENABLED,
            "herdr_tools_count": len(herdr_bridge.HERDR_TOOLS) if HERDR_ENABLED else 0,
            "external_mcp": ext_mcp,
            "acp_cmd": info.get("cmd") or cfg_copy["acp_cmd"],
            "acp_cwd": info.get("cwd") or cfg_copy["acp_cwd"],
            "acp_permission_mode": info.get("permission_mode") or cfg_copy["permission_mode"],
            "enable_herdr_mcp": cfg_copy["enable_herdr_mcp"],
            "presets": self.detect_acp_presets(),
        }

    def build_state_snapshot(self) -> dict:
        ag = self.get_agent()
        pending_perms = ag.get_pending_permissions() if hasattr(ag, "get_pending_permissions") else []
        return agui.state_snapshot({
            "driverInfo": self.get_agent_status(),
            "pendingPermissions": pending_perms,
            "chatHistory": self.get_chat_history(),
            "toolHistory": self.get_tool_history(),
        })

    def switch_agent_driver(self, payload: dict) -> dict:
        raw_driver = str(payload.get("driver", "simple")).strip().lower()
        if raw_driver not in ("simple", "acp"):
            raise ValueError("driver must be 'simple' or 'acp'")

        with self._agent_lock:
            new_cfg = dict(self._agent_cfg)
            new_cfg["driver"] = raw_driver
            if "acp_cmd" in payload and str(payload["acp_cmd"]).strip():
                new_cfg["acp_cmd"] = str(payload["acp_cmd"]).strip()
            if "acp_cwd" in payload:
                new_cfg["acp_cwd"] = str(payload["acp_cwd"]).strip()
            if "permission_mode" in payload and str(payload["permission_mode"]).strip():
                new_cfg["permission_mode"] = str(payload["permission_mode"]).strip().lower()
            if "enable_herdr_mcp" in payload:
                new_cfg["enable_herdr_mcp"] = bool(payload["enable_herdr_mcp"]) and HERDR_ENABLED

        new_agent = self._build_configured_agent(new_cfg)
        with self._agent_lock:
            old_agent = self._voice_agent
            self._voice_agent = new_agent
            self._agent_cfg.update(new_cfg)

        try:
            old_agent.close()
        except Exception as e:
            print(f"[Agent] 关闭旧内核异常: {e}")

        status = self.get_agent_status()
        self.agui_bus.emit(self.build_state_snapshot())
        print(f"[Agent] 已在线切换内核 -> {status}")
        return status

    def start_tracked_turn(self, user_text: str, cancel_event: threading.Event | None = None):
        """统一启动一轮对话并封装 AG-UI 生命周期回调，消除音频/文本路由重复代码。"""
        user_entry = self.append_chat_history("user", user_text)
        self.broadcast_sse({"type": "chat_message", **user_entry})

        run_id = self.next_id("run")
        msg_id = self.next_id("msg")
        thread_id = "c137-main"
        self.agui_bus.emit(agui.run_started(thread_id, run_id))
        self.agui_bus.emit(agui.custom("c137:user_message", user_entry))

        msg_started = False
        msg_lock = threading.Lock()

        def on_delta(delta: str):
            nonlocal msg_started
            with msg_lock:
                if not msg_started:
                    msg_started = True
                    self.agui_bus.emit(agui.text_message_start(msg_id, "assistant"))
            self.agui_bus.emit(agui.text_message_content(msg_id, delta))

        emotion_box, emotion_ready, sentence_q = self.get_agent().start_chat(
            user_text, cancel_event=cancel_event, on_text_delta=on_delta
        )

        def finish_turn(reply_text: str, error_msg: str | None = None):
            with msg_lock:
                if msg_started:
                    self.agui_bus.emit(agui.text_message_end(msg_id))
            if error_msg:
                self.agui_bus.emit(agui.run_error(thread_id, run_id, error_msg))
                return
            clean = reply_text.strip()
            if clean:
                ai_entry = self.append_chat_history("assistant", clean, emotion=emotion_box["emotion"])
                self.broadcast_sse({
                    "type": "llm_reply",
                    "emotion": emotion_box["emotion"],
                    "text": clean,
                    "id": ai_entry["id"],
                    "ts": ai_entry["ts"],
                    "timestamp": ai_entry["timestamp"],
                })
                self.agui_bus.emit(agui.custom("c137:message_meta", {"messageId": msg_id, **ai_entry}))
            self.agui_bus.emit(agui.run_finished(thread_id, run_id))

        def emit_emotion():
            self.agui_bus.emit(agui.custom("c137:emotion", {"messageId": msg_id, "emotion": emotion_box["emotion"]}))

        return emotion_box, emotion_ready, sentence_q, emit_emotion, finish_turn

    def _emit_herdr_alert(self, alert_kind: str, emotion: str, text: str, pane_id: str):
        print(f"[Herdr Alert] {text} ({pane_id})")
        entry = self.append_chat_history("assistant", text, emotion=emotion, source="herdr_alert")
        self.broadcast_sse({"type": "herdr_alert", "emotion": emotion, "text": text, "pane_id": pane_id, **entry})
        self.agui_bus.emit(agui.custom("c137:herdr_alert", {"emotion": emotion, "text": text, "pane_id": pane_id, **entry}))
        webpush_store.dispatch_herdr_alert_async(alert_kind, text, emotion, pane_id)

    def herdr_monitor_loop(self):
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
                            self._emit_herdr_alert("blocked", "thinking", f"{a['workspace']} 的 {a['agent']} 卡住了，等你确认。", pid)
                        elif prev == "working" and status in ("done", "idle"):
                            self._emit_herdr_alert("done", "happy", f"{a['workspace']} 的 {a['agent']} 已经跑完了。", pid)
                    last_states[pid] = status
                for gone in list(last_states.keys()):
                    if gone not in current_ids:
                        del last_states[gone]
                initialized = True
            except Exception as e:
                print(f"[Herdr Monitor] Error: {e}")
            time.sleep(2.5)

    def close(self):
        self.get_agent().close()
