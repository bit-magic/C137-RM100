"""Agent 内核统一接口、公共语音流解析器与驱动工厂。"""

from abc import ABC, abstractmethod
import os
import queue
import re
import threading
from typing import Any, Callable

STRONG_PUNCT = set("。！？!?;\n；")
WEAK_PUNCT = set("，,：:")
_EMOTION_RE = re.compile(r"^\[(normal|happy|thinking)\]\s*(.*)$", re.IGNORECASE | re.DOTALL)


def sanitize_tts_text(text: str) -> str:
    """清理不适合直接语音朗读的 Markdown / 标签符号，保留自然口语内容。"""
    cleaned = re.sub(r"<tool_call>[\s\S]*?</tool_call>", "", text)
    cleaned = re.sub(r"```[\s\S]*?```", " 代码已输出 ", cleaned)
    cleaned = re.sub(r"`([^`]+)`", r"\1", cleaned)
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", cleaned)
    cleaned = re.sub(r"[*_~#>]+", "", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


class SpeechStreamParser:
    """
    公共语音流解析器：
    - 提取模型首部情绪标签 [normal] / [happy] / [thinking]
    - 按强弱标点实时切分短句写入 sentence_q，保证低延迟首句 TTS 出声
    - 同步触发可选的流式文本增量回调 on_text_delta（供 AG-UI 等实时推送）
    """

    def __init__(
        self,
        emotion_box: dict[str, str],
        emotion_ready: threading.Event,
        sentence_q: queue.Queue,
        on_text_delta: Callable[[str], None] | None = None,
    ):
        self.emotion_box = emotion_box
        self.emotion_ready = emotion_ready
        self.sentence_q = sentence_q
        self.on_text_delta = on_text_delta

        self._prefix_buf = ""
        self._emotion_parsed = False
        self._seg_buf = ""
        self.sent_any = False
        self.full_chunks: list[str] = []

    def _emit_delta(self, delta: str):
        if not delta:
            return
        self.full_chunks.append(delta)
        if self.on_text_delta is not None:
            try:
                self.on_text_delta(delta)
            except Exception as e:
                print(f"[Agent] on_text_delta 回调异常: {e}")

    def _push_sentence(self, raw_seg: str):
        clean_seg = sanitize_tts_text(raw_seg)
        if clean_seg:
            self.sentence_q.put(clean_seg)
            self.sent_any = True

    def feed(self, delta: str):
        if not delta:
            return

        if not self._emotion_parsed:
            self._prefix_buf += delta
            stripped = self._prefix_buf.lstrip()
            if not stripped:
                return
            if stripped.startswith("["):
                if "]" in stripped:
                    m = _EMOTION_RE.match(stripped)
                    if m:
                        self.emotion_box["emotion"] = m.group(1).lower()
                        rest = m.group(2)
                    else:
                        rest = stripped
                    self._emotion_parsed = True
                    self.emotion_ready.set()
                    delta = rest
                elif len(stripped) > 16:
                    self._emotion_parsed = True
                    self.emotion_ready.set()
                    delta = stripped
                else:
                    return
            else:
                self._emotion_parsed = True
                self.emotion_ready.set()
                delta = stripped

        if not delta:
            return

        self._emit_delta(delta)
        for ch in delta:
            self._seg_buf += ch
            weak_min_len = 4 if not self.sent_any else 6
            if ch in STRONG_PUNCT or (ch in WEAK_PUNCT and len(self._seg_buf) >= weak_min_len):
                self._push_sentence(self._seg_buf)
                self._seg_buf = ""

    def flush(self) -> str:
        """冲刷尾部未切分文本并唤醒 emotion_ready，返回本段完整文本。"""
        if not self._emotion_parsed:
            self._emotion_parsed = True
            self.emotion_ready.set()
            tail = self._prefix_buf.strip()
            if tail:
                self._emit_delta(tail)
                self._push_sentence(tail)
            self._prefix_buf = ""
        elif self._seg_buf.strip():
            self._push_sentence(self._seg_buf)
            self._seg_buf = ""
        return "".join(self.full_chunks).strip()


class BaseAgent(ABC):
    """可插拔语音 Agent 内核抽象接口。"""

    driver_name: str = "base"

    def __init__(
        self,
        system_prompt: str = "",
        on_tool_event: Callable[[dict[str, Any]], None] | None = None,
    ):
        self.system_prompt = system_prompt
        self.on_tool_event = on_tool_event
        self._context_providers: list[Callable[[], str]] = []
        self._cleanups: list[Callable[[], None]] = []

    def add_cleanup(self, fn: Callable[[], None]):
        """注册内核销毁时需释放的资源清理函数。"""
        self._cleanups.append(fn)

    def add_context_provider(self, provider: Callable[[], str]):
        """注册实时上下文注入函数（每次对话前动态拼接到上下文）"""
        self._context_providers.append(provider)

    def register_tools(
        self,
        schemas: list[dict[str, Any]],
        executor: Callable[[str, dict[str, Any]], str],
    ):
        """注册外部工具集合；不支持本地 Schema 工具的驱动可安全忽略。"""
        return

    def emit_tool_event(self, event: dict[str, Any]):
        if self.on_tool_event is None:
            return
        try:
            self.on_tool_event(event)
        except Exception as e:
            print(f"[{self.driver_name}] on_tool_event 回调异常: {e}")

    def build_context_text(self) -> str:
        parts = []
        if self.system_prompt:
            parts.append(self.system_prompt)
        for provider in self._context_providers:
            try:
                ctx = (provider() or "").strip()
                if ctx:
                    parts.append(ctx)
            except Exception as e:
                print(f"[{self.driver_name}] context_provider 异常: {e}")
        return "\n\n".join(parts)

    @abstractmethod
    def start_chat(
        self,
        user_text: str,
        cancel_event: threading.Event | None = None,
        on_text_delta: Callable[[str], None] | None = None,
    ) -> tuple[dict[str, str], threading.Event, queue.Queue]:
        """异步启动一轮流式对话，返回 (emotion_box, emotion_ready, sentence_q)。"""

    @abstractmethod
    def clear_history(self):
        """清空会话历史或重置对话会话。"""

    def get_info(self) -> dict[str, Any]:
        return {"driver": self.driver_name}

    def close(self):
        """释放内核持有的后台连接或子进程资源。"""
        for fn in self._cleanups:
            try:
                fn()
            except Exception as e:
                print(f"[{self.driver_name}] cleanup 异常: {e}")
        self._cleanups.clear()


def create_agent(
    system_prompt: str,
    on_tool_event: Callable[[dict[str, Any]], None] | None = None,
    on_permission_request: Callable[[dict[str, Any]], None] | None = None,
    driver: str | None = None,
    acp_cmd: str | None = None,
    acp_cwd: str | None = None,
    permission_mode: str | None = None,
    enable_herdr_mcp: bool | None = None,
    extra_mcp_configs: list[dict[str, Any]] | None = None,
) -> BaseAgent:
    """根据环境变量或显式参数创建 SimpleAgent 或 ACPAgent。"""
    from .simple_agent import SimpleAgent

    chosen_driver = (driver if driver is not None else os.getenv("AGENT_DRIVER", "simple")).strip().lower() or "simple"
    if chosen_driver == "acp":
        from .acp_agent import ACPAgent

        herdr_enabled = (
            enable_herdr_mcp
            if enable_herdr_mcp is not None
            else os.getenv("HERDR_ENABLED", "true").lower() == "true"
        )
        return ACPAgent(
            system_prompt=system_prompt,
            acp_cmd=(acp_cmd if acp_cmd is not None else os.getenv("ACP_CMD", "agy acp")).strip() or "agy acp",
            acp_cwd=(acp_cwd if acp_cwd is not None else os.getenv("ACP_CWD", "")).strip(),
            permission_mode=(permission_mode if permission_mode is not None else os.getenv("ACP_PERMISSION_MODE", "readonly")).strip().lower() or "readonly",
            timeout=float(os.getenv("ACP_TIMEOUT", "180.0")),
            permission_timeout=float(os.getenv("ACP_PERMISSION_TIMEOUT", "60.0")),
            enable_herdr_mcp=herdr_enabled,
            extra_mcp_configs=extra_mcp_configs,
            on_tool_event=on_tool_event,
            on_permission_request=on_permission_request,
        )

    if chosen_driver not in ("simple", "openai"):
        print(f"[Agent] 未知 AGENT_DRIVER={chosen_driver}，已回退为 simple")

    return SimpleAgent(
        base_url=os.getenv("LLM_BASE_URL", "https://api.siliconflow.cn/v1"),
        api_key=os.getenv("LLM_API_KEY", ""),
        model=os.getenv("LLM_MODEL", "Qwen/Qwen2.5-7B-Instruct"),
        system_prompt=system_prompt,
        temperature=float(os.getenv("LLM_TEMPERATURE", "0.7")),
        max_tokens=int(os.getenv("LLM_MAX_TOKENS", "150")),
        max_history=int(os.getenv("MAX_HISTORY", "12")),
        max_tool_steps=int(os.getenv("MAX_TOOL_STEPS", "2")),
        on_tool_event=on_tool_event,
    )


def __getattr__(name: str):
    if name == "VoiceAgent":
        from .simple_agent import SimpleAgent

        return SimpleAgent
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
