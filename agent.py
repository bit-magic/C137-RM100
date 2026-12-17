import json
import queue
import re
import threading
import time
from typing import Any, Callable

import requests

STRONG_PUNCT = set("。！？!?;\n；")
WEAK_PUNCT = set("，,：:")


class VoiceAgent:
    """
    通用流式语音 Agent 核心：
    - 支持 OpenAI 兼容接口的流式输出与多轮 Tool Calling
    - 支持动态上下文注入（context_provider）与多插件工具注册（register_tools）
    - 支持工具调用事件钩子（on_tool_event），便于外部追踪与 UI 展示
    - 内置情绪标签解析与低延迟流式切句，直接对接流式 TTS
    """

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        system_prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        max_history: int = 999,
        max_tool_steps: int = 99,
        timeout: float = 120.0,
        on_tool_event: Callable[[dict[str, Any]], None] | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.system_prompt = system_prompt
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_history = max_history
        self.max_tool_steps = max_tool_steps
        self.timeout = timeout
        self.on_tool_event = on_tool_event

        self.history: list[dict[str, Any]] = []
        self._history_lock = threading.Lock()
        self._tls = threading.local()

        self._tool_schemas: list[dict[str, Any]] = []
        self._tool_executors: dict[str, Callable[[str, dict[str, Any]], str]] = {}
        self._context_providers: list[Callable[[], str]] = []

    def _get_session(self) -> requests.Session:
        sess = getattr(self._tls, "session", None)
        if sess is None:
            sess = requests.Session()
            self._tls.session = sess
        return sess

    def register_tools(
        self,
        schemas: list[dict[str, Any]],
        executor: Callable[[str, dict[str, Any]], str],
    ):
        """注册一组 OpenAI Tool Schema 及其统一执行函数"""
        for schema in schemas:
            fn_name = (schema.get("function") or {}).get("name")
            if not fn_name:
                continue
            self._tool_schemas.append(schema)
            self._tool_executors[fn_name] = executor

    def add_context_provider(self, provider: Callable[[], str]):
        """注册实时上下文注入函数（每次对话前动态拼接到 system prompt）"""
        self._context_providers.append(provider)

    def clear_history(self):
        with self._history_lock:
            self.history.clear()

    def _emit_tool_event(self, event: dict[str, Any]):
        if self.on_tool_event is None:
            return
        try:
            self.on_tool_event(event)
        except Exception as e:
            print(f"[Agent] on_tool_event 回调异常: {e}")

    def _build_system_prompt(self) -> str:
        parts = [self.system_prompt]
        for provider in self._context_providers:
            try:
                ctx = (provider() or "").strip()
                if ctx:
                    parts.append(ctx)
            except Exception as e:
                print(f"[Agent] context_provider 异常: {e}")
        return "\n\n".join(parts)

    def _stream_once(
        self,
        messages: list[dict[str, Any]],
        allow_tools: bool,
        emotion_box: dict[str, str],
        emotion_ready: threading.Event,
        sentence_q: queue.Queue,
        cancel_event: threading.Event | None = None,
    ) -> tuple[str, list[dict[str, Any]], bool]:
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": True,
        }
        if allow_tools and self._tool_schemas:
            payload["tools"] = self._tool_schemas
            payload["tool_choice"] = "auto"

        full_clean_reply: list[str] = []
        prefix_buf = ""
        emotion_parsed = False
        seg_buf = ""
        sent_any = False
        tool_calls_map: dict[int, dict[str, Any]] = {}

        with self._get_session().post(
            url, headers=headers, json=payload, stream=True, timeout=self.timeout
        ) as resp:
            resp.raise_for_status()
            resp.encoding = "utf-8"
            for raw_line in resp.iter_lines(decode_unicode=True):
                if cancel_event and cancel_event.is_set():
                    break
                if not raw_line or not raw_line.startswith("data:"):
                    continue
                data_str = raw_line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    chunk_json = json.loads(data_str)
                except json.JSONDecodeError:
                    continue

                choices = chunk_json.get("choices") or []
                if not choices:
                    continue
                delta_obj = choices[0].get("delta") or {}

                # 1) 捕获流式 tool_calls
                for tc in delta_obj.get("tool_calls") or []:
                    idx = tc.get("index", 0)
                    if idx not in tool_calls_map:
                        tool_calls_map[idx] = {
                            "id": tc.get("id") or f"call_{int(time.time() * 1000)}_{idx}",
                            "type": "function",
                            "function": {"name": "", "arguments": ""},
                        }
                    if tc.get("id"):
                        tool_calls_map[idx]["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        tool_calls_map[idx]["function"]["name"] += fn["name"]
                    if fn.get("arguments"):
                        tool_calls_map[idx]["function"]["arguments"] += fn["arguments"]

                # 2) 捕获普通文本流并解析首部情绪标签
                delta = delta_obj.get("content") or ""
                if not delta:
                    continue

                if not emotion_parsed:
                    prefix_buf += delta
                    stripped = prefix_buf.lstrip()
                    if not stripped:
                        continue
                    if stripped.startswith("["):
                        if "]" in stripped:
                            m = re.match(
                                r"^\[(normal|happy|thinking)\]\s*(.*)$",
                                stripped,
                                re.IGNORECASE | re.DOTALL,
                            )
                            if m:
                                emotion_box["emotion"] = m.group(1).lower()
                                rest = m.group(2)
                            else:
                                rest = stripped
                            emotion_parsed = True
                            emotion_ready.set()
                            delta = rest
                        elif len(stripped) > 16:
                            emotion_parsed = True
                            emotion_ready.set()
                            delta = stripped
                        else:
                            continue
                    else:
                        emotion_parsed = True
                        emotion_ready.set()
                        delta = stripped

                if not delta:
                    continue

                full_clean_reply.append(delta)
                for ch in delta:
                    seg_buf += ch
                    weak_min_len = 4 if not sent_any else 6
                    if ch in STRONG_PUNCT or (ch in WEAK_PUNCT and len(seg_buf) >= weak_min_len):
                        clean_seg = seg_buf.strip()
                        if clean_seg:
                            sentence_q.put(clean_seg)
                            sent_any = True
                        seg_buf = ""

        if tool_calls_map:
            if not emotion_parsed and prefix_buf.strip():
                sentence_q.put(prefix_buf.strip())
                sent_any = True
                full_clean_reply.append(prefix_buf.strip())
            elif seg_buf.strip():
                sentence_q.put(seg_buf.strip())
                sent_any = True
                full_clean_reply.append(seg_buf.strip())
            return "".join(full_clean_reply).strip(), [tool_calls_map[i] for i in sorted(tool_calls_map.keys())], sent_any

        if not emotion_parsed:
            emotion_ready.set()
            if prefix_buf.strip():
                sentence_q.put(prefix_buf.strip())
                sent_any = True
                full_clean_reply.append(prefix_buf.strip())
        elif seg_buf.strip():
            sentence_q.put(seg_buf.strip())
            sent_any = True

        return "".join(full_clean_reply).strip(), [], sent_any

    def _run_loop(
        self,
        user_text: str,
        emotion_box: dict[str, str],
        emotion_ready: threading.Event,
        sentence_q: queue.Queue,
        cancel_event: threading.Event | None = None,
    ):
        with self._history_lock:
            history_snapshot = list(self.history)

        messages: list[dict[str, Any]] = (
            [{"role": "system", "content": self._build_system_prompt()}]
            + history_snapshot
            + [{"role": "user", "content": user_text}]
        )
        sent_any_sentence = False
        final_text = ""

        try:
            total_rounds = self.max_tool_steps + 1
            for step in range(total_rounds):
                if cancel_event and cancel_event.is_set():
                    break
                allow_tools = step < self.max_tool_steps
                if not allow_tools:
                    messages.append({
                        "role": "user",
                        "content": "请直接根据上面的工具返回结果，用一句话口语回答我，不要再调用任何工具，也不要输出任何标签。",
                    })

                text, tool_calls, sent_now = self._stream_once(
                    messages, allow_tools, emotion_box, emotion_ready, sentence_q, cancel_event
                )
                sent_any_sentence = sent_any_sentence or sent_now

                if cancel_event and cancel_event.is_set():
                    break
                if not tool_calls:
                    final_text = text
                    break

                messages.append({"role": "assistant", "content": text or None, "tool_calls": tool_calls})
                for tc in tool_calls:
                    if cancel_event and cancel_event.is_set():
                        break
                    call_id = tc["id"]
                    fn_name = tc["function"]["name"]
                    raw_args = tc["function"]["arguments"] or "{}"
                    try:
                        args = json.loads(raw_args)
                    except json.JSONDecodeError:
                        args = {}

                    t_tool = time.time()
                    ts_str = time.strftime("%H:%M:%S")
                    self._emit_tool_event({
                        "phase": "start",
                        "call_id": call_id,
                        "step": step + 1,
                        "name": fn_name,
                        "args": args,
                        "ts": ts_str,
                    })

                    executor = self._tool_executors.get(fn_name)
                    if executor is None:
                        result = f"未注册的工具: {fn_name}"
                    else:
                        print(f"[Agent Tool] 调用 {fn_name}({args})")
                        result = executor(fn_name, args)
                        print(f"[Agent Tool] 返回 ({len(result)} chars)")

                    elapsed_ms = int((time.time() - t_tool) * 1000)
                    preview = result[:400] + ("..." if len(result) > 400 else "")
                    self._emit_tool_event({
                        "phase": "end",
                        "call_id": call_id,
                        "step": step + 1,
                        "name": fn_name,
                        "args": args,
                        "elapsed_ms": elapsed_ms,
                        "result_len": len(result),
                        "result_preview": preview,
                        "ts": ts_str,
                    })

                    messages.append({
                        "role": "tool",
                        "tool_call_id": call_id,
                        "content": result,
                    })

            cancelled = bool(cancel_event and cancel_event.is_set())
            if final_text and not cancelled:
                with self._history_lock:
                    self.history.append({"role": "user", "content": user_text})
                    self.history.append({"role": "assistant", "content": final_text})
                    if len(self.history) > self.max_history:
                        self.history = self.history[-self.max_history :]
                print(f"[Agent] 完成 [{emotion_box['emotion']}]: {final_text}")

        except Exception as e:
            print(f"[Agent] Stream Error: {e}")
            emotion_ready.set()
        finally:
            emotion_ready.set()
            if not sent_any_sentence and not (cancel_event and cancel_event.is_set()):
                sentence_q.put("抱歉，刚才处理中断了，请再试一次。")
            sentence_q.put(None)

    def start_chat(
        self,
        user_text: str,
        cancel_event: threading.Event | None = None,
    ) -> tuple[dict[str, str], threading.Event, queue.Queue]:
        """异步启动一轮流式对话，返回 (emotion_box, emotion_ready, sentence_q)"""
        emotion_box = {"emotion": "normal"}
        emotion_ready = threading.Event()
        sentence_q: queue.Queue = queue.Queue()
        threading.Thread(
            target=self._run_loop,
            args=(user_text, emotion_box, emotion_ready, sentence_q, cancel_event),
            daemon=True,
        ).start()
        return emotion_box, emotion_ready, sentence_q
