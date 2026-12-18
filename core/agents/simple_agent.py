"""OpenAI 兼容接口的 SimpleAgent 内核实现（支持流式对话与本地 Tool Calling）。"""

import json
import queue
import threading
import time
from typing import Any, Callable

import requests

from . import BaseAgent, SpeechStreamParser


class SimpleAgent(BaseAgent):
    """基于 OpenAI 兼容 Chat Completions 的流式语音 Agent 内核。"""

    driver_name = "simple"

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
        super().__init__(system_prompt=system_prompt, on_tool_event=on_tool_event)
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_history = max_history
        self.max_tool_steps = max_tool_steps
        self.timeout = timeout

        self.history: list[dict[str, Any]] = []
        self._history_lock = threading.Lock()
        self._tls = threading.local()
        self._tool_schemas: list[dict[str, Any]] = []
        self._tool_executors: dict[str, Callable[[str, dict[str, Any]], str]] = {}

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
        for schema in schemas:
            fn_name = (schema.get("function") or {}).get("name")
            if not fn_name:
                continue
            self._tool_schemas.append(schema)
            self._tool_executors[fn_name] = executor

    def clear_history(self):
        with self._history_lock:
            self.history.clear()

    def get_info(self) -> dict[str, Any]:
        return {
            "driver": self.driver_name,
            "model": self.model,
            "base_url": self.base_url,
            "tools": len(self._tool_schemas),
        }

    def _stream_once(
        self,
        messages: list[dict[str, Any]],
        allow_tools: bool,
        emotion_box: dict[str, str],
        emotion_ready: threading.Event,
        sentence_q: queue.Queue,
        cancel_event: threading.Event | None = None,
        on_text_delta: Callable[[str], None] | None = None,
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

        parser = SpeechStreamParser(
            emotion_box=emotion_box,
            emotion_ready=emotion_ready,
            sentence_q=sentence_q,
            on_text_delta=on_text_delta,
        )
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

                delta = delta_obj.get("content") or ""
                if delta:
                    parser.feed(delta)

        full_text = parser.flush()
        sorted_calls = [tool_calls_map[i] for i in sorted(tool_calls_map.keys())] if tool_calls_map else []
        return full_text, sorted_calls, parser.sent_any

    def _run_loop(
        self,
        user_text: str,
        emotion_box: dict[str, str],
        emotion_ready: threading.Event,
        sentence_q: queue.Queue,
        cancel_event: threading.Event | None = None,
        on_text_delta: Callable[[str], None] | None = None,
    ):
        with self._history_lock:
            history_snapshot = list(self.history)

        messages: list[dict[str, Any]] = (
            [{"role": "system", "content": self.build_context_text()}]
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
                    messages,
                    allow_tools,
                    emotion_box,
                    emotion_ready,
                    sentence_q,
                    cancel_event,
                    on_text_delta=on_text_delta,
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
                    self.emit_tool_event({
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
                        print(f"[SimpleAgent Tool] 调用 {fn_name}({args})")
                        result = executor(fn_name, args)
                        print(f"[SimpleAgent Tool] 返回 ({len(result)} chars)")

                    elapsed_ms = int((time.time() - t_tool) * 1000)
                    preview = result[:400] + ("..." if len(result) > 400 else "")
                    self.emit_tool_event({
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
                print(f"[SimpleAgent] 完成 [{emotion_box['emotion']}]: {final_text}")

        except Exception as e:
            print(f"[SimpleAgent] Stream Error: {e}")
            emotion_ready.set()
        finally:
            emotion_ready.set()
            if not sent_any_sentence and not (cancel_event and cancel_event.is_set()):
                msg = "抱歉，刚才处理中断了，请再试一次。"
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
