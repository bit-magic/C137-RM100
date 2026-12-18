"""AG-UI (Agent-User Interaction Protocol) 标准事件构造与 SSE 广播器。"""

import json
import queue
import threading
import time
from typing import Any


def _ts() -> int:
    return int(time.time() * 1000)


def run_started(thread_id: str, run_id: str) -> dict[str, Any]:
    return {"type": "RUN_STARTED", "threadId": thread_id, "runId": run_id, "timestamp": _ts()}


def run_finished(thread_id: str, run_id: str) -> dict[str, Any]:
    return {"type": "RUN_FINISHED", "threadId": thread_id, "runId": run_id, "timestamp": _ts()}


def run_error(thread_id: str, run_id: str, message: str) -> dict[str, Any]:
    return {"type": "RUN_ERROR", "threadId": thread_id, "runId": run_id, "message": message, "timestamp": _ts()}


def text_message_start(message_id: str, role: str = "assistant") -> dict[str, Any]:
    return {"type": "TEXT_MESSAGE_START", "messageId": message_id, "role": role, "timestamp": _ts()}


def text_message_content(message_id: str, delta: str) -> dict[str, Any]:
    return {"type": "TEXT_MESSAGE_CONTENT", "messageId": message_id, "delta": delta, "timestamp": _ts()}


def text_message_end(message_id: str) -> dict[str, Any]:
    return {"type": "TEXT_MESSAGE_END", "messageId": message_id, "timestamp": _ts()}


def tool_call_start(tool_call_id: str, tool_call_name: str, parent_message_id: str | None = None) -> dict[str, Any]:
    ev: dict[str, Any] = {
        "type": "TOOL_CALL_START",
        "toolCallId": tool_call_id,
        "toolCallName": tool_call_name,
        "timestamp": _ts(),
    }
    if parent_message_id:
        ev["parentMessageId"] = parent_message_id
    return ev


def tool_call_args(tool_call_id: str, delta: str) -> dict[str, Any]:
    return {"type": "TOOL_CALL_ARGS", "toolCallId": tool_call_id, "delta": delta, "timestamp": _ts()}


def tool_call_end(tool_call_id: str) -> dict[str, Any]:
    return {"type": "TOOL_CALL_END", "toolCallId": tool_call_id, "timestamp": _ts()}


def tool_call_result(message_id: str, tool_call_id: str, content: str) -> dict[str, Any]:
    return {
        "type": "TOOL_CALL_RESULT",
        "messageId": message_id,
        "toolCallId": tool_call_id,
        "content": content,
        "role": "tool",
        "timestamp": _ts(),
    }


def state_snapshot(snapshot: dict[str, Any]) -> dict[str, Any]:
    return {"type": "STATE_SNAPSHOT", "snapshot": snapshot, "timestamp": _ts()}


def custom(name: str, value: Any) -> dict[str, Any]:
    return {"type": "CUSTOM", "name": name, "value": value, "timestamp": _ts()}


class AGUIBroadcaster:
    """线程安全的 AG-UI SSE 客户端订阅与事件广播管理器。"""

    def __init__(self):
        self._lock = threading.Lock()
        self._clients: list[queue.Queue] = []

    def subscribe(self, maxsize: int = 64) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=maxsize)
        with self._lock:
            self._clients.append(q)
        return q

    def unsubscribe(self, q: queue.Queue):
        with self._lock:
            if q in self._clients:
                self._clients.remove(q)

    def emit(self, event: dict[str, Any]):
        payload = json.dumps(event, ensure_ascii=False)
        with self._lock:
            targets = list(self._clients)
        for q in targets:
            try:
                q.put_nowait(payload)
            except queue.Full:
                pass
