"""通用 MCP (Model Context Protocol) 客户端管理器，支持 stdio 与 HTTP 传输，供 SimpleAgent 与 ACPAgent 共用。"""

import hashlib
import json
import os
import queue
import re
import subprocess
import threading
from typing import Any

import requests

from core import ROOT_DIR

BASE_DIR = ROOT_DIR
MCP_PROTOCOL_VERSION = "2024-11-05"
_SAFE_NAME_RE = re.compile(r"[^a-zA-Z0-9_-]+")


def _trim_text(text: str, max_chars: int = 3200) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n...(已截断)"


def _sanitize_fn_name(server_name: str, tool_name: str, used: set[str]) -> str:
    s = _SAFE_NAME_RE.sub("_", server_name).strip("_") or "srv"
    t = _SAFE_NAME_RE.sub("_", tool_name).strip("_") or "tool"
    base = f"mcp_{s}_{t}"
    if len(base) > 64:
        digest = hashlib.sha1(f"{server_name}:{tool_name}".encode("utf-8")).hexdigest()[:6]
        base = f"{base[:57]}_{digest}"
    candidate = base
    idx = 2
    while candidate in used:
        suffix = f"_{idx}"
        candidate = f"{base[:64 - len(suffix)]}{suffix}"
        idx += 1
    used.add(candidate)
    return candidate


def _normalize_entry(name: str, cfg: dict[str, Any]) -> dict[str, Any] | None:
    if not isinstance(cfg, dict) or cfg.get("enabled") is False:
        return None
    srv_name = str(cfg.get("name") or name or "").strip()
    if not srv_name:
        return None

    url = str(cfg.get("url") or "").strip()
    command = str(cfg.get("command") or "").strip()
    if url:
        headers = cfg.get("headers") if isinstance(cfg.get("headers"), dict) else {}
        return {
            "name": srv_name,
            "transport": "http",
            "url": url,
            "headers": {str(k): str(v) for k, v in headers.items()},
        }
    if command:
        args = [str(a) for a in (cfg.get("args") or [])]
        env = cfg.get("env") if isinstance(cfg.get("env"), dict) else {}
        cwd = str(cfg.get("cwd") or "").strip()
        return {
            "name": srv_name,
            "transport": "stdio",
            "command": command,
            "args": args,
            "env": {str(k): str(v) for k, v in env.items()},
            "cwd": cwd,
        }
    return None


def load_mcp_configs() -> list[dict[str, Any]]:
    """
    从环境变量 MCP_SERVERS（JSON 字符串）或 MCP_SERVERS_FILE（默认 ./mcp_servers.json）加载外部 MCP Server 配置。
    兼容标准 {"mcpServers": {"name": {...}}} 与列表 [{"name": "...", ...}] 两种格式。
    """
    raw_obj: Any = None
    raw_env = os.getenv("MCP_SERVERS", "").strip()
    if raw_env:
        try:
            raw_obj = json.loads(raw_env)
        except Exception as e:
            print(f"[MCP] 解析环境变量 MCP_SERVERS 失败: {e}")
            return []
    else:
        cfg_file = os.getenv("MCP_SERVERS_FILE", "").strip() or os.path.join(BASE_DIR, "mcp_servers.json")
        if os.path.exists(cfg_file):
            try:
                with open(cfg_file, "r", encoding="utf-8") as f:
                    raw_obj = json.load(f)
            except Exception as e:
                print(f"[MCP] 读取 {cfg_file} 失败: {e}")
                return []

    if raw_obj is None:
        return []

    servers_map_or_list = raw_obj.get("mcpServers", raw_obj) if isinstance(raw_obj, dict) else raw_obj
    entries: list[dict[str, Any]] = []
    if isinstance(servers_map_or_list, dict):
        for k, v in servers_map_or_list.items():
            norm = _normalize_entry(str(k), v)
            if norm:
                entries.append(norm)
    elif isinstance(servers_map_or_list, list):
        for i, item in enumerate(servers_map_or_list):
            if isinstance(item, dict):
                norm = _normalize_entry(str(item.get("name") or f"mcp{i + 1}"), item)
                if norm:
                    entries.append(norm)
    return entries


class _StdioMcpConn:
    """单条 stdio MCP 子进程 JSON-RPC 2.0 连接。"""

    def __init__(self, cfg: dict[str, Any], timeout: float = 12.0):
        self.cfg = cfg
        self.name = cfg["name"]
        self.timeout = timeout
        self._proc: subprocess.Popen | None = None
        self._write_lock = threading.Lock()
        self._pending_lock = threading.Lock()
        self._pending: dict[int, queue.Queue] = {}
        self._next_id = 0

    def _start(self):
        env = os.environ.copy()
        env.update(self.cfg.get("env") or {})
        cwd = self.cfg.get("cwd") or BASE_DIR
        self._proc = subprocess.Popen(
            [self.cfg["command"]] + list(self.cfg.get("args") or []),
            cwd=cwd,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        threading.Thread(target=self._reader_loop, args=(self._proc,), daemon=True).start()
        threading.Thread(target=self._stderr_loop, args=(self._proc,), daemon=True).start()

    def _stderr_loop(self, proc: subprocess.Popen):
        if proc.stderr is None:
            return
        try:
            for line in proc.stderr:
                clean = line.strip()
                if clean:
                    print(f"[MCP:{self.name} stderr] {clean[:200]}")
        except Exception:
            pass

    def _reader_loop(self, proc: subprocess.Popen):
        if proc.stdout is None:
            return
        try:
            for raw in proc.stdout:
                line = raw.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(msg, dict) and "id" in msg and "method" not in msg:
                    with self._pending_lock:
                        q = self._pending.get(msg["id"])
                    if q is not None:
                        q.put(msg)
        finally:
            if self._proc is proc:
                with self._pending_lock:
                    for q in self._pending.values():
                        try:
                            q.put_nowait({"error": {"message": f"MCP({self.name}) 子进程已断开"}})
                        except queue.Full:
                            pass

    def rpc(self, method: str, params: dict[str, Any] | None = None, is_notification: bool = False) -> Any:
        if self._proc is None or self._proc.poll() is not None:
            self._start()

        if is_notification:
            line = json.dumps({"jsonrpc": "2.0", "method": method, "params": params or {}}, ensure_ascii=False) + "\n"
            with self._write_lock:
                assert self._proc and self._proc.stdin
                self._proc.stdin.write(line)
                self._proc.stdin.flush()
            return None

        with self._pending_lock:
            self._next_id += 1
            req_id = self._next_id
            q: queue.Queue = queue.Queue(maxsize=1)
            self._pending[req_id] = q

        line = json.dumps({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params or {}}, ensure_ascii=False) + "\n"
        try:
            with self._write_lock:
                assert self._proc and self._proc.stdin
                self._proc.stdin.write(line)
                self._proc.stdin.flush()
            msg = q.get(timeout=self.timeout)
        finally:
            with self._pending_lock:
                self._pending.pop(req_id, None)

        if "error" in msg and msg["error"] is not None:
            err = msg["error"]
            raise RuntimeError(err.get("message") or str(err))
        return msg.get("result")

    def initialize_and_list(self) -> list[dict[str, Any]]:
        self.rpc(
            "initialize",
            {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "c137-rm100", "version": "1.0.0"},
            },
        )
        self.rpc("notifications/initialized", {}, is_notification=True)
        res = self.rpc("tools/list", {})
        return list((res or {}).get("tools") or [])

    def call_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        return self.rpc("tools/call", {"name": name, "arguments": args}) or {}

    def close(self):
        proc = self._proc
        self._proc = None
        if proc is not None:
            if proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=2.0)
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


class _HttpMcpConn:
    """单条 Streamable HTTP / JSON-RPC HTTP MCP 连接。"""

    def __init__(self, cfg: dict[str, Any], timeout: float = 15.0):
        self.cfg = cfg
        self.name = cfg["name"]
        self.url = cfg["url"]
        self.timeout = timeout
        self._session = requests.Session()
        self._session_id = ""
        self._next_id = 0
        self._lock = threading.Lock()

    def _parse_response(self, resp: requests.Response) -> dict[str, Any]:
        ctype = (resp.headers.get("Content-Type") or "").lower()
        if "text/event-stream" in ctype:
            last_json: dict[str, Any] = {}
            for line in resp.text.splitlines():
                if line.startswith("data:"):
                    raw = line[5:].strip()
                    if not raw or raw == "[DONE]":
                        continue
                    try:
                        parsed = json.loads(raw)
                        if isinstance(parsed, dict):
                            last_json = parsed
                    except json.JSONDecodeError:
                        continue
            return last_json
        return resp.json() if resp.content else {}

    def rpc(self, method: str, params: dict[str, Any] | None = None, is_notification: bool = False) -> Any:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            **(self.cfg.get("headers") or {}),
        }
        with self._lock:
            if self._session_id:
                headers["Mcp-Session-Id"] = self._session_id

            if is_notification:
                payload = {"jsonrpc": "2.0", "method": method, "params": params or {}}
                resp = self._session.post(self.url, json=payload, headers=headers, timeout=self.timeout)
                resp.raise_for_status()
                return None

            self._next_id += 1
            payload = {"jsonrpc": "2.0", "id": self._next_id, "method": method, "params": params or {}}
            resp = self._session.post(self.url, json=payload, headers=headers, timeout=self.timeout)
            resp.raise_for_status()
            sid = resp.headers.get("Mcp-Session-Id")
            if sid:
                self._session_id = sid
            msg = self._parse_response(resp)

        if "error" in msg and msg["error"] is not None:
            err = msg["error"]
            raise RuntimeError(err.get("message") or str(err))
        return msg.get("result")

    def initialize_and_list(self) -> list[dict[str, Any]]:
        self.rpc(
            "initialize",
            {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "c137-rm100", "version": "1.0.0"},
            },
        )
        try:
            self.rpc("notifications/initialized", {}, is_notification=True)
        except Exception:
            pass
        res = self.rpc("tools/list", {})
        return list((res or {}).get("tools") or [])

    def call_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        return self.rpc("tools/call", {"name": name, "arguments": args}) or {}

    def close(self):
        try:
            self._session.close()
        except Exception:
            pass


def _extract_mcp_result_text(result: dict[str, Any]) -> str:
    content = result.get("content")
    parts: list[str] = []
    if isinstance(content, list):
        for block in content:
            if isinstance(block, dict):
                if block.get("type") == "text":
                    parts.append(str(block.get("text") or ""))
                elif "text" in block:
                    parts.append(str(block["text"]))
                else:
                    parts.append(json.dumps(block, ensure_ascii=False))
            else:
                parts.append(str(block))
    elif content is not None:
        parts.append(str(content))

    text = "\n".join(p for p in parts if p).strip()
    if not text and result.get("structuredContent") is not None:
        text = json.dumps(result["structuredContent"], ensure_ascii=False)
    if result.get("isError"):
        text = f"[MCP 工具报错] {text or '未知错误'}"
    return _trim_text(text or "(无输出)")


class McpClientManager:
    """管理所有已配置的外部 MCP Server 连接，导出 OpenAI Tool Schema 与统一执行器。"""

    def __init__(self, configs: list[dict[str, Any]] | None = None):
        self.configs = configs if configs is not None else load_mcp_configs()
        self._conns: dict[str, _StdioMcpConn | _HttpMcpConn] = {}
        self._tool_map: dict[str, tuple[str, str]] = {}
        self._schemas: list[dict[str, Any]] = []
        self._status: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def connect_all(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        with self._lock:
            self._close_locked()
            used_names: set[str] = set()

            for cfg in self.configs:
                name = cfg["name"]
                transport = cfg["transport"]
                conn = _HttpMcpConn(cfg) if transport == "http" else _StdioMcpConn(cfg)
                try:
                    raw_tools = conn.initialize_and_list()
                    count = 0
                    for tool in raw_tools:
                        raw_tool_name = str(tool.get("name") or "").strip()
                        if not raw_tool_name:
                            continue
                        fn_name = _sanitize_fn_name(name, raw_tool_name, used_names)
                        params_schema = tool.get("inputSchema")
                        if not isinstance(params_schema, dict):
                            params_schema = {"type": "object", "properties": {}}
                        elif "type" not in params_schema:
                            params_schema = {"type": "object", **params_schema}
                        if params_schema.get("type") == "object" and "properties" not in params_schema:
                            params_schema = {**params_schema, "properties": {}}

                        desc = str(tool.get("description") or "").strip() or f"MCP({name}) 工具 {raw_tool_name}"
                        self._schemas.append({
                            "type": "function",
                            "function": {
                                "name": fn_name,
                                "description": f"[MCP:{name}] {desc}",
                                "parameters": params_schema,
                            },
                        })
                        self._tool_map[fn_name] = (name, raw_tool_name)
                        count += 1

                    self._conns[name] = conn
                    self._status.append({
                        "name": name,
                        "transport": transport,
                        "tools": count,
                        "connected": True,
                        "error": "",
                    })
                    print(f"[MCP] 已连接 {name} ({transport}) -> {count} 个工具")
                except Exception as e:
                    conn.close()
                    self._status.append({
                        "name": name,
                        "transport": transport,
                        "tools": 0,
                        "connected": False,
                        "error": str(e),
                    })
                    print(f"[MCP] 连接 {name} ({transport}) 失败: {e}")

            return list(self._schemas), list(self._status)

    def get_schemas(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._schemas)

    def get_status(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._status)

    def execute_tool(self, fn_name: str, args: dict[str, Any]) -> str:
        with self._lock:
            target = self._tool_map.get(fn_name)
            conn = self._conns.get(target[0]) if target else None
        if not target or conn is None:
            return f"未找到 MCP 工具: {fn_name}"
        srv_name, raw_tool_name = target
        try:
            res = conn.call_tool(raw_tool_name, args or {})
            return _extract_mcp_result_text(res)
        except Exception as e:
            return f"调用 MCP({srv_name}.{raw_tool_name}) 失败: {e}"

    @staticmethod
    def to_acp_mcp_servers(configs: list[dict[str, Any]], supports_http: bool = False) -> list[dict[str, Any]]:
        """将外部 MCP 配置转换为 ACP session/new.mcpServers 格式。"""
        out: list[dict[str, Any]] = []
        for cfg in configs:
            if cfg["transport"] == "http":
                if not supports_http:
                    continue
                headers = [{"name": k, "value": v} for k, v in (cfg.get("headers") or {}).items()]
                out.append({
                    "type": "http",
                    "name": cfg["name"],
                    "url": cfg["url"],
                    "headers": headers,
                })
            elif cfg["transport"] == "stdio":
                env_list = [{"name": k, "value": v} for k, v in (cfg.get("env") or {}).items()]
                out.append({
                    "name": cfg["name"],
                    "command": cfg["command"],
                    "args": list(cfg.get("args") or []),
                    "env": env_list,
                })
        return out

    def _close_locked(self):
        for conn in self._conns.values():
            conn.close()
        self._conns.clear()
        self._tool_map.clear()
        self._schemas.clear()
        self._status.clear()

    def close(self):
        with self._lock:
            self._close_locked()
