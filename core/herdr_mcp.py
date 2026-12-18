"""将 herdr_bridge.py 暴露为标准 MCP (Model Context Protocol) 服务，支持 HTTP 与 stdio 双传输。"""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import sys
import threading
from typing import Any

if __package__ is None:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import herdr_bridge

MCP_PROTOCOL_VERSION = "2024-11-05"


def _mcp_tools_list() -> list[dict[str, Any]]:
    tools = []
    for schema in herdr_bridge.HERDR_TOOLS:
        fn = schema.get("function") or {}
        name = fn.get("name")
        if not name:
            continue
        tools.append({
            "name": name,
            "description": fn.get("description", ""),
            "inputSchema": fn.get("parameters") or {"type": "object", "properties": {}},
        })
    return tools


def handle_mcp_message(msg: dict[str, Any], on_tool_event=None) -> dict[str, Any] | None:
    """处理单条 MCP JSON-RPC 2.0 消息；通知类消息返回 None。"""
    req_id = msg.get("id")
    method = msg.get("method", "")
    params = msg.get("params") or {}

    if method.startswith("notifications/"):
        return None

    if method == "initialize":
        client_ver = params.get("protocolVersion") or MCP_PROTOCOL_VERSION
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": client_ver,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "herdr-mcp", "version": "1.0.0"},
            },
        }

    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}

    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": _mcp_tools_list()}}

    if method == "tools/call":
        tool_name = str(params.get("name") or "").strip()
        args = params.get("arguments") or {}
        if not isinstance(args, dict):
            args = {}
        if on_tool_event:
            try:
                on_tool_event({"phase": "start", "name": tool_name, "args": args})
            except Exception:
                pass
        try:
            text_out = herdr_bridge.execute_tool(tool_name, args)
            is_err = text_out.startswith("未知工具:")
        except Exception as e:
            text_out = f"MCP 执行异常: {e}"
            is_err = True
        if on_tool_event:
            try:
                on_tool_event({"phase": "end", "name": tool_name, "args": args, "result_preview": text_out})
            except Exception:
                pass
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "content": [{"type": "text", "text": text_out}],
                "isError": is_err,
            },
        }

    if req_id is None:
        return None
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


class HerdrMcpHttpServer:
    """绑定 127.0.0.1 临时端口的轻量本地 HTTP MCP 服务器（供 ACPAgent 挂载）。"""

    def __init__(self, on_tool_event=None):
        self.on_tool_event = on_tool_event
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.port: int = 0

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/mcp" if self.port else ""

    def start(self) -> str:
        if self._server is not None:
            return self.url

        outer = self

        class _McpHandler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(405)
                self.send_header("Allow", "POST, DELETE")
                self.end_headers()

            def do_DELETE(self):
                self.send_response(200)
                self.end_headers()

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b""
                try:
                    payload = json.loads(raw.decode("utf-8"))
                except Exception as e:
                    err = json.dumps({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(e)}}).encode("utf-8")
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Content-Length", str(len(err)))
                    self.end_headers()
                    self.wfile.write(err)
                    return

                if isinstance(payload, list):
                    responses = [r for item in payload if (r := handle_mcp_message(item, outer.on_tool_event)) is not None]
                    if not responses:
                        self.send_response(202)
                        self.end_headers()
                        return
                    body = json.dumps(responses, ensure_ascii=False).encode("utf-8")
                else:
                    resp = handle_mcp_message(payload, outer.on_tool_event)
                    if resp is None:
                        self.send_response(202)
                        self.end_headers()
                        return
                    body = json.dumps(resp, ensure_ascii=False).encode("utf-8")

                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format, *args):
                return

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _McpHandler)
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        print(f"[HerdrMCP] 本地 HTTP MCP 已启动 -> {self.url}")
        return self.url

    def stop(self):
        srv = self._server
        self._server = None
        self.port = 0
        if srv is not None:
            try:
                srv.shutdown()
                srv.server_close()
            except Exception:
                pass


def serve_stdio():
    """作为独立 stdio MCP 进程运行（供仅支持 stdio MCP 的 ACP 服务端拉起）。"""
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        resp = handle_mcp_message(msg)
        if resp is not None:
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    serve_stdio()
