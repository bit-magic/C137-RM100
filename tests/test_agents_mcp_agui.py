"""自动化测试：Agent 接口与双内核、MCP 双传输、Web Push、AG-UI 及 web/ 前端校验。"""

from http.server import ThreadingHTTPServer
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
import urllib.request

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec
import py_vapid
import requests

from core import ROOT_DIR, WEB_DIR, herdr_mcp, mcp_client, webpush_store
from core.agents import BaseAgent, SpeechStreamParser, VoiceAgent, create_agent
from core.agents.acp_agent import ACPAgent
from core.agents.simple_agent import SimpleAgent
import server
import tts_server


class TestSpeechAndFactory(unittest.TestCase):
    def test_speech_stream_parser(self):
        ebox = {"emotion": "normal"}
        eready = threading.Event()
        sq = queue.Queue()
        deltas = []
        p = SpeechStreamParser(ebox, eready, sq, on_text_delta=deltas.append)
        p.feed("[hap")
        self.assertFalse(eready.is_set())
        p.feed("py] 你好呀，今天")
        self.assertTrue(eready.is_set())
        self.assertEqual(ebox["emotion"], "happy")
        p.feed("天气真好！`code`")
        p.flush()
        sents = []
        while not sq.empty():
            sents.append(sq.get())
        self.assertIn("你好呀，", sents)
        self.assertTrue(any("code" in s for s in sents))
        self.assertNotIn("`", "".join(sents))

    def test_create_agent_and_alias(self):
        self.assertIs(VoiceAgent, SimpleAgent)
        with patch.dict(os.environ, {"AGENT_DRIVER": "simple"}):
            ag1 = create_agent("sys")
            self.assertIsInstance(ag1, SimpleAgent)
            self.assertIsInstance(ag1, BaseAgent)
        with patch.dict(os.environ, {"AGENT_DRIVER": "acp", "ACP_CMD": "echo ok"}):
            ag2 = create_agent("sys")
            self.assertIsInstance(ag2, ACPAgent)
            self.assertIsInstance(ag2, BaseAgent)


class TestMcpAndAgents(unittest.TestCase):
    def test_simple_agent_with_stdio_and_http_mcp(self):
        http_mcp = herdr_mcp.HerdrMcpHttpServer()
        http_url = http_mcp.start()
        try:
            configs = [
                {"name": "local_stdio", "transport": "stdio", "command": sys.executable, "args": ["-m", "core.herdr_mcp"], "env": {}, "cwd": ROOT_DIR},
                {"name": "remote_http", "transport": "http", "url": http_url, "headers": {}},
            ]
            with patch("core.herdr_bridge.execute_tool", return_value="pane w1:p1 running"):
                mgr = mcp_client.McpClientManager(configs)
                schemas, statuses = mgr.connect_all()
                self.assertEqual(len(schemas), 12)
                self.assertTrue(all(s["connected"] and s["tools"] == 6 for s in statuses))

                sa = SimpleAgent(base_url="http://127.0.0.1:1/v1", api_key="k", model="m", system_prompt="sys")
                sa.register_tools(schemas, mgr.execute_tool)
                sa.add_cleanup(mgr.close)

                fn_http = next(s["function"]["name"] for s in schemas if "remote_http" in s["function"]["name"] and "list_agents" in s["function"]["name"])
                turns = [
                    [
                        "data: " + json.dumps({"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c1", "function": {"name": fn_http, "arguments": "{}"}}]}}]}),
                        "data: [DONE]",
                    ],
                    [
                        "data: " + json.dumps({"choices": [{"delta": {"content": "[happy] 查到了，w1:p1正在跑。"}}]}),
                        "data: [DONE]",
                    ],
                ]
                idx_box = {"i": 0}

                class FakeStreamResp:
                    encoding = "utf-8"

                    def __init__(self, lines):
                        self._lines = lines

                    def raise_for_status(self):
                        pass

                    def iter_lines(self, decode_unicode=True):
                        return iter(self._lines)

                    def __enter__(self):
                        return self

                    def __exit__(self, *a):
                        pass

                orig_post = requests.Session.post

                def fake_post(self_sess, url, *a, **kw):
                    if url.endswith("/chat/completions"):
                        i = idx_box["i"]
                        idx_box["i"] += 1
                        return FakeStreamResp(turns[i])
                    return orig_post(self_sess, url, *a, **kw)

                tool_events = []
                sa.on_tool_event = tool_events.append
                with patch.object(requests.Session, "post", new=fake_post):
                    em, er, q_out = sa.start_chat("看看MCP")
                    self.assertTrue(er.wait(timeout=5.0))
                    sents = []
                    while True:
                        seg = q_out.get(timeout=5.0)
                        if seg is None:
                            break
                        sents.append(seg)
                self.assertEqual(em["emotion"], "happy")
                self.assertIn("w1:p1", "".join(sents))
                self.assertEqual([e["phase"] for e in tool_events], ["start", "end"])
                sa.close()
        finally:
            http_mcp.stop()

    def test_acp_agent_interactive_permission_and_http_mcp(self):
        mock_acp_code = """
import json, sys, urllib.request
for line in sys.stdin:
    line = line.strip()
    if not line: continue
    msg = json.loads(line)
    m, rid = msg.get("method"), msg.get("id")
    if m == "initialize":
        print(json.dumps({"jsonrpc":"2.0","id":rid,"result":{"protocolVersion":1,"agentCapabilities":{"mcpCapabilities":{"http":True}},"agentInfo":{"name":"MockACP"}}}), flush=True)
    elif m == "session/new":
        mcps = msg.get("params", {}).get("mcpServers", [])
        assert len(mcps) == 1 and mcps[0]["type"] == "http"
        req = urllib.request.Request(mcps[0]["url"], data=json.dumps({"jsonrpc":"2.0","id":1,"method":"tools/list"}).encode(), headers={"Content-Type":"application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=5) as r:
            assert len(json.loads(r.read().decode())["result"]["tools"]) == 6
        print(json.dumps({"jsonrpc":"2.0","id":rid,"result":{"sessionId":"s_1"}}), flush=True)
    elif m == "session/prompt":
        print(json.dumps({"jsonrpc":"2.0","method":"session/update","params":{"update":{"sessionUpdate":"tool_call","toolCallId":"tc1","kind":"edit","title":"修改配置","rawInput":{"f":"a"}}}}), flush=True)
        print(json.dumps({"jsonrpc":"2.0","id":9001,"method":"session/request_permission","params":{"toolCall":{"kind":"edit","title":"修改配置"},"options":[{"optionId":"allow_once","name":"允许","kind":"allow_once"},{"optionId":"reject_once","name":"拒绝","kind":"reject_once"}]}}), flush=True)
        perm_resp = json.loads(sys.stdin.readline())
        allow = perm_resp.get("result", {}).get("outcome", {}).get("optionId") == "allow_once"
        print(json.dumps({"jsonrpc":"2.0","method":"session/update","params":{"update":{"sessionUpdate":"tool_call_update","toolCallId":"tc1","status":"completed","rawOutput":"ok" if allow else "denied"}}}), flush=True)
        text = "[happy] 已完成。" if allow else "[thinking] 已拒绝。"
        print(json.dumps({"jsonrpc":"2.0","method":"session/update","params":{"update":{"sessionUpdate":"agent_message_chunk","content":{"type":"text","text":text}}}}), flush=True)
        print(json.dumps({"jsonrpc":"2.0","id":rid,"result":{"stopReason":"end_turn"}}), flush=True)
"""
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
            tf.write(mock_acp_code)
            mock_path = tf.name

        tool_events = []
        perm_events = []
        acp = ACPAgent(
            acp_cmd=f"{sys.executable} {mock_path}",
            permission_mode="ask",
            permission_timeout=5.0,
            enable_herdr_mcp=True,
            on_tool_event=tool_events.append,
            on_permission_request=perm_events.append,
        )
        try:
            em, er, q_out = acp.start_chat("帮我改一下")
            deadline = time.time() + 5.0
            while not perm_events and time.time() < deadline:
                time.sleep(0.05)
            self.assertEqual(len(perm_events), 1)
            self.assertTrue(acp.resolve_permission(perm_events[0]["permissionId"], allow=True))
            self.assertTrue(er.wait(timeout=5.0))
            sents = []
            while True:
                seg = q_out.get(timeout=5.0)
                if seg is None:
                    break
                sents.append(seg)
            self.assertEqual(em["emotion"], "happy")
            self.assertIn("已完成。", "".join(sents))
            self.assertEqual([t["phase"] for t in tool_events], ["start", "end"])
            self.assertEqual(acp.get_info()["mcp_herdr"], "http")
            acp.clear_history()
            self.assertEqual(acp.get_info()["session_id"], "")
        finally:
            acp.close()
            os.unlink(mock_path)


class TestServerWebAndWebPush(unittest.TestCase):
    def test_webpush_store_isolated(self):
        tmp_dir = tempfile.mkdtemp(prefix="wp_ut_")
        orig = (webpush_store.DATA_DIR, webpush_store.VAPID_FILE, webpush_store.SUBS_FILE)
        try:
            webpush_store.DATA_DIR = tmp_dir
            webpush_store.VAPID_FILE = os.path.join(tmp_dir, "vapid_keys.json")
            webpush_store.SUBS_FILE = os.path.join(tmp_dir, "push_subscriptions.json")
            webpush_store._vapid_instance = None
            webpush_store._vapid_public_b64 = ""
            webpush_store._subscriptions = {}
            webpush_store._subs_loaded = False

            webpush_store.init_webpush()
            cfg = webpush_store.get_config()
            self.assertTrue(cfg["available"])
            self.assertEqual(len(cfg["publicKey"]), 87)

            cli_priv = ec.generate_private_key(ec.SECP256R1())
            cli_pub_raw = cli_priv.public_key().public_bytes(serialization.Encoding.X962, serialization.PublicFormat.UncompressedPoint)
            p256dh = py_vapid.b64urlencode(cli_pub_raw)
            if isinstance(p256dh, bytes):
                p256dh = p256dh.decode()
            auth = py_vapid.b64urlencode(os.urandom(16))
            if isinstance(auth, bytes):
                auth = auth.decode()
            fake_sub = {"endpoint": "https://push.example.invalid/ut", "keys": {"p256dh": p256dh, "auth": auth}}
            self.assertEqual(webpush_store.save_subscription(fake_sub), 1)

            r_ok = requests.Response()
            r_ok.status_code = 201
            r_ok.reason = "Created"
            r_ok._content = b""
            with patch("pywebpush.requests.post", return_value=r_ok):
                self.assertEqual(webpush_store.send_test_push(fake_sub["endpoint"])["sent"], 1)

            r_gone = requests.Response()
            r_gone.status_code = 410
            r_gone.reason = "Gone"
            r_gone._content = b""
            with patch("pywebpush.requests.post", return_value=r_gone):
                webpush_store.send_test_push(fake_sub["endpoint"])
                self.assertEqual(webpush_store.get_config()["subscriptionCount"], 0)
        finally:
            webpush_store.DATA_DIR, webpush_store.VAPID_FILE, webpush_store.SUBS_FILE = orig
            webpush_store._vapid_instance = None
            webpush_store._vapid_public_b64 = ""
            webpush_store._subscriptions = {}
            webpush_store._subs_loaded = False
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def test_http_routes_agui_and_driver_switch(self):
        srv = ThreadingHTTPServer(("127.0.0.1", 0), server.RobotServerHandler)
        port = srv.server_address[1]
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            base = f"http://127.0.0.1:{port}"
            for path in ["/", "/test.html", "/sw.js", "/manifest.json", "/icon.svg", "/icon-180.png", "/icon-192.png", "/icon-512.png", "/agent/info", "/push/config"]:
                with urllib.request.urlopen(base + path, timeout=5) as r:
                    self.assertEqual(r.status, 200, path)

            with urllib.request.urlopen(base + "/agui/events", timeout=5) as sse:
                line = sse.readline().decode("utf-8").strip()
                self.assertTrue(line.startswith("data: "))
                snap = json.loads(line[6:])
                self.assertEqual(snap["type"], "STATE_SNAPSHOT")

            req_acp = urllib.request.Request(
                base + "/agent/switch",
                data=json.dumps({"driver": "acp", "acp_cmd": "agy acp", "permission_mode": "ask"}).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_acp, timeout=5) as r:
                d = json.loads(r.read().decode())
                self.assertTrue(d["ok"])
                self.assertEqual(d["driver"], "acp")

            req_simple = urllib.request.Request(
                base + "/agent/switch",
                data=json.dumps({"driver": "simple"}).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_simple, timeout=5) as r:
                self.assertEqual(json.loads(r.read().decode())["driver"], "simple")

            self.assertIs(tts_server.RobotServerHandler, server.RobotServerHandler)
            self.assertIs(tts_server.runtime, server.runtime)

            def fake_start_chat(user_text, cancel_event=None, on_text_delta=None):
                em = {"emotion": "happy"}
                er = threading.Event()
                sq = queue.Queue()

                def _run():
                    er.set()
                    if on_text_delta:
                        on_text_delta("测试")
                        on_text_delta("完成。")
                    sq.put("测试完成。")
                    sq.put(None)

                threading.Thread(target=_run, daemon=True).start()
                return em, er, sq

            q_agui = server.runtime.agui_bus.subscribe()
            try:
                with patch.object(server.runtime.get_agent(), "start_chat", side_effect=fake_start_chat):
                    req_chat = urllib.request.Request(
                        base + "/chat/text",
                        data=json.dumps({"text": "跑AGUI测试", "audio": False}).encode(),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req_chat, timeout=5) as r:
                        c_res = json.loads(r.read().decode())
                        self.assertEqual(c_res["emotion"], "happy")
                evs = []
                while not q_agui.empty():
                    evs.append(json.loads(q_agui.get_nowait()))
                ev_types = [e["type"] for e in evs]
                self.assertIn("RUN_STARTED", ev_types)
                self.assertIn("TEXT_MESSAGE_START", ev_types)
                self.assertIn("TEXT_MESSAGE_CONTENT", ev_types)
                self.assertIn("TEXT_MESSAGE_END", ev_types)
                self.assertIn("RUN_FINISHED", ev_types)
            finally:
                server.runtime.agui_bus.unsubscribe(q_agui)

            # Content-Length limit protection (413)
            req_big = urllib.request.Request(
                base + "/tts",
                data=b"x",
                headers={"Content-Type": "application/json", "Content-Length": str(server.MAX_JSON_BYTES + 10)},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(req_big, timeout=5)
            self.assertEqual(ctx.exception.code, 413)
            ctx.exception.close()
        finally:
            srv.shutdown()
            srv.server_close()

    def test_frontend_assets_syntax_and_dom_ids(self):
        sw_path = os.path.join(WEB_DIR, "sw.js")
        idx_path = os.path.join(WEB_DIR, "index.html")
        self.assertEqual(subprocess.run(["node", "--check", sw_path], capture_output=True).returncode, 0)

        with open(idx_path, "r", encoding="utf-8") as f:
            html_text = f.read()
        styles = re.findall(r"<style[^>]*>(.*?)</style>", html_text, re.S)
        self.assertEqual(len(styles), 1)
        self.assertEqual(styles[0].count("{"), styles[0].count("}"))

        scripts = re.findall(r"<script(?:\s[^>]*)?>(.*?)</script>", html_text, re.S)
        for sc in scripts:
            if not sc.strip():
                continue
            with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as tf:
                tf.write(sc)
                tf_path = tf.name
            try:
                res = subprocess.run(["node", "--check", tf_path], capture_output=True, text=True)
                self.assertEqual(res.returncode, 0, res.stderr)
            finally:
                os.unlink(tf_path)

        html_ids = set(re.findall(r"\bid=[\"']([^\"']+)[\"']", html_text))
        get_ids = sorted(set(re.findall(r"getElementById\([\"']([^\"']+)[\"']\)", html_text)))
        missing = [gid for gid in get_ids if gid not in html_ids]
        self.assertEqual(missing, [])
