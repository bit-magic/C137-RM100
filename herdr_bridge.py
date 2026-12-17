import json
import os
import re
import subprocess
from typing import Any

ANSI_RE = re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")


def _cfg(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def _timeout() -> float:
    try:
        return max(0.5, float(os.getenv("HERDR_TIMEOUT", "6.0")))
    except ValueError:
        return 6.0


def _strip_ansi(text: str) -> str:
    return ANSI_RE.sub("", text).strip()


def _base_cmd() -> list[str]:
    cmd = [_cfg("HERDR_BIN", "herdr") or "herdr"]
    machine = _cfg("HERDR_MACHINE")
    session = _cfg("HERDR_SESSION")
    if machine:
        cmd += ["--machine", machine]
    elif session:
        cmd += ["--session", session]
    return cmd


def _validate_target(target: str, label: str = "target") -> str | None:
    t = (target or "").strip()
    if not t:
        return f"{label} 不能为空"
    if t.startswith("-"):
        return f"非法的 {label}: {t}"
    return None


def _run(args: list[str]) -> tuple[bool, str]:
    cmd = _base_cmd() + args
    timeout = _timeout()
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        out = _strip_ansi(proc.stdout or "")
        err = _strip_ansi(proc.stderr or "")
        if proc.returncode != 0:
            return False, err or out or f"exit code {proc.returncode}"
        return True, out
    except FileNotFoundError:
        return False, f"未找到命令: {cmd[0]}，请检查 PATH 或 .env 中的 HERDR_BIN"
    except subprocess.TimeoutExpired:
        return False, f"执行超时 ({timeout}s)"
    except Exception as e:
        return False, str(e)


def _trim_text(text: str, max_chars: int = 1600) -> str:
    if len(text) <= max_chars:
        return text
    return "...(已截断前文)\n" + text[-max_chars:]


def list_agents() -> str:
    """列出所有识别到的 Coding Agent 及其状态（idle/working/blocked/done/unknown）"""
    ok, out = _run(["agent", "list"])
    if not ok:
        return f"查询 agent 失败: {out}"
    return _trim_text(out or "当前没有运行中的 agent。", 2000)


def list_panes(workspace_id: str = "") -> str:
    """列出所有终端 pane（可选按 workspace_id 过滤，如 w1）"""
    args = ["pane", "list"]
    ws = (workspace_id or "").strip()
    if ws:
        if ws.startswith("-"):
            return f"非法的 workspace_id: {ws}"
        args += ["--workspace", ws]
    ok, out = _run(args)
    if not ok:
        return f"查询 pane 失败: {out}"
    return _trim_text(out or "当前没有运行中的 pane。", 2000)


def read_output(target: str, is_agent: bool = True, lines: int = 40) -> str:
    """读取 agent 或 pane 最近的终端输出（recent-unwrapped）"""
    if err := _validate_target(target):
        return err
    target = target.strip()
    lines = max(10, min(int(lines), 120))
    prefix = ["agent", "read"] if is_agent else ["pane", "read"]
    ok, out = _run(prefix + [target, "--source", "recent-unwrapped", "--lines", str(lines)])
    if not ok and is_agent:
        # 若按 agent 读取失败（例如普通 shell pane），自动回退到 pane read
        ok, out = _run(["pane", "read", target, "--source", "recent-unwrapped", "--lines", str(lines)])
    if not ok:
        return f"读取 {target} 失败: {out}"

    # 若返回 JSON 且含文本字段，提取出来减少无关字段干扰
    try:
        data = json.loads(out)
        if isinstance(data, dict):
            res = data.get("result") or data
            for key in ("text", "output", "content"):
                if isinstance(res, dict) and isinstance(res.get(key), str):
                    return _trim_text(res[key])
    except json.JSONDecodeError:
        pass
    return _trim_text(out or "(无输出)")


def prompt_agent(target: str, text: str) -> str:
    """向空闲/就绪的 agent 提交新任务（不阻塞等待完成；若 agent 处于 blocked 会被拒绝）"""
    if err := _validate_target(target):
        return err
    target = target.strip()
    if not text:
        return "任务内容不能为空"
    safe_text = f" {text}" if text.startswith("-") else text
    ok, out = _run(["agent", "prompt", target, safe_text])
    if not ok:
        return f"向 agent({target}) 发送任务失败: {out}"
    return f"已向 agent({target}) 提交任务。" + (f" 返回: {_trim_text(out, 300)}" if out else "")


def send_keys_to_agent(target: str, keys: list[str]) -> str:
    """向 agent 发送逻辑按键（用于 blocked 审批确认或中断，如 ['y', 'enter']、['esc']、['ctrl+c']）"""
    if err := _validate_target(target):
        return err
    target = target.strip()
    if not keys:
        return "keys 不能为空"
    clean_keys = [str(k) for k in keys if str(k)]
    if not clean_keys or any(k.startswith("--") for k in clean_keys):
        return "包含非法的按键参数"
    ok, out = _run(["agent", "send-keys", target] + clean_keys)
    if not ok:
        return f"向 agent({target}) 发送按键失败: {out}"
    return f"已向 agent({target}) 发送按键: {' '.join(clean_keys)}"


def run_pane_command(pane_id: str, command: str) -> str:
    """在普通 shell pane 中执行终端命令"""
    if err := _validate_target(pane_id, "pane_id"):
        return err
    pane_id = pane_id.strip()
    if not command:
        return "command 不能为空"
    safe_cmd = f" {command}" if command.startswith("-") else command
    ok, out = _run(["pane", "run", pane_id, safe_cmd])
    if not ok:
        return f"在 pane({pane_id}) 执行命令失败: {out}"
    return f"已在 pane({pane_id}) 提交命令: {command}"


# 提供给 tts_server.py 的 OpenAI 兼容 Tool Schema
HERDR_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "herdr_list_agents",
            "description": "查看当前所有 Herdr Coding Agent 的名称、pane_id 和状态（idle、working、blocked、done、unknown）。当用户问任务进度、有没有卡住、有哪些 Agent 时优先调用。",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "herdr_list_panes",
            "description": "查看 Herdr 中所有终端 pane（包含非 Agent 的普通终端/服务）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "workspace_id": {"type": "string", "description": "可选，工作区 ID，如 w1"},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "herdr_read_output",
            "description": "读取指定 Agent 或 pane 最近的终端输出，用于查看 blocked 弹窗内容、报错原因或最新回复。",
            "parameters": {
                "type": "object",
                "properties": {
                    "target": {"type": "string", "description": "Agent 名称（如 reviewer）或 pane_id（如 w1:p1）"},
                    "is_agent": {"type": "boolean", "description": "目标是否为 Agent，默认 true"},
                    "lines": {"type": "integer", "description": "读取行数，默认 40"},
                },
                "required": ["target"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "herdr_prompt_agent",
            "description": "向处于 idle 或 done 状态的 Agent 发送自然语言任务指令。注意：如果 Agent 处于 blocked 状态，不要用此工具，改用 herdr_send_keys。",
            "parameters": {
                "type": "object",
                "properties": {
                    "target": {"type": "string", "description": "Agent 名称或 pane_id"},
                    "text": {"type": "string", "description": "要发送的任务指令"},
                },
                "required": ["target", "text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "herdr_send_keys",
            "description": "向 Agent 发送逻辑按键，用于回复 blocked 审批确认或打断任务（例如 ['y', 'enter']、['n', 'enter']、['enter']、['esc']、['ctrl+c']）。发送中断或拒绝前应先向用户口头确认。",
            "parameters": {
                "type": "object",
                "properties": {
                    "target": {"type": "string", "description": "Agent 名称或 pane_id"},
                    "keys": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "逻辑按键列表，如 ['y', 'enter'] 或 ['ctrl+c']",
                    },
                },
                "required": ["target", "keys"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "herdr_run_pane_command",
            "description": "在普通 shell pane 中运行一条终端命令。",
            "parameters": {
                "type": "object",
                "properties": {
                    "pane_id": {"type": "string", "description": "目标 pane_id，如 w1:p2"},
                    "command": {"type": "string", "description": "要执行的命令"},
                },
                "required": ["pane_id", "command"],
            },
        },
    },
]


def execute_tool(name: str, args: dict[str, Any]) -> str:
    if name == "herdr_list_agents":
        return list_agents()
    if name == "herdr_list_panes":
        return list_panes(str(args.get("workspace_id", "")))
    if name == "herdr_read_output":
        return read_output(
            str(args.get("target", "")),
            bool(args.get("is_agent", True)),
            int(args.get("lines", 40)),
        )
    if name == "herdr_prompt_agent":
        return prompt_agent(str(args.get("target", "")), str(args.get("text", "")))
    if name == "herdr_send_keys":
        return send_keys_to_agent(str(args.get("target", "")), list(args.get("keys") or []))
    if name == "herdr_run_pane_command":
        return run_pane_command(str(args.get("pane_id", "")), str(args.get("command", "")))
    return f"未知工具: {name}"

def get_snapshot_agents() -> list[dict[str, Any]]:
    """拉取 herdr api snapshot，返回附带 workspace 名称的 Agent 状态列表"""
    ok, out = _run(["api", "snapshot"])
    if not ok or not out:
        return []
    try:
        data = json.loads(out)
        snap = data.get("result", {}).get("snapshot", {})
        ws_map = {
            w.get("workspace_id"): w.get("label") or w.get("workspace_id", "")
            for w in (snap.get("workspaces") or [])
        }
        agents = []
        for a in (snap.get("agents") or []):
            ws_id = a.get("workspace_id", "")
            agents.append({
                "pane_id": a.get("pane_id", ""),
                "agent": a.get("name") or a.get("agent") or "agent",
                "status": a.get("agent_status", "unknown"),
                "workspace": ws_map.get(ws_id, ws_id),
            })
        return agents
    except Exception:
        return []
