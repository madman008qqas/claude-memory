#!/usr/bin/env python3
"""Stop hook — 对话结束时自动保存摘要到 daily + 发送通知。

读取 Stop 事件的 last_assistant_message，提取摘要写入全局 daily。
"""

import json, os, re, subprocess, sys, time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PLUGIN_ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, os.path.join(PLUGIN_ROOT, "scripts"))
from lib import detect_or_init_project, condense_summary, is_trivial

MSEARCH = os.path.join(PLUGIN_ROOT, "scripts", "msearch.py")
PYTHON = sys.executable


def _send_notification(summary):
    """macOS 通知弹窗。"""
    title = "Claude 任务完成"
    if not summary:
        body = "✨ 任务已完成"
    elif len(summary) > 100:
        truncated = summary[:100]
        last_space = truncated.rfind(" ")
        if last_space > 30:
            truncated = truncated[:last_space]
        body = truncated + "…"
    else:
        body = summary
    escaped_title = title.replace('"', '\\"')
    escaped_body = body.replace('"', '\\"').replace("\n", " | ")
    script = (
        f'display notification "{escaped_body}" '
        f'with title "{escaped_title}" '
        f'subtitle "Claude Code" sound name "codex-notification"'
    )
    try:
        subprocess.run(["osascript", "-e", script], capture_output=True, timeout=5)
    except Exception:
        pass


def main():
    data = None
    try:
        raw = sys.stdin.buffer.read()
        if raw:
            data = json.loads(raw.decode())
    except Exception:
        pass

    last_msg = data.get("last_assistant_message", "") if data else ""
    summary = condense_summary(last_msg)

    project_path = detect_or_init_project()

    if summary and is_trivial(summary):
        summary = ""

    if summary and len(summary) > 20:
        try:
            cmd = [PYTHON, MSEARCH, "--capture", summary, "--source", "hook"]
            if project_path:
                cmd += ["--project", project_path]
            subprocess.run(cmd, capture_output=True, timeout=30)
        except Exception:
            pass

    time.sleep(2)
    _send_notification(summary)

    print(json.dumps({"decision": "approve"}), flush=True)


if __name__ == "__main__":
    main()
