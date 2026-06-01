#!/usr/bin/env python3
"""
UserPromptSubmit hook — Pre-compute memory search on user input.

Dual-scope search:
  1. Project local memory (if CWD has .claude/memory/)
  2. Global memory (always)

Merges results with source labels so response can prioritize project-relevant
memories over global ones.

Writes to /tmp/.claude_memory_context.json for CLAUDE.md rule to consume.
Uses --fast mode (BM25 + tiering, no ML model) so it runs in <100ms.
"""

import json, os, subprocess, sys, warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
warnings.filterwarnings("ignore")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PLUGIN_ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, os.path.join(PLUGIN_ROOT, "scripts"))
from lib import project_memory_exists, atomic_write_json

MEMORY_CACHE = "/tmp/.claude_memory_context.json"
MSEARCH = os.path.join(PLUGIN_ROOT, "scripts", "msearch.py")
PYTHON = sys.executable


def run_msearch(query, extra_args=None, limit=5):
    """Run msearch --fast --raw and return parsed results."""
    cmd = [PYTHON, MSEARCH, query, "--fast", "--raw", "--limit", str(limit)]
    if extra_args:
        cmd.extend(extra_args)
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        if result.returncode == 0 and result.stdout.strip():
            return json.loads(result.stdout.strip())
    except (json.JSONDecodeError, subprocess.TimeoutExpired, Exception):
        pass
    return []


def write_cache(memories=None, query=""):
    data = {"memories": memories or [], "query": query}
    atomic_write_json(MEMORY_CACHE, data)


def main():
    # ── Read user prompt from stdin ──
    prompt = ""
    try:
        raw = sys.stdin.buffer.read()
        if raw:
            data = json.loads(raw.decode())
            prompt = (
                data.get("text")
                or data.get("prompt")
                or data.get("content")
                or data.get("message")
                or ""
            )
    except Exception:
        pass

    if not prompt or len(prompt.strip()) < 5:
        write_cache()
        print(json.dumps({"decision": "approve"}), flush=True)
        return

    # ── Search global + project memory in parallel ──
    global_results = []
    project_results = []
    has_project_mem = project_memory_exists()

    futures = {}
    with ThreadPoolExecutor(max_workers=2) as executor:
        f1 = executor.submit(run_msearch, prompt.strip())
        futures[f1] = "global"

        if has_project_mem:
            f2 = executor.submit(run_msearch, prompt.strip(), ["--project", os.getcwd()])
            futures[f2] = "project"

        for future in as_completed(futures):
            source = futures[future]
            results = future.result()
            for m in results:
                m["source"] = source
                if source == "project":
                    project_results.append(m)
                else:
                    global_results.append(m)

    # ── Merge: project first (higher priority) then global ──
    # Deduplicate by source:path to avoid collisions across stores
    seen = set()
    merged = []
    for m in project_results + global_results:
        key = f"{m.get('source', 'global')}:{m.get('path', '')}"
        if key not in seen:
            seen.add(key)
            merged.append(m)

    # Sort: project results on top, then by score descending
    merged.sort(key=lambda m: (0 if m.get("source") == "project" else 1, -m.get("score", 0)))

    write_cache(merged[:5], prompt.strip())
    print(json.dumps({"decision": "approve"}), flush=True)


if __name__ == "__main__":
    main()
