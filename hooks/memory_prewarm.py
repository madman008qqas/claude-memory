#!/usr/bin/env python3
"""
SessionStart hook — Pre-warm the msearch embedding cache.

Builds the embedding cache on session start so the UserPromptSubmit
hook doesn't have to wait for model loading.
"""

import json, os, subprocess, sys, warnings
from datetime import datetime
warnings.filterwarnings("ignore")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PLUGIN_ROOT = os.path.dirname(SCRIPT_DIR)
MSEARCH = os.path.join(PLUGIN_ROOT, "scripts", "msearch.py")
CACHE_FILE = os.path.expanduser("~/.claude/global-memory/memories.json")


def main():
    # Only build if cache doesn't exist or is invalid
    if os.path.exists(CACHE_FILE):
        try:
            with open(CACHE_FILE) as f:
                cache = json.load(f)
            if cache.get("version") == 2 and cache.get("embeddings"):
                paths = cache.get("paths", [])
                if not paths or os.path.exists(paths[0]):
                    print(json.dumps({"decision": "approve"}), flush=True)
                    return
        except Exception:
            pass

    # Build the cache — no query, just embed all files
    try:
        result = subprocess.run(
            [sys.executable, MSEARCH, "--update"],
            capture_output=True, text=True, timeout=60,
        )
        if result.returncode != 0:
            with open("/tmp/claude-prewarm-error.log", "a") as f:
                f.write(f"[{datetime.now()}] msearch --update failed (rc={result.returncode}):\n{result.stderr}\n")
    except subprocess.TimeoutExpired:
        with open("/tmp/claude-prewarm-error.log", "a") as f:
            f.write(f"[{datetime.now()}] msearch --update timed out\n")
    except Exception as e:
        with open("/tmp/claude-prewarm-error.log", "a") as f:
            f.write(f"[{datetime.now()}] msearch --update error: {e}\n")

    print(json.dumps({"decision": "approve"}), flush=True)


if __name__ == "__main__":
    main()
