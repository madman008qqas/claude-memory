#!/usr/bin/env python3
"""
mcapture — Auto-capture hook for Claude Code.

Detects project context automatically:
  - If CWD has .claude/ dir: auto-initializes .claude/memory/,
    writes full record there, summary index to global daily.
  - Otherwise: writes full record to global daily (original behavior).

Can be used as a Stop hook or called directly.
Usage:
  mcapture "summary of what happened in this session"
"""

import os
import select
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import detect_or_init_project
from msearch import auto_capture


def main():
    if len(sys.argv) > 1:
        summary = " ".join(sys.argv[1:])
    else:
        # Check stdin for data with 0.5s timeout to avoid blocking
        if select.select([sys.stdin], [], [], 0.5)[0]:
            summary = sys.stdin.read().strip()
            if not summary:
                print("Usage: mcapture <summary text>")
                sys.exit(1)
        else:
            print("Usage: mcapture <summary text>")
            sys.exit(1)

    project_path = detect_or_init_project()
    if project_path:
        auto_capture(summary, source="hook", project_path=project_path)
    else:
        auto_capture(summary, source="hook")


if __name__ == "__main__":
    main()
