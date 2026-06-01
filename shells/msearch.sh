#!/bin/bash
# msearch — Semantic Memory Search (shell wrapper)
PLUGIN_DIR="$(cd "$(dirname "$0")/.." && pwd)"
exec python3 "$PLUGIN_DIR/scripts/msearch.py" "$@"
