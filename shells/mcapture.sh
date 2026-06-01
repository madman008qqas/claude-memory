#!/bin/bash
# mcapture — Auto-capture entry (shell wrapper)
PLUGIN_DIR="$(cd "$(dirname "$0")/.." && pwd)"
exec python3 "$PLUGIN_DIR/scripts/mcapture.py" "$@"
