#!/bin/bash
# mstats — Memory statistics (shell wrapper)
PLUGIN_DIR="$(cd "$(dirname "$0")/.." && pwd)"
exec python3 "$PLUGIN_DIR/scripts/mstats.py" "$@"
