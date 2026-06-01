#!/bin/bash
# claude-memory setup — 初始化记忆系统
# 用法: bash setup.sh

set -e

MEMORY_DIR="$HOME/.claude/global-memory/memory"
CACHE_FILE="$HOME/.claude/global-memory/memories.json"

echo "=== claude-memory setup ==="

# 1. 创建记忆目录结构
echo "[1/3] Creating memory directory structure..."
mkdir -p "$MEMORY_DIR"/{daily,user,feedback,project,reference}

# 创建 MEMORY.md 索引（如不存在）
if [ ! -f "$HOME/.claude/global-memory/MEMORY.md" ]; then
    cat > "$HOME/.claude/global-memory/MEMORY.md" << 'MEMEOF'
# Global Memory

Semantic memory store for Claude Code. Managed by claude-memory plugin.

## Categories
- `daily/` — lightweight daily session indexes
- `user/` — user profile and preferences
- `feedback/` — communication and workflow feedback
- `project/` — project-level knowledge archive
- `reference/` — technical references and rules
MEMEOF
fi

# 2. 预热 embedding 缓存
echo "[2/3] Building embedding cache (this may take a moment)..."
PLUGIN_DIR="$(cd "$(dirname "$0")" && pwd)"
python3 "$PLUGIN_DIR/scripts/msearch.py" --update 2>/dev/null || echo "  (cache will be built on first use)"

# 3. 完成提示
echo "[3/3] Done!"
echo ""
echo "=== Next steps ==="
echo "1. Add claude-memory to your Claude Code settings:"
echo "   In ~/.claude/settings.json, under enabledPlugins, add:"
echo '   "claude-memory@local": true'
echo ""
echo "2. If you have existing CLAUDE.md memory rules, replace them with:"
echo "   记忆系统由 claude-memory 插件管理，详见 memory-system skill"
echo ""
echo "3. Reload Claude Code or start a new session."
echo ""
echo "=== Memory directory: $MEMORY_DIR ==="
