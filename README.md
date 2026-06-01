# claude-memory

语义记忆系统 for Claude Code：BM25 检索 + 自动捕获 + 分级 decay，让 AI 跨会话记住上下文。

## 安装

```bash
git clone https://github.com/madman008qqas/claude-memory.git
cd claude-memory
bash setup.sh
```

然后在 `~/.claude/settings.json` 中注册插件：

```json
{
  "enabledPlugins": {
    "claude-memory@local": true
  },
  "extraKnownMarketplaces": {
    "local": {
      "source": {
        "source": "local",
        "path": "/path/to/claude-memory"
      }
    }
  }
}
```

如果已有 CLAUDE.md 中记忆系统的规则，替换为：
```
记忆系统由 claude-memory 插件管理，详见 memory-system skill
```

## 功能

### 自动注入

每次发消息时，以消息内容为 query 进行语义搜索，将最相关的 Top-5 记忆自动注入 AI 上下文。回答前评分 > 0.3 的相关记忆会被实际使用。

### 手动搜索

```
msearch "你的查询"
msearch "查询" --scope feedback       # 限定范围
msearch "查询" --importance 3        # 限定重要性
msearch "查询" --project /path/to/proj  # 搜索项目记忆
```

### 手动捕获

```
mcapture "这次对话讨论了 AMO 策略的关节角度设定"
```

### 统计

```
mstats
```

## 记忆目录

```
~/.claude/global-memory/memory/
├── daily/      每日对话摘要
├── user/       用户画像
├── feedback/   沟通偏好与反馈
├── project/    项目知识归档
└── reference/  技术参考与规则
```

## 分级体系

| 层级 | importance | decay | 说明 |
|------|-----------|-------|------|
| Core | 4-5 | slow (365天) | 用户画像、核心决策 |
| Working | 2-3 | normal (90天) | 项目状态、偏好 |
| Peripheral | 1 | fast (30天) | 会话笔记、临时细节 |

## 工作原理

```
UserPromptSubmit hook
  → 用当前消息搜索全局 + 项目记忆（BM25 + 分级）
  → Top-5 结果写入 /tmp/.claude_memory_context.json
  → AI 回答前读取，使用相关记忆

Stop hook
  → 提取最后一条 AI 消息的摘要
  → 写入 daily（全局 + 项目双层）
```

## 许可

MIT
