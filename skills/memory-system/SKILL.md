---
name: memory-system
description: 语义记忆系统使用指南：检索、自动捕获、分级 decay。当需要搜索记忆、手动捕获摘要、查看统计信息时使用。
user-invocable: true
---

# 记忆系统（Claude Memory）

语义检索 + 自动捕获 + 记忆分级。让 AI 跨会话记住上下文。

## 架构：双层记忆

```
全局记忆 (~/.claude/global-memory/memory/)        项目本地记忆 (<project>/.claude/memory/)
├── daily/    轻量索引（摘要+项目引用）                ├── daily/    完整对话记录
├── user/     用户画像                                ├── user/     项目相关用户信息
├── feedback/ 沟通偏好                                ├── feedback/ 项目反馈
├── project/  项目归档                                ├── project/  项目知识
└── reference/ 规则参考                               └── reference/ 参考
      ↑ 跨项目可见，所有对话自动注入                          ↑ 仅当前项目可见
```

## 工具

- `msearch <query>` — 语义搜索（语义+关键词混合）
  - 默认搜索全局记忆
  - `--project <path>` 搜索指定项目的本地记忆
  - 支持 `--scope/--importance/--raw/--json/--fast`
- `mcapture <text>` — 手动捕获摘要写入记忆
  - 在项目目录中：完整记录写项目本地，摘要写全局 daily
  - 在非项目目录：完整记录写全局 daily
- `mstats` — 记忆统计信息

## 自动捕获

每次对话自然结束时自动执行：
1. 回顾对话中新的重要信息（偏好、决策、项目上下文、用户反馈）
2. 用 `mcapture` 写入记忆
3. 重要性高（imp ≥ 3）的信息，单独写入对应分类目录

## 记忆分级（Tiering）

每个记忆文件的 YAML frontmatter 包含：
- `importance: 1-5` — 1=细节, 3=普通, 5=核心
- `decay: fast/normal/slow` — fast=30天半衰, normal=90天, slow=365天

三层体系：
- **Core** (imp 4-5, slow): 用户画像、关键决策、核心规则
- **Working** (imp 2-3, normal): 项目状态、偏好
- **Peripheral** (imp 1, fast): 会话笔记、临时细节

## 记忆自动注入

每次发消息时，`UserPromptSubmit` 钩子以当前消息为 query 进行语义搜索（BM25 + 分级），将最相关的 Top-5 记忆写入 `/tmp/.claude_memory_context.json`。

回答前读取该文件，评分 > 0.3 的相关记忆用于回答上下文。不是全量注入，而是按需检索。
