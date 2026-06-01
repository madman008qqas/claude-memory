#!/usr/bin/env python3
"""
daily_processor.py — 每日日志自动提取与压缩

扫描 daily/ 中未处理的日志 → 评分 → LLM 提取 → 写入分类记忆 → 标记已处理。

用法:
  python3 daily_processor.py                # 处理 7 天前的日志
  python3 daily_processor.py --days 3       # 处理 3 天前的
  python3 daily_processor.py --all          # 处理所有未处理
  python3 daily_processor.py --dry-run      # 预览模式（不写入、不标记）
  python3 daily_processor.py --entry "..."  # 手动提取单条文本
"""

import argparse, fcntl, json, os, re, sys, time, uuid
from datetime import datetime, timezone, timedelta

try:
    import httpx
except ImportError:
    httpx = None

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import tokenize as _tokenize, cosine_sim_tokens as _cosine_sim_tokens
from lib import is_noise, LOW_VALUE_PATTERNS, atomic_write_json

# ── Configuration ─────────────────────────────────────────────

MEMORY_DIR = os.path.expanduser("~/.claude/global-memory/memory")
DAILY_DIR = os.path.join(MEMORY_DIR, "daily")
STATE_FILE = os.path.join(MEMORY_DIR, "daily_processor_state.json")

API_URL = (
    os.environ.get("ANTHROPIC_BASE_URL", "http://127.0.0.1:15721").rstrip("/")
    + "/v1/messages"
)
API_KEY = os.environ.get("ANTHROPIC_AUTH_TOKEN", "PROXY_MANAGED")
DEFAULT_MODEL = os.environ.get("ANTHROPIC_MODEL", "deepseek-v4-flash")  # 通过代理的 Claude Sonnet 等效模型

# ── Entry scoring patterns ────────────────────────────────────

HIGH_VALUE_PATTERNS = [
    # Decisions & conclusions
    r"\b(决定|决定|确认|确认|选择|agree|decided|confirmed|let'?s go with|going forward)\b",
    # User preferences / identity
    r"\b(喜欢|偏好|prefer|favorite|名字|name is|我是|我是|研究方向|专业|major)",
    # Technical solutions
    r"\b(解决|fix|solved|解决方案|方案|踩坑|坑|workaround|patch|修复|修复)\b",
    # Rules & constraints
    r"\b(规则|rule|必须|必须|不能|不能|限制|limit|constraint|注意|注意)\b",
    # Project-specific
    r"\b(项目|project|deploy|部署|上线|配置|config|架构|architecture)\b",
    # Memory system itself
    r"\b(记忆|memory|hook|msearch|mcapture)\b",
]

# LOW_VALUE_PATTERNS imported from lib

# ── 发现项目本地 daily 目录 ─────────────────────────────────

SCAN_ROOTS = [
    os.path.expanduser("~/studywork"),
    os.path.expanduser("~/Documents"),
    os.path.expanduser("~/Projects"),
]

def find_project_daily_dirs(state: dict) -> list[dict]:
    """扫描已知项目和常用目录，找到所有项目本地 daily/ 目录。

    返回: [{"project_root": "/path", "daily_dir": "/path/.claude/memory/daily", "project_name": "xxx"}, ...]
    """
    discovered = {}
    seen = set()

    # 1. 从 state 中读取已知项目
    known = state.get("known_projects", {})

    # 2. 扫描常用目录
    search_dirs = list(SCAN_ROOTS)
    for root_dir in search_dirs:
        if not os.path.isdir(root_dir):
            continue
        try:
            for entry in os.listdir(root_dir):
                candidate = os.path.join(root_dir, entry)
                daily_dir = os.path.join(candidate, ".claude", "memory", "daily")
                if os.path.isdir(daily_dir) and candidate not in seen:
                    seen.add(candidate)
                    discovered[candidate] = {
                        "project_root": candidate,
                        "daily_dir": daily_dir,
                        "project_name": entry,
                    }
        except PermissionError:
            continue

    # 3. 合并已知但尚未扫到的项目（如已被移走的目录）
    for proj_root, info in known.items():
        if proj_root not in discovered:
            daily_dir = os.path.join(proj_root, ".claude", "memory", "daily")
            if os.path.isdir(daily_dir):
                discovered[proj_root] = {
                    "project_root": proj_root,
                    "daily_dir": daily_dir,
                    "project_name": info.get("project_name", os.path.basename(proj_root)),
                }

    result = list(discovered.values())
    # 缓存到 state
    existing = state.get("known_projects", {})
    for p in result:
        existing[p["project_root"]] = {"project_name": p["project_name"]}
    state["known_projects"] = existing
    return result

def call_llm(system_prompt: str, user_prompt: str, model: str = DEFAULT_MODEL) -> dict | None:
    """调用本地代理 LLM（Anthropic Messages API）。返回 parsed JSON 或 None。"""
    if httpx is None:
        print("⚠️  httpx not installed, can't call LLM", file=sys.stderr)
        return None

    payload = {
        "model": model,
        "system": system_prompt,
        "messages": [
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.1,
        "max_tokens": 2000,
    }

    headers = {
        "x-api-key": API_KEY,
        "Content-Type": "application/json",
        "anthropic-version": "2023-06-01",
    }

    last_error = None
    for attempt in range(3):
        try:
            with httpx.Client(timeout=120) as client:
                resp = client.post(API_URL, json=payload, headers=headers)
                resp.raise_for_status()
                data = resp.json()
        except httpx.HTTPStatusError as e:
            print(f"⚠️  LLM API error: {e.response.status_code}", file=sys.stderr)
            try:
                print(f"   Body: {e.response.text[:300]}", file=sys.stderr)
            except Exception:
                pass
            last_error = e
        except httpx.TimeoutException:
            print("⚠️  LLM API timeout", file=sys.stderr)
            last_error = "timeout"
        except Exception as e:
            print(f"⚠️  LLM call failed: {e}", file=sys.stderr)
            last_error = e
        else:
            # Anthropic Messages API format
            try:
                content_blocks = data["content"]
                full_text = ""
                for block in content_blocks:
                    if block["type"] == "text":
                        full_text += block["text"]
                if not full_text:
                    return None
            except (KeyError, IndexError, TypeError):
                print("⚠️  Unexpected API response format", file=sys.stderr)
                return None

            result = _parse_llm_json(full_text)
            if result is not None:
                return result

        # Retry with exponential backoff
        if attempt < 2:
            sleep_time = [1, 4, 10][attempt]
            print(f"  ↻ Retrying in {sleep_time}s (attempt {attempt+2}/3)...", file=sys.stderr)
            time.sleep(sleep_time)

    return None


def _parse_llm_json(text: str) -> dict | None:
    """从 LLM 回复中提取 JSON（支持 markdown fence 包裹）。"""
    if not text:
        return None

    # Strip 思考过程
    think_end = text.lower().rfind("</think>")
    if think_end != -1:
        text = text[think_end + 8:]

    # Try markdown code block first
    fence = re.search(r"```(?:json)?\s*\n([\s\S]*?)```", text)
    if fence:
        text = fence.group(1).strip()

    # Find outermost { ... }
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    end = -1
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                end = i + 1
                break
    if end == -1:
        return None

    try:
        return json.loads(text[start:end])
    except json.JSONDecodeError:
        return None


# ── Entry Scoring ─────────────────────────────────────────────

def score_entry(text: str) -> float:
    """规则评分 0.0-1.0，决定是否需要 LLM 提取。"""
    t = text.strip()
    if not t or len(t) < 20:
        return 0.0

    # 低价值信号
    for p in LOW_VALUE_PATTERNS:
        if re.search(p, t, re.IGNORECASE | re.MULTILINE):
            return 0.0

    # 高价值信号
    high_hits = 0
    for p in HIGH_VALUE_PATTERNS:
        if re.search(p, t, re.IGNORECASE):
            high_hits += 1

    # 长度加分（长对话更可能有价值）
    length_bonus = min(len(t) / 500, 0.3)

    score = min(high_hits * 0.25 + length_bonus, 1.0)
    return score


# ── Daily file parsing ────────────────────────────────────────

ENTRY_SEPARATOR = re.compile(r"\n----\n")

def parse_daily_entries(filepath: str) -> list[dict]:
    """解析多条目 daily markdown 文件。返回 [{"meta": {...}, "body": "...", "raw": "..."}, ...]"""
    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        content = f.read()

    raw_entries = ENTRY_SEPARATOR.split(content)
    entries = []

    for raw in raw_entries:
        raw = raw.strip()
        if not raw:
            continue

        meta = {}
        body = raw

        if raw.startswith("---"):
            parts = raw.split("---", 2)
            if len(parts) >= 3:
                yaml_block = parts[1]
                body = parts[2].strip()
                try:
                    import yaml
                    parsed = yaml.safe_load(yaml_block)
                    if isinstance(parsed, dict):
                        meta = parsed
                except ImportError:
                    for line in yaml_block.strip().split("\n"):
                        m = re.match(r'^(\w+):\s*"?(.+?)"?\s*$', line.strip())
                        if m:
                            key, val = m.group(1), m.group(2).strip()
                            if val.startswith("[") and val.endswith("]") and "," in val:
                                val = [v.strip().strip('"').strip("'") for v in val[1:-1].split(",")]
                            meta[key] = val

        entries.append({"meta": meta, "body": body, "raw": raw})

    return entries


# ── Memory Writing ────────────────────────────────────────────

def write_memory_file(category: str, name: str, description: str, body: str,
                      importance: int = 3, decay: str = "normal", source: str = "daily-processor"):
    """写入分类记忆文件（带 fcntl 锁防竞态）。"""
    cat_dir = os.path.join(MEMORY_DIR, category)
    os.makedirs(cat_dir, exist_ok=True)

    slug = re.sub(r"[^a-z0-9-]", "", name.lower().replace(" ", "-"))
    fname = f"{slug}.md"
    fpath = os.path.join(cat_dir, fname)

    # 如果文件已存在，追加内容而非覆盖
    if os.path.exists(fpath):
        with open(fpath, "r+", encoding="utf-8") as f:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
            existing = f.read()
            # Append to body section (after first frontmatter)
            parts = existing.split("---", 2)
            if len(parts) >= 3:
                existing_body = parts[2].strip()

                # 去重检查：如果新内容和现有内容 token 重叠 > 50%，跳过
                existing_tokens = set(_tokenize(existing_body))
                new_tokens = set(_tokenize(body))
                if existing_tokens and new_tokens:
                    overlap = len(existing_tokens & new_tokens) / max(len(existing_tokens | new_tokens), 1)
                    if overlap > 0.5:
                        print(f"  ⏭️  Skipped (duplicate) → {category}/{fname}")
                        fcntl.flock(f.fileno(), fcntl.LOCK_UN)
                        return

                new_body = existing_body + "\n\n" + body
                new_content = f"---{parts[1]}---\n\n{new_body}\n"
            else:
                new_content = existing + "\n\n" + body
            f.seek(0)
            f.write(new_content)
            f.truncate()
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        print(f"  📝 Appended → {category}/{fname}")
    else:
        entry = f"""---
name: {slug}
description: {description}
type: {category}
importance: {importance}
decay: {decay}
created: {datetime.now(timezone.utc).strftime('%Y-%m-%d')}
source: {source}
---

{body}
"""
        with open(fpath, "w", encoding="utf-8") as f:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
            f.write(entry)
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        print(f"  📝 Created  → {category}/{fname}")


def write_project_memory_file(project_root: str, category: str, name: str, description: str, body: str,
                              importance: int = 2, decay: str = "fast", source: str = "daily-processor"):
    """写入项目本地 memory 文件（project_root/.claude/memory/{category}/{name}.md）。"""
    mem_dir = os.path.join(project_root, ".claude", "memory", category)
    os.makedirs(mem_dir, exist_ok=True)

    slug = re.sub(r"[^a-z0-9-]", "", name.lower().replace(" ", "-"))
    fname = f"{slug}.md"
    fpath = os.path.join(mem_dir, fname)

    if os.path.exists(fpath):
        with open(fpath, "r+", encoding="utf-8") as f:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
            existing = f.read()
            parts = existing.split("---", 2)
            if len(parts) >= 3:
                existing_body = parts[2].strip()
                existing_tokens = set(_tokenize(existing_body))
                new_tokens = set(_tokenize(body))
                if existing_tokens and new_tokens:
                    overlap = len(existing_tokens & new_tokens) / max(len(existing_tokens | new_tokens), 1)
                    if overlap > 0.5:
                        print(f"  ⏭️  Skipped (duplicate) → {category}/{fname} @ project")
                        fcntl.flock(f.fileno(), fcntl.LOCK_UN)
                        return
                new_body = existing_body + "\n\n" + body
                new_content = f"---{parts[1]}---\n\n{new_body}\n"
            else:
                new_content = existing + "\n\n" + body
            f.seek(0)
            f.write(new_content)
            f.truncate()
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        print(f"  📝 Appended → {category}/{fname} @ project")
    else:
        entry = f"""---
name: {slug}
description: {description}
type: {category}
importance: {importance}
decay: {decay}
created: {datetime.now(timezone.utc).strftime('%Y-%m-%d')}
source: {source}
---

{body}
"""
        with open(fpath, "w", encoding="utf-8") as f:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
            f.write(entry)
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        print(f"  📝 Created  → {category}/{fname} @ project")


# ── State Management ──────────────────────────────────────────

def load_state() -> dict:
    """加载处理状态。"""
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r") as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError):
            pass
    return {"version": 1, "processed": {}}


def save_state(state: dict):
    """保存处理状态（原子写入，防文件损坏）。"""
    os.makedirs(os.path.dirname(STATE_FILE), exist_ok=True)
    atomic_write_json(STATE_FILE, state)


def is_entry_processed(state: dict, rel_path: str, entry_idx: int) -> bool:
    """检查条目是否已处理。"""
    file_state = state.get("processed", {}).get(rel_path, {})
    return entry_idx in file_state.get("entries", [])


def mark_processed(state: dict, rel_path: str, entry_idx: int):
    """标记条目已处理。"""
    state.setdefault("processed", {}).setdefault(rel_path, {"entries": []})
    if entry_idx not in state["processed"][rel_path]["entries"]:
        state["processed"][rel_path]["entries"].append(entry_idx)


# ── LLM Extraction Prompt ─────────────────────────────────────

SYSTEM_PROMPT = """You are a memory extraction assistant. Extract valuable information from conversation logs and return structured JSON.

Extract memories in these categories:
- user: User identity, preferences, personal traits, background info (name, school, research direction, likes/dislikes)
- feedback: Communication preferences, how to work with this user, style rules, pet peeves
- project: Project-specific knowledge, architecture decisions, implementation details
- reference: Technical solutions, workarounds, gotchas, useful commands or configs

What to IGNORE entirely:
- Greetings, small talk, pleasantries
- One-time/temporary questions or answers
- System messages, metadata, channel info
- QQ/FB auto-reply logs
- Tool output, error logs, code snippets without context
- Session housekeeping ("收到", "好的", "ok", etc.)
- Vague or incomplete information

Return ONLY valid JSON, no other text:
{
  "has_value": true/false,
  "reason": "why this was judged valuable or not",
  "memories": [
    {
      "category": "user"|"feedback"|"project"|"reference",
      "name": "short-kebab-case-name",
      "description": "one-line summary in Chinese",
      "importance": 1-5 (5=must remember, 4=important, 3=useful, 2=nice to have, 1=trivial),
      "decay": "slow" (always useful) | "normal" (useful for months) | "fast" (useful for weeks),
      "scope": "global" | "project",
      "body": "formatted markdown content with details"
    }
  ]
}

The "scope" field indicates whether this memory is valuable across projects ("global") or only within its own project ("project"). Default to "global" if unsure. Memories like checkpoint paths, local commands, project-specific configs, dir structures, env setup details, experiment results are usually "project" scope."""


def build_extraction_prompt(entry_body: str, meta: dict, source_type: str = "global") -> str:
    """为单条日志条目构建提取 prompt。

    source_type: "global"（全局 daily）或 "project"（项目 daily）
    """
    created = meta.get("created", "unknown")
    source = meta.get("source", "unknown")

    scope_hint = ""
    if source_type == "project":
        scope_hint = """
This entry is from a PROJECT's daily log. Extract BOTH globally valuable info AND project-specific details:
- Tag cross-project info as scope: "global" (user preferences, technical solutions, architecture patterns)
- Tag project-only info as scope: "project" (checkpoint paths, local commands, project configs, env setup, experiment results, dir structures)

Project-scoped memories matter — they help maintain project context for future sessions in this project."""

    return f"""## Log Entry Metadata
Date: {created}
Source: {source}{scope_hint}

## Content to analyze:
{entry_body}

Extract any information worth preserving as long-term memory. If nothing is worth keeping, set has_value to false."""


# ── Entry extraction ──────────────────────────────────────────

def extract_from_entry(entry: dict, model: str, dry_run: bool = False, source_type: str = "global") -> list[dict] | None:
    """处理单条日志条目。返回提取到的记忆列表或 None（API 错误）。

    source_type: "global"（全局 daily）或 "project"（项目 daily）
    返回:
      - list[dict]: 提取到的记忆（可能为空列表，表示无价值）
      - None: API 调用失败，不应标记为已处理
    """
    body = entry["body"]
    meta = entry["meta"]

    # 1. 评分过滤
    score = score_entry(body)
    if score < 0.2:
        return []

    # 2. 如果 LLM 不可用，用高评分条目直接做简洁摘要
    if httpx is None:
        print(f"  ⚠️  Score {score:.2f} — httpx unavailable, skipping LLM call", file=sys.stderr)
        return []

    # 3. LLM 提取
    user_prompt = build_extraction_prompt(body, meta, source_type=source_type)
    result = call_llm(SYSTEM_PROMPT, user_prompt, model)

    if result is None:
        # API 调用失败（非无价值），调用方应跳过标记 processed
        return None

    if not result.get("has_value"):
        return []

    memories = result.get("memories", [])
    if not memories:
        return []

    return memories


# ── 噪音清理 ─────────────────────────────────────────────────

def _purge_noise_entries(fpath: str, state: dict, rel_path: str) -> int:
    """从 daily 文件中移除已处理的噪音条目。

    流程:
      1. 读取文件所有条目
      2. 标记已处理 + (is_noise 或 score < 0.2) 的条目为移除
      3. 重写文件（保留非噪音条目）
      4. 更新 state 中的索引映射

    返回移除的条目数。
    """
    with open(fpath, "r", encoding="utf-8") as f:
        content = f.read()

    raw_entries = ENTRY_SEPARATOR.split(content)
    if not raw_entries:
        return 0

    entries = parse_daily_entries(fpath)
    if not entries:
        return 0

    # 确定哪些条目要移除
    remove_set = set()
    for i, entry in enumerate(entries):
        if not is_entry_processed(state, rel_path, i):
            continue
        if is_noise(entry["body"]) or score_entry(entry["body"]) < 0.2:
            remove_set.add(i)

    if not remove_set:
        return 0

    # 重写文件（跳过噪音条目）
    new_raw = []
    old_to_new = {}
    new_idx = 0
    for i, raw in enumerate(raw_entries):
        raw_s = raw.strip()
        if not raw_s:
            continue
        if i in remove_set:
            continue
        new_raw.append(raw_s)
        old_to_new[i] = new_idx
        new_idx += 1

    new_content = "\n----\n".join(new_raw)
    # 确保文件末尾有换行
    if not new_content.endswith("\n"):
        new_content += "\n"

    # 如果所有条目都被清空，删除文件
    if new_content.strip() == "":
        os.remove(fpath)
        if rel_path in state.get("processed", {}):
            del state["processed"][rel_path]
        return len(remove_set)

    with open(fpath, "w", encoding="utf-8") as f:
        f.write(new_content)

    # 更新 state：重建索引映射（移除的条目后面的索引前移）
    if rel_path in state.get("processed", {}):
        old_entries = state["processed"][rel_path].get("entries", [])
        state["processed"][rel_path]["entries"] = sorted(
            [old_to_new[oi] for oi in old_entries if oi in old_to_new]
        )

    return len(remove_set)


# ── 记忆压缩 ─────────────────────────────────────────────────

# _tokenize and _cosine_sim_tokens imported from lib


def _parse_memory_file_simple(filepath):
    """简化版记忆文件解析，返回 {path, meta, body}。"""
    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        content = f.read()
    meta = {}
    body = content
    if content.startswith("---"):
        parts = content.split("---", 2)
        if len(parts) >= 3:
            try:
                import yaml
                parsed = yaml.safe_load(parts[1])
                if isinstance(parsed, dict):
                    meta = parsed
            except ImportError:
                for line in parts[1].strip().split("\n"):
                    m = re.match(r'^(\w+):\s*"?(.+?)"?\s*$', line.strip())
                    if m:
                        meta[m.group(1)] = m.group(2).strip()
            body = parts[2].strip()
    return {"path": os.path.basename(filepath), "meta": meta, "body": body}


def _compact_category(cat_name: str, state: dict, threshold: float = 0.85, dry_run: bool = False, base_dir: str = None) -> int:
    """压缩单个分类内的记忆：聚类合并高相似度条目。

    返回合并操作数（合并次数）。
    """
    if base_dir is None:
        base_dir = MEMORY_DIR
    cat_dir = os.path.join(base_dir, cat_name)
    if not os.path.isdir(cat_dir):
        return 0

    files = sorted(f for f in os.listdir(cat_dir) if f.endswith(".md"))
    if len(files) < 2:
        return 0

    entries = []
    for fname in files:
        fpath = os.path.join(cat_dir, fname)
        entries.append(_parse_memory_file_simple(fpath))
    n = len(entries)

    # 预计算所有实体的 token
    tokens_list = [_tokenize(e["body"] + " " + e["meta"].get("description", "")) for e in entries]

    # 贪心聚类
    used = set()
    clusters = []
    for i in range(n):
        if i in used:
            continue
        cluster = [i]
        used.add(i)
        for j in range(i + 1, n):
            if j in used:
                continue
            # 与聚类中的任一条高相似即可加入
            for ci in cluster:
                sim = _cosine_sim_tokens(tokens_list[ci], tokens_list[j])
                if sim >= threshold:
                    cluster.append(j)
                    used.add(j)
                    break
        if len(cluster) >= 2:
            clusters.append(cluster)

    if not clusters:
        return 0

    operations = 0
    for cluster in clusters:
        members = [entries[i] for i in cluster]
        # 选取最高重要性和最保守 decay
        best_imp = max(
            int(m["meta"].get("importance", 3)) for m in members
        )
        best_name = members[0]["meta"].get("name", "merged")
        best_desc = members[0]["meta"].get("description", "")
        decays = [str(m["meta"].get("decay", "normal")).lower().strip('"') for m in members]
        best_decay = "slow" if any(d == "slow" for d in decays) else ("normal" if any(d == "normal" for d in decays) else "fast")

        # 合并 body（去重行）
        seen_lines = set()
        merged_lines = []
        for m in members:
            for line in m["body"].split("\n"):
                stripped = line.strip()
                if stripped and stripped not in seen_lines:
                    seen_lines.add(stripped)
                    merged_lines.append(line)
        merged_body = "\n".join(merged_lines)

        if not dry_run:
            # 写入合并后的文件（用第一个成员的名字）
            fpath = os.path.join(cat_dir, files[cluster[0]])
            # 取最早的创建时间
            dates = []
            for m in members:
                c = m["meta"].get("created", "")
                if c:
                    dates.append(c)
            earliest = min(dates) if dates else datetime.now(timezone.utc).strftime("%Y-%m-%d")
            entry = f"""---
name: {best_name}
description: {best_desc}
type: {cat_name}
importance: {best_imp}
decay: {best_decay}
created: {earliest}
source: compactor
compacted_from: {len(members)}
---

{merged_body}
"""
            with open(fpath, "w", encoding="utf-8") as f:
                f.write(entry)

            # 归档源文件
            archive_dir = os.path.join(cat_dir, "archived")
            os.makedirs(archive_dir, exist_ok=True)
            for m in members[1:]:
                src = os.path.join(cat_dir, m["path"])
                if os.path.exists(src):
                    dst = os.path.join(archive_dir, m["path"])
                    os.rename(src, dst)

            print(f"    [compact] Merged {len(members)} files → {cat_name}/{files[cluster[0]]}")
        else:
            print(f"    [dry-run] Would merge {len(members)} files in {cat_name}/: {', '.join(files[i] for i in cluster)}")

        operations += 1

    return operations


# ── Main ──────────────────────────────────────────────────────

def main():
    import argparse
    parser = argparse.ArgumentParser(description="每日日志自动提取与压缩")
    parser.add_argument("--days", type=int, default=7, help="处理 N 天前的日志 (default: 7)")
    parser.add_argument("--all", action="store_true", help="处理所有未处理日志")
    parser.add_argument("--cleanup", type=int, default=0, help="删除 N 天前且已处理的原始日志条目（默认不删）")
    parser.add_argument("--dry-run", action="store_true", help="预览模式，不写入/标记")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="LLM 模型名")
    parser.add_argument("--no-scan-projects", action="store_true", help="不扫描项目本地 daily")
    parser.add_argument("--entry", default=None, help="手动提取单条文本")
    args = parser.parse_args()

    if args.entry:
        # 手动模式：处理单条文本
        memories = extract_from_entry({"body": args.entry, "meta": {"created": "now", "source": "manual"}}, args.model, args.dry_run)
        if memories:
            print(json.dumps(memories, indent=2, ensure_ascii=False))
        else:
            print("No valuable memories extracted.")
        return

    # ── 扫描 daily/ ──
    if not os.path.isdir(DAILY_DIR):
        print(f"📭 No daily directory at {DAILY_DIR}")
        return

    state = load_state()
    cutoff = datetime.now(timezone.utc) - timedelta(days=args.days) if not args.all else None
    total_entries = 0
    total_extracted = 0
    total_memories = 0
    actual_api_errors = 0
    purged_count = 0

    print(f"\n🧠 Daily Log Processor")
    print(f"{'='*50}")
    print(f"Threshold: {'all' if args.all else f'{args.days} days'}")
    print(f"Mode: {'DRY RUN' if args.dry_run else 'LIVE'}")
    print(f"Model: {args.model}")
    print()

    # 列出 daily 文件（按时间排序，旧的优先）
    daily_files = sorted(
        [f for f in os.listdir(DAILY_DIR) if f.endswith(".md") and f != "MEMORY.md"],
        key=lambda f: os.path.getmtime(os.path.join(DAILY_DIR, f)),
    )

    for fname in daily_files:
        fpath = os.path.join(DAILY_DIR, fname)
        rel_path = os.path.relpath(fpath, MEMORY_DIR)

        entries = parse_daily_entries(fpath)
        if not entries:
            continue

        file_has_work = False
        for idx, entry in enumerate(entries):
            # 跳过已处理
            if is_entry_processed(state, rel_path, idx):
                continue

            # 按日期过滤
            if cutoff is not None:
                created_str = entry["meta"].get("created", "")
                try:
                    created_dt = datetime.fromisoformat(created_str)
                    if created_dt.tzinfo is None:
                        created_dt = created_dt.replace(tzinfo=timezone.utc)
                    if created_dt > cutoff:
                        continue
                except (ValueError, TypeError):
                    pass

            total_entries += 1
            body_preview = entry["body"][:60].replace("\n", " ")

            print(f"  [{rel_path}:#{idx}] {body_preview}...")

            memories = extract_from_entry(entry, args.model, args.dry_run)

            if memories is None:
                print(f"    ⚠️  API error, will retry next run")
                actual_api_errors += 1
                continue

            if memories:
                total_memories += len(memories)
                print(f"    → {len(memories)} memory/memories extracted")

                for m in memories:
                    cat = m.get("category", "reference")
                    name = m.get("name", f"extracted-{uuid.uuid4().hex[:8]}")
                    desc = m.get("description", "")
                    imp = int(m.get("importance", 3))
                    decay = m.get("decay", "normal")
                    body = m.get("body", "")
                    print(f"      [{cat}] {desc} (imp={imp})")

                    if not args.dry_run:
                        write_memory_file(cat, name, desc, body, imp, decay)
            else:
                print(f"    → Nothing to extract")

            if not args.dry_run:
                mark_processed(state, rel_path, idx)
                file_has_work = True

        if file_has_work and not args.dry_run:
            save_state(state)

        if not file_has_work:
            noop = " (all processed)" if all(
                is_entry_processed(state, rel_path, i) for i in range(len(entries))
            ) else " (too recent)"
            print(f"  [{rel_path}] Skipped{noop}")

    # ── 扫描项目本地 daily ──
    project_total_entries = 0
    project_total_memories = 0
    projects = []
    if not args.no_scan_projects:
        projects = find_project_daily_dirs(state)
        if projects:
            print(f"\n  ├─ Project Dailies ──────────────────────")
            for proj in projects:
                pname = proj["project_name"]
                pdaily = proj["daily_dir"]
                proot = proj["project_root"]
                print(f"\n  [{pname}] {pdaily}")

                pfiles = sorted(
                    [f for f in os.listdir(pdaily) if f.endswith(".md")],
                    key=lambda f: os.path.getmtime(os.path.join(pdaily, f)),
                )
                if not pfiles:
                    print(f"    (empty)")
                    continue

                for fname in pfiles:
                    fpath = os.path.join(pdaily, fname)
                    # state key: project-relative path
                    state_key = f"project:{proot}:{fname}"
                    entries = parse_daily_entries(fpath)
                    if not entries:
                        continue

                    project_save_counter = 0
                    for idx, entry in enumerate(entries):
                        if is_entry_processed(state, state_key, idx):
                            continue

                        if cutoff is not None:
                            created_str = entry["meta"].get("created", "")
                            try:
                                created_dt = datetime.fromisoformat(created_str)
                                if created_dt.tzinfo is None:
                                    created_dt = created_dt.replace(tzinfo=timezone.utc)
                                if created_dt > cutoff:
                                    continue
                            except (ValueError, TypeError):
                                pass

                        project_total_entries += 1
                        body_preview = entry["body"][:60].replace("\n", " ")
                        print(f"    [{fname}:#{idx}] {body_preview}...")

                        memories = extract_from_entry(entry, args.model, args.dry_run, source_type="project")
                        if memories is None:
                            print(f"      ⚠️  API error, will retry next run")
                            actual_api_errors += 1
                            continue

                        if memories:
                            project_total_memories += len(memories)
                            for m in memories:
                                cat = m.get("category", "reference")
                                name = m.get("name", f"extracted-{uuid.uuid4().hex[:8]}")
                                desc = m.get("description", "")
                                imp = int(m.get("importance", 3))
                                decay = m.get("decay", "normal")
                                body = m.get("body", "")
                                scope = m.get("scope", "global")

                                if scope == "project":
                                    print(f"      → [project/{cat}] {desc} (imp={imp})")
                                    if not args.dry_run:
                                        write_project_memory_file(proot, cat, name, desc, body, imp, decay)
                                else:
                                    print(f"      → [global/{cat}] {desc} (imp={imp})")
                                    if not args.dry_run:
                                        write_memory_file(cat, name, desc, body, imp, decay)
                        else:
                            print(f"      → Nothing to extract")

                        if not args.dry_run:
                            mark_processed(state, state_key, idx)
                            project_save_counter += 1
                            if project_save_counter % 10 == 0:
                                save_state(state)

                    # Purge noise from project daily file (C6)
                    if not args.dry_run:
                        purged = _purge_noise_entries(fpath, state, state_key)
                        if purged > 0:
                            purged_count += purged

                if not args.dry_run:
                    save_state(state)

            total_entries += project_total_entries
            total_memories += project_total_memories

    # ── 清理旧日志 ──
    cleaned_count = 0
    if args.cleanup > 0 and not args.dry_run:
        cleanup_cutoff = datetime.now(timezone.utc) - timedelta(days=args.cleanup)
        for fname in daily_files:
            fpath = os.path.join(DAILY_DIR, fname)
            rel_path = os.path.relpath(fpath, MEMORY_DIR)

            # 只处理所有条目都已被处理的文件
            entries = parse_daily_entries(fpath)
            if not entries:
                continue

            all_done = all(
                is_entry_processed(state, rel_path, i) for i in range(len(entries))
            )
            if not all_done:
                continue

            # 检查文件日期
            try:
                mtime = datetime.fromtimestamp(os.path.getmtime(fpath), tz=timezone.utc)
                if mtime > cleanup_cutoff:
                    continue
            except Exception:
                continue

            # 移动到 daily/archived/
            archive_dir = os.path.join(DAILY_DIR, "archived")
            os.makedirs(archive_dir, exist_ok=True)
            dest = os.path.join(archive_dir, fname)
            os.rename(fpath, dest)

            # 清理 state
            if rel_path in state.get("processed", {}):
                del state["processed"][rel_path]

            cleaned_count += 1

        if cleaned_count > 0:
            save_state(state)
            print(f"  [cleanup] Archived {cleaned_count} file(s) → daily/archived/")

    # ── 清理过期的 archived/ 文件（超过 30 天直接删）─
    expired_archived = 0
    if not args.dry_run:
        archive_cutoff = time.time() - 30 * 86400
        for root, _dirs, files in os.walk(MEMORY_DIR):
            if not root.endswith("/archived") and "/archived/" not in root:
                continue
            for fname in files:
                fpath = os.path.join(root, fname)
                try:
                    mtime = os.path.getmtime(fpath)
                    if mtime < archive_cutoff:
                        os.remove(fpath)
                        expired_archived += 1
                except Exception:
                    continue
        if expired_archived:
            print(f"  [cleanup] Deleted {expired_archived} expired archived file(s) (>30d old)")

    # ── 从 daily 文件中清除已处理的噪音条目 ──
    if not args.dry_run:
        for fname in daily_files:
            fpath = os.path.join(DAILY_DIR, fname)
            rel_path = os.path.relpath(fpath, MEMORY_DIR)
            purged = _purge_noise_entries(fpath, state, rel_path)
            if purged > 0:
                purged_count += purged
        if purged_count > 0:
            save_state(state)
            print(f"  [purge] Removed {purged_count} noise entr(y/ies) from daily/")

    # ── 状态文件清理（删除已不存在的文件引用）─
    stale_state_count = 0
    if not args.dry_run:
        for rel_path in list(state.get("processed", {})):
            fpath = os.path.join(MEMORY_DIR, rel_path)
            if not os.path.exists(fpath):
                del state["processed"][rel_path]
                stale_state_count += 1
        if stale_state_count > 0:
            print(f"  [state] Cleaned {stale_state_count} stale state entr(y/ies)")

    # ── 记忆压缩（每 7 天最多一次）─
    compact_count = 0
    last_compact = state.get("last_compaction", 0)
    should_compact = (args.all or time.time() - last_compact > 7 * 86400)
    if should_compact:
        print(f"\n  ├─ Compaction ───────────────────────────")
        for cat in ["user", "feedback", "project", "reference"]:
            ops = _compact_category(cat, state, dry_run=args.dry_run)
            compact_count += ops
        # Compact project memories too (C10)
        for proj in projects:
            proj_mem_dir = os.path.join(proj["project_root"], ".claude", "memory")
            if os.path.isdir(proj_mem_dir):
                for cat in ["user", "feedback", "project", "reference"]:
                    ops = _compact_category(cat, state, dry_run=args.dry_run, base_dir=proj_mem_dir)
                    compact_count += ops
        if compact_count > 0:
            print(f"  [compact] {compact_count} merge(s) done")
        else:
            print(f"  [compact] Nothing to compact")
        if not args.dry_run:
            state["last_compaction"] = time.time()
            save_state(state)
    else:
        next_compact = 7 * 86400 - (time.time() - last_compact)
        print(f"  [compact] Next in ~{int(next_compact / 86400)}d {int((next_compact % 86400) / 3600)}h")

    print(f"\n{'='*50}")
    print(f"Scanned: {len(daily_files)} files, {total_entries} new entries")
    print(f"Extracted: {total_memories} memories")
    if cleaned_count:
        print(f"Archived: {cleaned_count} old daily file(s)")
    if purged_count:
        print(f"Purged: {purged_count} noise entries (from already-processed files)")
    if stale_state_count:
        print(f"State cleaned: {stale_state_count} stale entries")
    if compact_count:
        print(f"Compacted: {compact_count} merge(s)")

    # ── 错误追踪 ──
    if not args.dry_run:
        had_failures = total_entries > 0 and total_memories == 0 and actual_api_errors > 0
        state.setdefault("failures", {"consecutive": 0, "total": 0, "last_error": None})

        if had_failures and total_entries > 3:
            state["failures"]["consecutive"] += 1
            state["failures"]["total"] += 1
            state["failures"]["last_error"] = "LLM returned no results for all entries"
            state["failures"]["last_fail_time"] = time.time()
            cf = state["failures"]["consecutive"]
            if cf >= 3:
                print(f"  ⚠️   WARNING: {cf} consecutive runs with no extraction — check API")
        else:
            state["failures"]["consecutive"] = 0

        # ── 健康标记 ──
        health_file = os.path.join(MEMORY_DIR, ".health")
        try:
            with open(health_file, "w") as f:
                json.dump({
                    "last_success": time.time(),
                    "entries_processed": total_entries,
                    "memories_extracted": total_memories,
                    "errors": state.get("failures", {}).get("total", 0),
                }, f)
        except Exception:
            pass

        save_state(state)

    if args.dry_run:
        print("(DRY RUN — no changes made)")
    print()


if __name__ == "__main__":
    main()
