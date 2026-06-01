#!/usr/bin/env python3
"""
msearch — 记忆检索 CLI

增强版检索管线: BM25 + 查询扩展 + 降噪 + 新鲜度 + 时间衰减 + 层级管理 + MMR 多样性 + 访问追踪

Usage:
  msearch "query text"
  msearch "query text" --limit 10 --importance 3 --scope user
  msearch "query text" --raw           # JSON output
  msearch "query text" --debug         # 详细检索诊断
  msearch --update                      # Rebuild embedding cache
  msearch --stats                       # Memory statistics
  msearch --capture "summary text"      # Auto-capture entry
"""

import argparse, json, math, os, re, sys, time, warnings
warnings.filterwarnings("ignore")
from datetime import datetime, timezone
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "."))
from lib import atomic_write_json

MEMORY_DIR = os.path.expanduser("~/.claude/global-memory/memory")
CACHE_FILE = os.path.expanduser("~/.claude/global-memory/memories.json")
ACCESS_STATS_FILE = os.path.expanduser("~/.claude/global-memory/access_stats.json")
MODEL_NAME = "all-MiniLM-L6-v2"

# ═══════════════════════════════════════════════════════════════
# 1. 噪声过滤 — 检索结果降噪
# ═══════════════════════════════════════════════════════════════

# Agent 否认/无记忆回应
DENIAL_PATTERNS = [
    r"i(?:'?m| am) not sure about",
    r"i don'?t (?:have|recall|remember|know)",
    r"it looks like i don'?t",
    r"i wasn'?t able to find",
    r"no (?:relevant )?memories found",
    r"i don'?t have access to",
]

# 用户关于记忆本身的元问题（不是真正的记忆内容）
META_QUESTION_PATTERNS = [
    r"\bdo you (remember|recall|know about)\b",
    r"\bcan you (remember|recall)\b",
    r"\bdid i (tell|mention|say|share)\b",
    r"\bhave i (told|mentioned|said)\b",
    r"\bwhat did i (tell|say|mention)\b",
    r"你还?记得",
    r"记不记得",
    r"还记得.*吗",
    r"你[知晓]道.+吗",
    r"我(?:之前|上次|以前)(?:说|提|讲).*(?:吗|呢|？|\?)",
]

# Session 模板文本
BOILERPLATE_PATTERNS = [
    r"^(hi|hello|hey|good morning|good evening|greetings)",
    r"^fresh session",
    r"^new session",
    r"^HEARTBEAT",
    r"^## Session Capture",
    r"^## Session$",
]

# 低信息量对话记录
LOW_VALUE_PATTERNS = [
    r"^\[QQ自动回复\]",
    r"^(用户|系统)说「.*」",
    r"对话: 测试",
]

def is_noise(text):
    """检测文本是否为噪声（无记忆价值的内容）。"""
    t = text.strip()
    if not t or len(t) < 10:
        return True
    for p in DENIAL_PATTERNS + META_QUESTION_PATTERNS + BOILERPLATE_PATTERNS + LOW_VALUE_PATTERNS:
        if re.search(p, t, re.IGNORECASE):
            return True
    return False

def filter_noise_from_results(results, key_fn=None):
    """从检索结果中过滤噪声。"""
    if key_fn is None:
        key_fn = lambda x: x[1]["body"] if isinstance(x, tuple) else x["entry"]["text"]
    return [r for r in results if not is_noise(key_fn(r))]

# ═══════════════════════════════════════════════════════════════
# 2. 查询扩展 — 中文同义/简写扩展
# ═══════════════════════════════════════════════════════════════

SYNONYM_MAP = {
    # 技术故障
    "挂了": ["crash", "崩溃", "报错", "宕机", "失败", "error"],
    "挂掉": ["crash", "崩溃", "宕机"],
    "宕机": ["crash", "挂掉", "down"],
    "卡住": ["hang", "timeout", "超时", "无响应", "stuck"],
    "卡死": ["hang", "timeout", "超时", "无响应", "stuck"],
    # 日志与输出
    "日志": ["log", "logging", "输出"],
    # 配置
    "配置": ["config", "configuration", "设置", "settings"],
    "设置": ["config", "configuration", "配置", "settings"],
    # DevOps
    "部署": ["deploy", "上线", "发布", "release"],
    "上线": ["deploy", "部署", "发布", "release"],
    # 错误
    "报错": ["error", "exception", "bug", "错误"],
    "出错": ["error", "bug", "问题"],
    "错误": ["error", "exception", "bug"],
    # 修复
    "修复": ["fix", "patch", "解决", "修好"],
    "修好": ["fix", "patch", "修复"],
    # 记忆系统
    "记忆": ["memory", "记忆系统"],
    # 搜索
    "搜索": ["search", "检索", "查找"],
    "查找": ["search", "检索", "搜索"],
}

def expand_query(query):
    """扩展中文查询同义词，提升 BM25 召回率。"""
    tokens = re.findall(r"[a-z0-9一-鿿]+", query.lower())
    expansions = []
    for t in tokens:
        if t in SYNONYM_MAP:
            expansions.extend(SYNONYM_MAP[t])
    if expansions:
        # 去重并限制扩展词数量
        seen = set()
        unique_extras = []
        for e in expansions:
            if e not in seen and e not in tokens:
                seen.add(e)
                unique_extras.append(e)
                if len(unique_extras) >= 5:
                    break
        if unique_extras:
            return query + " " + " ".join(unique_extras)
    return query

# ═══════════════════════════════════════════════════════════════
# 3. 访问追踪 — 记录检索频率
# ═══════════════════════════════════════════════════════════════

def load_access_stats():
    """加载访问统计。"""
    if os.path.exists(ACCESS_STATS_FILE):
        try:
            with open(ACCESS_STATS_FILE, "r") as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError):
            pass
    return {}

def save_access_stats(stats):
    """保存访问统计。"""
    os.makedirs(os.path.dirname(ACCESS_STATS_FILE), exist_ok=True)
    with open(ACCESS_STATS_FILE, "w") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

def record_access_searches(results):
    """记录被检索命中的记忆。每条 +1 访问计数。"""
    stats = load_access_stats()
    now = int(time.time())
    changed = False
    for score, doc in results:
        path = doc["path"]
        if path not in stats:
            stats[path] = {"access_count": 0, "first_accessed_at": now}
        stats[path]["access_count"] += 1
        stats[path]["last_accessed_at"] = now
        changed = True
    if changed:
        save_access_stats(stats)

# ═══════════════════════════════════════════════════════════════
# 4. 层级管理 — 自动划分记忆层级
# ═══════════════════════════════════════════════════════════════

def compute_tier(importance, access_count=0):
    """根据重要性和访问频率计算记忆层级。"""
    if importance >= 4 or access_count >= 10:
        return "core"
    elif importance >= 2 or access_count >= 3:
        return "working"
    return "peripheral"

TIER_FLOORS = {
    "core": 0.35,       # 核心记忆保底
    "working": 0.20,    # 工作记忆保底
    "peripheral": 0.05, # 边缘记忆不保底
}

TIER_DECAY_FLOORS = {
    "core": 0.9,        # 核心衰减到 0.9 就停
    "working": 0.7,     # 工作衰减到 0.7 就停
    "peripheral": 0.5,  # 边缘衰减到 0.5 就停
}

# ═══════════════════════════════════════════════════════════════
# 5. YAML frontmatter 解析
# ═══════════════════════════════════════════════════════════════

def parse_memory_file(filepath):
    """Parse a markdown file with YAML frontmatter."""
    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        content = f.read()

    meta = {}
    body = content

    if content.startswith("---"):
        parts = content.split("---", 2)
        if len(parts) >= 3:
            yaml_block = parts[1]
            body = parts[2].strip()
            for line in yaml_block.strip().split("\n"):
                m = re.match(r"^(\w+):\s*(.*)", line)
                if m:
                    key, val = m.group(1), m.group(2).strip()
                    if val.startswith("[") and val.endswith("]"):
                        val = [v.strip().strip('"').strip("'") for v in val[1:-1].split(",")]
                    meta[key] = val

    relpath = os.path.relpath(filepath, MEMORY_DIR)
    return {
        "path": relpath,
        "filepath": filepath,
        "meta": meta,
        "body": body,
        "content": content,
    }

def walk_memory_files():
    """Walk all .md files in the memory directory (skipping archived/)."""
    for root, dirs, files in os.walk(MEMORY_DIR):
        # Skip archived/ directories
        dirs[:] = [d for d in dirs if d != "archived"]
        for fname in files:
            if fname.endswith(".md"):
                yield parse_memory_file(os.path.join(root, fname))

# ═══════════════════════════════════════════════════════════════
# 6. Embedding (非 fast 模式使用)
# ═══════════════════════════════════════════════════════════════

def get_embedder():
    """Lazy-load the sentence transformer model."""
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(MODEL_NAME)

def embed_texts(texts, model):
    return model.encode(texts, show_progress_bar=False, normalize_embeddings=True)

# ═══════════════════════════════════════════════════════════════
# 7. BM25 关键词打分
# ═══════════════════════════════════════════════════════════════

def tokenize(text):
    """Tokenize for Chinese + English mixed text.
    - English: lowercased word tokens
    - Chinese: individual CJK characters (bigram-level matching through co-occurrence)
    """
    t = text.lower()
    tokens = []
    # English words + numbers
    tokens.extend(re.findall(r"[a-z0-9]+", t))
    # CJK: individual characters for better matching
    # (BM25 IDF naturally handles character-level for CJK)
    tokens.extend(re.findall(r"[一-鿿]", t))
    return tokens

def bm25_score(query_tokens, doc_tokens, avg_dl, dl, N, df, k1=1.5, b=0.75):
    """Compute BM25 score for a single document."""
    score = 0.0
    for qt in set(query_tokens):
        if qt not in df:
            continue
        tf = doc_tokens.count(qt)
        if tf == 0:
            continue
        idf = math.log((N - df[qt] + 0.5) / (df[qt] + 0.5) + 1.0)
        tf_norm = (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * dl / avg_dl))
        score += idf * tf_norm
    return score

def compute_bm25_params(docs):
    """Pre-compute BM25 corpus statistics."""
    N = len(docs)
    tokenized = []
    dl_list = []
    df = defaultdict(int)

    for doc in docs:
        tokens = tokenize(doc["body"])
        tokenized.append(tokens)
        dl_list.append(len(tokens))
        for t in set(tokens):
            df[t] += 1

    avg_dl = sum(dl_list) / max(N, 1)
    return tokenized, avg_dl, N, df, dl_list

# ═══════════════════════════════════════════════════════════════
# 8. 时间相关评分
# ═══════════════════════════════════════════════════════════════

DECAY_MAP = {"fast": 30, "normal": 90, "slow": 365}

def _parse_date(ts_str):
    """解析 YYYY-MM-DD 或 ISO 格式日期，返回 timestamp (s) 或 None。"""
    try:
        dt = datetime.fromisoformat(ts_str)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except (ValueError, TypeError):
        return None

def _days_between(ts):
    """计算距离今天的天数。ts: Unix timestamp in seconds。"""
    if ts is None:
        return None
    return max(0, (datetime.now(timezone.utc).timestamp() - ts) / 86400)

def compute_recency_boost(created_str, half_life_days=90):
    """新鲜度加成: 越新分越高。
     Formula: boost = exp(-ageDays / halfLife)
     新记忆接近 1.0，旧记忆接近 0.0 但不会归零。
    """
    created_ts = _parse_date(created_str)
    if created_ts is None:
        return 0.0
    age_days = _days_between(created_ts)
    return math.exp(-age_days / half_life_days)

def compute_time_decay(created_str, half_life_days=90, decay_floor=0.5):
    """时间衰减乘数: 旧记忆被惩罚。
     Formula: score *= decay_floor + (1 - decay_floor) * exp(-ageDays / halfLife)
     新记忆 = 1.0，半衰期时 ≈ 0.75（floor=0.5），长期收敛到 floor。
    """
    created_ts = _parse_date(created_str)
    if created_ts is None:
        return 1.0
    age_days = _days_between(created_ts)
    factor = decay_floor + (1.0 - decay_floor) * math.exp(-age_days / half_life_days)
    return max(decay_floor, factor)

def compute_frequency_boost(access_count):
    """访问频率加成: 常被检索的记忆有额外加分。
     Formula: boost = min(access_count / 20, 0.15)
     20次检索封顶，最高 +0.15。
    """
    return min(access_count / 20.0, 0.15)

def get_decay_days(meta):
    """从 meta 中获取 decay 对应的天数。"""
    decay_label = str(meta.get("decay", "normal")).lower().strip('"').strip("'")
    return DECAY_MAP.get(decay_label, 90)

# ═══════════════════════════════════════════════════════════════
# 9. MMR 多样性去重 (基于 Token 的余弦相似度)
# ═══════════════════════════════════════════════════════════════

def _tf_vector(tokens, vocab):
    """构建 TF 向量。"""
    vec = [0.0] * len(vocab)
    for t in tokens:
        if t in vocab:
            vec[vocab[t]] += 1.0
    return vec

def _cosine_sim(a, b):
    """余弦相似度。"""
    dot = sum(ai * bi for ai, bi in zip(a, b))
    na = math.sqrt(sum(ai * ai for ai in a))
    nb = math.sqrt(sum(bi * bi for bi in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)

def apply_mmr_diversity(results, docs_tokenized, threshold=0.85):
    """MMR 多样性: 对高相似度结果去重。
    保留最高分，把相似度超阈值的放到后面。
    """
    if len(results) <= 1:
        return results

    # 构建词汇表
    all_tokens = set()
    for tokens in docs_tokenized:
        all_tokens.update(tokens)
    vocab = {t: i for i, t in enumerate(all_tokens)}

    # 预计算 TF 向量
    tf_vectors = [_tf_vector(tokens, vocab) for tokens in docs_tokenized]

    selected = []
    deferred = []

    for idx, (score, doc) in enumerate(results):
        if idx >= len(tf_vectors):
            selected.append((score, doc))
            continue
        c_vec = tf_vectors[idx]

        too_similar = False
        for s_idx, _ in selected:
            if s_idx < len(tf_vectors):
                sim = _cosine_sim(c_vec, tf_vectors[s_idx])
                if sim > threshold:
                    too_similar = True
                    break

        if too_similar:
            deferred.append((score, doc))
        else:
            selected.append((score, doc))

    return selected + deferred

# ═══════════════════════════════════════════════════════════════
# 10. 增强版 fast_search — 完整打分管线
# ═══════════════════════════════════════════════════════════════

def fast_search(query, docs, top_k=10, min_importance=1, debug=False, enable_noise_filter=True):
    """增强版快速搜索: BM25 + 查询扩展 + 降噪 + 新鲜度 + 衰减 + 层级 + MMR 多样性。

    返回: (results, diagnostics)
      - results: [(score, doc), ...]
      - diagnostics: dict (debug 信息)
    """
    diag = {"stages": {}, "query_original": query}

    # ── 查询扩展 ──
    expanded_query = expand_query(query)
    diag["query_expanded"] = expanded_query if expanded_query != query else None

    # ── BM25 参数 ──
    tokenized, avg_dl, N, df, dl_list = compute_bm25_params(docs)
    query_tokens = tokenize(expanded_query)
    diag["stages"]["bm25_params"] = {"docs": len(docs), "query_tokens": len(query_tokens)}

    # ── 访问统计 ──
    access_stats = load_access_stats()

    # ── 逐文档打分 ──
    scored = []
    for i, doc in enumerate(docs):
        imp = int(doc["meta"].get("importance", 3))
        if imp < min_importance:
            continue

        # 1. BM25 关键词分
        kw_score = bm25_score(query_tokens, tokenized[i], avg_dl, dl_list[i], N, df)
        bm25_norm = min(kw_score / 5.0, 1.0)

        # 2. 重要性（归一化 0.0-1.0）
        imp_norm = (imp - 1) / 4.0

        # 如果 BM25 为 0 且重要性也低，才跳过（高重要性文档靠 tier_floor 保底）
        if bm25_norm <= 0.001 and len(query_tokens) > 1 and imp_norm < 0.3:
            continue

        # 4. 访问频率加成（提前获取，用于下方的 compute_tier）
        access_info = access_stats.get(doc["path"], {})
        access_count = access_info.get("access_count", 0)

        # 3. 新鲜度/时间衰减
        decay_days = get_decay_days(doc["meta"])
        recency = compute_recency_boost(doc["meta"].get("created", ""), decay_days)
        time_decay = compute_time_decay(
            doc["meta"].get("created", ""), decay_days,
            TIER_DECAY_FLOORS.get(compute_tier(imp, access_count), 0.5)
        )

        # 5. 层级保底
        tier = compute_tier(imp, access_count)
        tier_floor = TIER_FLOORS.get(tier, 0.05)
        freq_boost = compute_frequency_boost(access_count)

        # ── 综合评分 ──
        # 基础: BM25 相关性 + 重要性
        base = 0.55 * bm25_norm + 0.25 * imp_norm
        # 加成: 新鲜度 + 访问频率
        bonus = 0.12 * recency + 0.08 * freq_boost
        # 时间衰减（乘数）
        decay_mult = time_decay
        # 综合
        score = (base + bonus) * decay_mult
        # 层级保底（确保重要记忆不沉底）
        score = max(score, tier_floor)

        # 长度归一化惩罚（过长的记忆会稀释关键词密度）
        char_len = len(doc["body"])
        if char_len > 1000:
            length_penalty = 1.0 / (1.0 + 0.3 * math.log2(char_len / 1000))
            score *= length_penalty

        scored.append({
            "score": score,
            "doc": doc,
            "bm25": bm25_norm,
            "importance": imp_norm,
            "recency": recency,
            "time_decay": decay_mult,
            "frequency": freq_boost,
            "tier": tier,
        })

    # 按分数排序
    scored.sort(key=lambda x: -x["score"])

    # ── 降噪过滤 ──
    if enable_noise_filter and scored:
        before = len(scored)
        scored = [s for s in scored if not is_noise(s["doc"]["body"])]
        diag["stages"]["noise_filter"] = {"before": before, "after": len(scored), "removed": before - len(scored)}

    # ── MMR 多样性去重 ──
    mmr_input = [(s["score"], s["doc"]) for s in scored[:max(50, top_k * 3)]]
    # 构建 doc → BM25 索引的映射（mmr_input 中的 doc 来自 docs，应总能找到）
    doc_id_to_tok_idx = {id(doc): i for i, doc in enumerate(docs)}
    mmr_doc_indices = []
    for _, doc in mmr_input:
        idx = doc_id_to_tok_idx.get(id(doc))
        if idx is None:
            # Fallback: 通过路径查找（防御性，理论上不会触发）
            idx = next((i for i, d in enumerate(docs) if d["path"] == doc["path"]), 0)
        mmr_doc_indices.append(idx)

    if len(mmr_input) > 1:
        before_mmr = len(mmr_input)
        deduped = _apply_mmr(mmr_input, docs_tokenized=tokenized, doc_indices=mmr_doc_indices)
        diag["stages"]["mmr_diversity"] = {"before": before_mmr, "after": len(deduped), "removed": before_mmr - len(deduped)}
    else:
        deduped = mmr_input

    # ── 最终结果 ──
    results = deduped[:top_k]
    diag["total_candidates_before_scoring"] = len(docs)
    diag["total_after_scoring"] = len(scored)
    diag["final_count"] = len(results)

    return results, diag


def _apply_mmr(results, docs_tokenized, doc_indices, threshold=0.85):
    """MMR 多样性: 对高相似度结果去重。保留最高分，相似度超阈值排到后面。

    results: [(score, doc), ...]
    doc_indices: 每个 result 对应 docs_tokenized 中的索引
    """
    if len(results) <= 1:
        return results

    # 构建词汇表
    all_tokens = set()
    for tokens in docs_tokenized:
        all_tokens.update(tokens)
    vocab = {t: i for i, t in enumerate(sorted(all_tokens))}

    # 预计算所有 doc 的 TF 向量（按 docs_tokenized 索引缓存）
    doc_vec_cache = []
    for tokens in docs_tokenized:
        if tokens:
            doc_vec_cache.append(_tf_vector(tokens, vocab))
        else:
            doc_vec_cache.append(None)

    selected = []  # [(score, doc)]
    deferred = []  # [(score, doc)]

    for i, (score, doc) in enumerate(results):
        doc_idx = doc_indices[i] if i < len(doc_indices) else -1
        c_vec = doc_vec_cache[doc_idx] if 0 <= doc_idx < len(doc_vec_cache) else None

        if c_vec is None:
            selected.append((score, doc))
            continue

        # 检查是否与已选结果过于相似
        too_similar = False
        for s_score, s_doc in selected:
            # 找到 s_doc 在 results 中的位置 -> doc_indices
            try:
                s_i = next(j for j, (_, d) in enumerate(results) if d is s_doc)
                s_idx = doc_indices[s_i] if s_i < len(doc_indices) else -1
                s_vec = doc_vec_cache[s_idx] if 0 <= s_idx < len(doc_vec_cache) else None
                if s_vec is not None and _cosine_sim(c_vec, s_vec) > threshold:
                    too_similar = True
                    break
            except StopIteration:
                continue

        if too_similar:
            deferred.append((score, doc))
        else:
            selected.append((score, doc))

    return selected + deferred


# ═══════════════════════════════════════════════════════════════
# 11. 混合搜索 (非 fast 模式)
# ═══════════════════════════════════════════════════════════════

def hybrid_search(query, docs, model, embeddings, top_k=10, min_importance=1):
    """Hybrid search: vector + keyword + tiering."""
    query_vec = embed_texts([query], model)[0]

    tokenized, avg_dl, N, df, dl_list = compute_bm25_params(docs)
    query_tokens = tokenize(query)

    results = []
    for i, doc in enumerate(docs):
        vec_sim = float(query_vec @ embeddings[i])
        kw_score = bm25_score(query_tokens, tokenized[i], avg_dl, dl_list[i], N, df)
        tier = compute_tier_score_legacy(doc["meta"])
        imp = int(doc["meta"].get("importance", 3))
        if imp < min_importance:
            continue
        score = 0.4 * vec_sim + 0.3 * min(kw_score / 5.0, 1.0) + 0.3 * tier
        results.append((score, doc))

    results.sort(key=lambda x: -x[0])
    return results[:top_k]

def compute_tier_score_legacy(meta, decay_half_life_days=90):
    """Legacy tier score (for hybrid search backward compat)."""
    importance = int(meta.get("importance", 3))
    decay_map = {"fast": 30, "normal": 90, "slow": 365}
    decay_days = decay_map.get(str(meta.get("decay", "normal")).lower(), 90)
    now = datetime.now(timezone.utc).timestamp()
    created_str = meta.get("created", "")
    accessed_str = meta.get("accessed", "")

    def days_since(ts_str):
        try:
            dt = datetime.fromisoformat(ts_str)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return max(0, (now - dt.timestamp()) / 86400)
        except (ValueError, TypeError):
            return decay_days / 2

    created_age = days_since(created_str)
    accessed_age = days_since(accessed_str)
    freshness = max(0.1, 1.0 - accessed_age / decay_days)
    importance_norm = (importance - 1) / 4.0
    return 0.5 * importance_norm + 0.5 * freshness

# ═══════════════════════════════════════════════════════════════
# 12. 缓存管理
# ═══════════════════════════════════════════════════════════════

def load_cache():
    """Load embedding cache from disk."""
    if os.path.exists(CACHE_FILE):
        try:
            with open(CACHE_FILE, "r") as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError):
            pass
    return {"version": 2, "files": {}, "updated": None}

def save_cache(cache):
    """Save embedding cache to disk (atomic write)."""
    os.makedirs(os.path.dirname(CACHE_FILE), exist_ok=True)
    atomic_write_json(CACHE_FILE, cache)

def needs_update(cache):
    """Check if any memory files have changed since last cache."""
    for root, _dirs, files in os.walk(MEMORY_DIR):
        for fname in files:
            if not fname.endswith(".md"):
                continue
            fpath = os.path.join(root, fname)
            mtime = os.path.getmtime(fpath)
            cached = cache["files"].get(fpath)
            if cached is None or cached != mtime:
                return True
    return False

# ═══════════════════════════════════════════════════════════════
# 13. 统计
# ═══════════════════════════════════════════════════════════════

def print_stats():
    """Print memory system statistics."""
    docs = list(walk_memory_files())
    if not docs:
        print("📭 No memories found.")
        return

    by_type = defaultdict(int)
    by_importance = defaultdict(int)
    by_tier = defaultdict(int)
    total_words = 0
    access_stats = load_access_stats()
    total_accesses = 0

    for doc in docs:
        t = doc["meta"].get("type", "unknown")
        by_type[t] += 1
        imp = int(doc["meta"].get("importance", 3))
        by_importance[imp] += 1
        total_words += len(doc["body"].split())
        # Tier 统计
        access_info = access_stats.get(doc["path"], {})
        ac = access_info.get("access_count", 0)
        tier = compute_tier(imp, ac)
        by_tier[tier] += 1
        total_accesses += ac

    print(f"\n🧠 Memory Stats")
    print(f"{'='*40}")
    print(f"Total files:    {len(docs)}")
    print(f"Total words:    {total_words}")
    print(f"Total accesses: {total_accesses}")
    print(f"\nBy tier:")
    for t in ["core", "working", "peripheral"]:
        print(f"  {t}: {by_tier.get(t, 0)}")
    print(f"\nBy type:")
    for t, c in sorted(by_type.items()):
        print(f"  {t}: {c}")
    print(f"\nBy importance (1-5):")
    for i in range(1, 6):
        if i in by_importance:
            print(f"  {i}: {'⭐' * i} ({by_importance[i]})")

# ═══════════════════════════════════════════════════════════════
# 14. 摘要压缩
# ═══════════════════════════════════════════════════════════════

def condense_summary(text, max_chars=80):
    """Condense a session summary into a short one-liner."""
    text = text.strip()
    if len(text) <= max_chars:
        return text
    for delim in ("。", ". ", "!", "？", "！"):
        idx = text.find(delim)
        if idx != -1 and idx + 1 <= max_chars:
            return text[: idx + 1]
    trimmed = text[:max_chars]
    last_space = trimmed.rfind(" ")
    if last_space > max_chars * 0.6:
        trimmed = trimmed[:last_space]
    return trimmed.rstrip("，,;； ") + "…"

# ═══════════════════════════════════════════════════════════════
# 15. 自动捕获
# ═══════════════════════════════════════════════════════════════

def auto_capture(summary_text, source="auto", project_path=None):
    """Auto-capture a memory entry with noise guard."""
    # 噪声检查 (仅警告，不阻止)
    if is_noise(summary_text):
        print("⚠️  Warning: captured text looks like noise (low informational value)")

    now = datetime.now(timezone.utc)
    fname = f"{now.strftime('%Y-%m-%d')}.md"

    if project_path:
        project_root = os.path.abspath(project_path)
        project_memory_dir = os.path.join(project_root, ".claude", "memory")

        os.makedirs(os.path.join(project_memory_dir, "daily"), exist_ok=True)
        local_path = os.path.join(project_memory_dir, "daily", fname)

        entry = f"""---
created: {now.strftime('%Y-%m-%d')}
importance: 2
decay: fast
tier: peripheral
source: {source}
---

## Session

{summary_text}
"""
        mode = "a" if os.path.exists(local_path) else "w"
        with open(local_path, mode, encoding="utf-8") as f:
            if mode == "a":
                f.write(f"\n\n----\n\n{entry}")
            else:
                f.write(entry)

        project_name = os.path.basename(project_root)
        summary_line = condense_summary(summary_text.strip())

        os.makedirs(os.path.join(MEMORY_DIR, "daily"), exist_ok=True)
        global_path = os.path.join(MEMORY_DIR, "daily", fname)

        global_entry = f"""---
created: {now.strftime('%Y-%m-%d')}
importance: 2
decay: fast
tier: peripheral
source: {source}
project: {project_root}
project_name: {project_name}
---

## {project_name}

{summary_line}
"""
        mode = "a" if os.path.exists(global_path) else "w"
        with open(global_path, mode, encoding="utf-8") as f:
            if mode == "a":
                f.write(f"\n\n----\n\n{global_entry}")
            else:
                f.write(global_entry)

        print(f"📝 Record → {local_path}")
        print(f"📝 Index  → {global_path}")
    else:
        daily_dir = os.path.join(MEMORY_DIR, "daily")
        os.makedirs(daily_dir, exist_ok=True)
        fpath = os.path.join(daily_dir, fname)

        entry = f"""---
created: {now.strftime('%Y-%m-%d')}
importance: 2
decay: fast
tier: peripheral
source: {source}
---

## Session Capture

{summary_text}
"""
        mode = "a" if os.path.exists(fpath) else "w"
        with open(fpath, mode, encoding="utf-8") as f:
            if mode == "a":
                f.write(f"\n\n----\n\n{entry}")
            else:
                f.write(entry)
        print(f"📝 Captured → {fpath}")

# ═══════════════════════════════════════════════════════════════
# 16. CLI
# ═══════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="msearch — Semantic Memory Search")
    parser.add_argument("query", nargs="?", default=None, help="Search query")
    parser.add_argument("--limit", type=int, default=10, help="Max results")
    parser.add_argument("--importance", type=int, default=1, help="Min importance (1-5)")
    parser.add_argument("--scope", default=None, help="Filter by type (user/feedback/project/reference)")
    parser.add_argument("--raw", action="store_true", help="JSON output")
    parser.add_argument("--debug", action="store_true", help="详细诊断输出")
    parser.add_argument("--no-noise-filter", action="store_true", help="禁用降噪过滤")
    parser.add_argument("--update", action="store_true", help="Rebuild embedding cache")
    parser.add_argument("--stats", action="store_true", help="Show memory statistics")
    parser.add_argument("--capture", default=None, help="Auto-capture summary text")
    parser.add_argument("--source", default="auto", help="Capture source label")
    parser.add_argument("--fast", action="store_true", help="Fast mode: BM25+tiering only, no ML model")
    parser.add_argument("--project", default=None, help="Project path for scoped search/capture")

    args = parser.parse_args()

    if args.capture:
        auto_capture(args.capture, source=args.source, project_path=args.project)
        return

    global MEMORY_DIR, CACHE_FILE
    if args.project:
        proj = os.path.abspath(args.project)
        proj_mem = os.path.join(proj, ".claude", "memory")
        if not os.path.isdir(proj_mem):
            print(f"⚠️  No .claude/memory/ found in {proj}.")
            sys.exit(1)
        MEMORY_DIR = proj_mem
        CACHE_FILE = os.path.join(proj_mem, "memories.json")

    if args.stats:
        print_stats()
        return

    if not args.query:
        parser.print_help()
        sys.exit(1)

    docs = list(walk_memory_files())
    if not docs:
        print("📭 No memories found. Start by writing some!")
        return

    if args.scope:
        docs = [d for d in docs if d["meta"].get("type") == args.scope]
    if not docs:
        print(f"📭 No memories in scope '{args.scope}'.")
        return

    # ── Fast mode (BM25 + 增强管线) ──
    if args.fast:
        results, diag = fast_search(
            args.query, docs, args.limit, args.importance,
            debug=args.debug, enable_noise_filter=not args.no_noise_filter,
        )

        # 记录访问
        if results:
            record_access_searches(results)

        if args.raw:
            output = []
            for r_idx, (score, doc) in enumerate(results):
                output.append({
                    "score": round(score, 4),
                    "path": doc["path"],
                    "type": doc["meta"].get("type", "unknown"),
                    "importance": int(doc["meta"].get("importance", 3)),
                    "snippet": doc["body"][:200],
                })
            print(json.dumps(output, indent=2, ensure_ascii=False))
            return

        if not results:
            print("🔍 No relevant memories found.")
            return

        for i, (score, doc) in enumerate(results, 1):
            imp = int(doc["meta"].get("importance", 3))
            decay = doc["meta"].get("decay", "normal")
            # 非 debug 模式也显示 tier，但只加载一次 access stats
            acc_stats_cache = load_access_stats()
            line = f"\n  {i}. [{doc['path']}]"
            if args.debug:
                ac = acc_stats_cache.get(doc["path"], {}).get("access_count", 0)
                tier = compute_tier(imp, ac)
                line += f"\n     Score: {score:.4f} | Tier: {tier} | Imp: {imp} | Hits: {ac} | Decay: {decay}"
            else:
                ac = acc_stats_cache.get(doc["path"], {}).get("access_count", 0)
                tier = compute_tier(imp, ac)
                line += f"\n     Score: {score:.4f} | Tier: {tier} | Imp: {'⭐'*imp} ({imp}) | Decay: {decay}"
            print(line)
            print(f"     {doc['body'][:120].replace(chr(10), ' ')}...")

        if args.debug:
            print(f"\n--- Diagnostics ---")
            print(f"Query: {diag['query_original']}")
            if diag['query_expanded']:
                print(f"Expanded: {diag['query_expanded']}")
            for stage, info in diag.get("stages", {}).items():
                if isinstance(info, dict):
                    print(f"  {stage}: {info}")
                else:
                    print(f"  {stage}: {info}")
            print(f"Total: {diag['total_candidates_before_scoring']} docs → {diag['total_after_scoring']} scored → {diag['final_count']} final")
        return

    # ── Non-fast mode (vector search) ──
    cache = load_cache()
    model = None  # 默认：lazy load；如果有更新或 ImportError 则保持已加载的引用
    if args.update or needs_update(cache):
        model = get_embedder()
        texts = [d["body"] for d in docs]
        embeddings = embed_texts(texts, model)
        for d, emb in zip(docs, embeddings):
            fpath = d["filepath"]
            cache["files"][fpath] = os.path.getmtime(fpath)
        cache["updated"] = datetime.now(timezone.utc).isoformat()
        cache["embeddings"] = [emb.tolist() for emb in embeddings]
        cache["paths"] = [d["filepath"] for d in docs]
        save_cache(cache)
    else:
        embeddings = cache.get("embeddings", [])
        cached_paths = cache.get("paths", [])
        if embeddings:
            doc_map = {d["filepath"]: d for d in docs}
            docs = [doc_map[p] for p in cached_paths if p in doc_map]
        try:
            import numpy as np
            embeddings = [np.array(e) for e in embeddings] if embeddings else []
        except ImportError:
            print("⚠️  numpy not installed — rebuild cache with --update or use --fast mode", file=sys.stderr)
            model = get_embedder()
            texts = [d["body"] for d in docs]
            embeddings = embed_texts(texts, model)
        # model stays as loaded (ImportError) or None (cache hit + numpy) — never freed

    if isinstance(embeddings, list) and len(embeddings) == 0:
        model = get_embedder()
        texts = [d["body"] for d in docs]
        embeddings = embed_texts(texts, model)

    results = hybrid_search(args.query, docs, model or get_embedder(), embeddings, args.limit, args.importance)

    # 记录访问统计
    if results:
        record_access_searches(results)

    if not results:
        print("🔍 No relevant memories found.")
        return

    print(f"\n🔍 Top {len(results)} results for: '{args.query}'")
    print(f"{'='*60}")
    for i, (score, doc) in enumerate(results, 1):
        imp = int(doc["meta"].get("importance", 3))
        decay = doc["meta"].get("decay", "normal")
        snippet = doc["body"][:120].replace("\n", " ")
        print(f"\n  {i}. [{doc['path']}]")
        print(f"     Score: {score:.4f} | Imp: {'⭐'*imp} ({imp}) | Decay: {decay}")
        print(f"     {snippet}...")


if __name__ == "__main__":
    main()
