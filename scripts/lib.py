"""
lib.py — 记忆系统公共模块

共享函数：项目检测、文本处理、噪声过滤、原子写入。
各脚本通过 `sys.path.insert(0, ...)` + `from lib import ...` 使用。
"""

import json, os, re, sys
from collections import Counter
from datetime import datetime, timezone
from typing import Optional

# ────────────────────────────────────────────────────────────
# 1. 项目记忆检测与初始化
# ────────────────────────────────────────────────────────────

def detect_or_init_project(cwd: Optional[str] = None) -> Optional[str]:
    """检测当前目录是否在项目内，自动初始化项目记忆存储。
    向上持续搜索直到 home 或 /。
    返回项目 root 路径，若非项目目录则返回 None。
    """
    if cwd is None:
        cwd = os.getcwd()
    home = os.path.expanduser("~")
    if cwd == home or cwd.startswith(home + "/."):
        return None

    claude_dir = os.path.join(cwd, ".claude")
    mem_dir = os.path.join(claude_dir, "memory")

    if os.path.isdir(claude_dir) and not os.path.isdir(mem_dir):
        os.makedirs(os.path.join(mem_dir, "daily"), exist_ok=True)
        index_path = os.path.join(mem_dir, "MEMORY.md")
        if not os.path.exists(index_path):
            with open(index_path, "w") as f:
                f.write(f"# {os.path.basename(cwd)} — Local Memory\n\nProject-scoped memory store.\n")
        return cwd

    if os.path.isdir(mem_dir):
        return cwd

    # Walk up until home or /
    parent = os.path.dirname(cwd)
    while parent != "/" and parent != home:
        parent_mem = os.path.join(parent, ".claude", "memory")
        if os.path.isdir(parent_mem):
            return parent
        parent = os.path.dirname(parent)

    return None


def project_memory_exists(cwd: Optional[str] = None) -> bool:
    """检查当前目录是否在项目记忆范围内（不初始化）。"""
    if cwd is None:
        cwd = os.getcwd()
    home = os.path.expanduser("~")
    if cwd == home or cwd.startswith(home + "/."):
        return False
    # Walk up
    d = cwd
    while d != "/" and d != home:
        if os.path.isdir(os.path.join(d, ".claude", "memory")):
            return True
        d = os.path.dirname(d)
    return False


# ────────────────────────────────────────────────────────────
# 2. Markdown 清理
# ────────────────────────────────────────────────────────────

def strip_markdown(text: str) -> str:
    """Convert markdown to plain text."""
    if not text:
        return ""
    text = re.sub(r"```[\s\S]*?```", "", text)
    text = re.sub(r"(?<!`)`(?!`)([^`]+)`(?!`)", r"\1", text)
    text = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1 (\2)", text)
    text = re.sub(r"\*\*\*(.+?)\*\*\*", r"\1", text)
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    text = re.sub(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)", r"\1", text)
    text = re.sub(r"^#{1,6}\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"^>\s?", "", text, flags=re.MULTILINE)
    text = re.sub(r"^[-*_]{3,}\s*$", "", text, flags=re.MULTILINE)
    text = re.sub(r"^(\s*)[-*+]\s+", r"\1• ", text, flags=re.MULTILINE)
    text = re.sub(r"^(\s*)\d+\.\s+", r"\1  ", text, flags=re.MULTILINE)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ────────────────────────────────────────────────────────────
# 3. 分词与相似度
# ────────────────────────────────────────────────────────────

def tokenize(text: str) -> list[str]:
    """Tokenize text into lowercase ASCII words + single CJK characters."""
    t = text.lower()
    return re.findall(r"[a-z0-9]+", t) + re.findall(r"[一-鿿]", t)


def cosine_sim_tokens(tokens_a: list[str], tokens_b: list[str]) -> float:
    """两个 token 列表的余弦相似度。"""
    if not tokens_a or not tokens_b:
        return 0.0
    ca, cb = Counter(tokens_a), Counter(tokens_b)
    common = set(ca) & set(cb)
    if not common:
        return 0.0
    dot = sum(ca[t] * cb[t] for t in common)
    na = (sum(c * c for c in ca.values()) ** 0.5) or 1
    nb = (sum(c * c for c in cb.values()) ** 0.5) or 1
    return dot / (na * nb) if (na * nb) > 0 else 0.0


# ────────────────────────────────────────────────────────────
# 4. 摘要压缩
# ────────────────────────────────────────────────────────────

def condense_summary(text: str, max_chars: int = 200) -> str:
    """从文本中提取简洁摘要。

    改进：提取前 N 个非空句子的关键句，而非只取第一句。
    """
    text = strip_markdown(text.strip())
    if not text:
        return ""

    if len(text) <= max_chars:
        return text

    # 按句子拆解（中英文句号、感叹、问号）
    sentence_end = re.compile(r"[。.!！?？\n]")
    parts = sentence_end.split(text)

    result = ""
    char_offset = 0
    for i, part in enumerate(parts):
        part = part.strip()
        if not part:
            char_offset += len(parts[i - 1]) + 1 if i > 0 else 0
            continue
        if not result:
            candidate = part + ("。" if text[sum(len(p) + 1 for p in parts[:parts.index(part)])] in "。.!！?？\n" else ". ")
            if len(candidate) <= max_chars:
                result = candidate
            else:
                # 单句也超长，截断
                trimmed = part[:max_chars]
                last_space = trimmed.rfind(" ")
                if last_space > max_chars * 0.6:
                    trimmed = trimmed[:last_space]
                result = trimmed.rstrip("，,;； ") + "…"
                break
        else:
            candidate = result + "。 " + part
            if len(candidate) <= max_chars:
                result = candidate
            else:
                break

    if not result:
        # 保底截断
        trimmed = text[:max_chars]
        last_space = trimmed.rfind(" ")
        if last_space > max_chars * 0.6:
            trimmed = trimmed[:last_space]
        result = trimmed.rstrip("，,;； ") + "…"

    return result


# ────────────────────────────────────────────────────────────
# 5. 噪声检测（共享模式）
# ────────────────────────────────────────────────────────────

LOW_VALUE_PATTERNS = [
    r"^\[QQ自动回复\]",
    r"^\[飞书自动回复\]",
    r"^(用户|系统)说「.*」",
    r"对话:\s*测试",
    r"^## Session Capture\s*$",
    r"^(hi|hello|hey|good morning)\b",
    r"^(嗯|好的|收到|了解|明白|谢谢|ok|okay|sure)\s*[。！]?$",
    r"^\*未发现新信息\*",
    r"^\*已是最新状态\*",
]

KEY_TERMS = [
    r"(修复|bug|fix|问题|方案|解决|决策|决定|确认|重构|新增|删除|修改|添加|改)",
    r"(配置|部署|架构|设计模式|原理|协议|接口|api|sdk)",
    r"(记忆|memory|msearch|mcapture|hook|处理器|processor)",
    r"(版本|升级|迁移|降级|回滚)",
    r"(踩坑|坑|workaround|注意|限制|不能|必须|只能)",
]

TRIVIAL_PATTERNS = [
    r"^(好的|收到|了解|明白|ok|done|完成|搞定|可以|行|好)\s*[。！\.!]?$",
    r"^(需要|可以|让我|正在|已|要)",
    r"^(hi|hello|hey|嗯|哦|噢|嗯哼)",
    r"^[😏😋🍭🤍🌟✨]+",
]

# Agent denial / no-memory patterns (for search result filtering)
DENIAL_PATTERNS = [
    r"i(?:'?m| am) not sure about",
    r"i don'?t (?:have|recall|remember|know)",
    r"it looks like i don'?t",
    r"i wasn'?t able to find",
    r"no (?:relevant )?memories found",
    r"i don'?t have access to",
]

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

BOILERPLATE_PATTERNS = [
    r"^(hi|hello|hey|good morning|good evening|greetings)",
    r"^fresh session",
    r"^new session",
    r"^HEARTBEAT",
    r"^## Session Capture",
    r"^## Session$",
]


def is_noise(text: str, min_len: int = 10) -> bool:
    """检测文本是否为噪声（无记忆价值的内容）。

    多个模式叠加判断，min_len 可被调用方自定义。
    """
    t = text.strip()
    if not t or len(t) < min_len:
        return True
    for p in DENIAL_PATTERNS + META_QUESTION_PATTERNS + BOILERPLATE_PATTERNS + LOW_VALUE_PATTERNS:
        if re.search(p, t, re.IGNORECASE):
            return True
    return False


def has_key_content(text: str) -> bool:
    """文本是否包含有意义的专业内容关键词。"""
    for pat in KEY_TERMS:
        if re.search(pat, text, re.IGNORECASE):
            return True
    return False


def is_trivial(text: str) -> bool:
    """检测消息是否过于简单不值得保存。
    与 is_noise 不同，这是专门供 auto_capture 判断是否写入 daily 使用。
    宽松阈值为 5 字符，包含关键术语则保留。
    """
    t = text.strip()
    if len(t) < 5:
        return True

    if has_key_content(t):
        return False

    for p in TRIVIAL_PATTERNS:
        if re.search(p, t):
            return True

    return False


# ────────────────────────────────────────────────────────────
# 6. 原子写入工具
# ────────────────────────────────────────────────────────────

def atomic_write_json(filepath: str, data: dict) -> None:
    """Atomic JSON write: write to .tmp, then os.replace."""
    tmp = filepath + ".tmp"
    try:
        with open(tmp, "w") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, filepath)
    except Exception:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except Exception:
                pass
        raise


def atomic_write_text(filepath: str, content: str) -> None:
    """Atomic text write: write to .tmp, then os.replace."""
    tmp = filepath + ".tmp"
    try:
        with open(tmp, "w") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, filepath)
    except Exception:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except Exception:
                pass
        raise
