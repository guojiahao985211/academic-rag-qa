"""数据清洗模块：文档进入向量库前的文本规范化与去噪。

设计原则（保守、可解释、不丢内容）：
1. 仅在内存中转换，绝不修改或删除用户的原始文件（source files 只读）。
2. 只去除"明显噪声"：零宽字符、控制字符、HTML/XML 标签残留、多余空白、
   超长空行；不改动任何语义内容。
3. 对切片做"精确去重"，避免同一段落在索引中重复出现、放大相似度偏差。
4. 过滤纯空/过短碎片，但不设上限截断（超长片段应交回切分器处理，而非丢弃）。
"""
from __future__ import annotations

import re
import unicodedata
from typing import TYPE_CHECKING, List

if TYPE_CHECKING:
    from .loader import Document

# 控制字符（保留 \n \t）
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
# 零宽字符
_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]")
# HTML / XML 标签（应对网页抓取残留）
_TAG_RE = re.compile(r"<[^>]+>")
# 不间断空格等 -> 普通空格
_WS_RE = re.compile(r"[ \t\u00a0\u3000]+")
# 连续 3 个以上换行 -> 两个
_NEWLINE_RE = re.compile(r"\n{3,}")


def normalize_text(text: str) -> str:
    """对单段文本做规范化清洗，保持语义完整。"""
    if not text:
        return ""
    # 1) Unicode 归一化：统一全角/半角、兼容等价字符（如全角字母、全角空格）
    text = unicodedata.normalize("NFKC", text)
    # 2) 去除零宽字符（零宽空格、连字控制等）
    text = _ZERO_WIDTH_RE.sub("", text)
    # 3) 去除 HTML / XML 标签（网页抓取常见残留）
    text = _TAG_RE.sub(" ", text)
    # 4) 去除控制字符（保留换行与制表符）
    text = _CONTROL_RE.sub("", text)
    # 5) 空白统一：不间断空格/全角空格/制表符 -> 普通空格
    text = _WS_RE.sub(" ", text)
    # 6) 折叠多余空行，最多保留两个换行（保留段落结构）
    text = _NEWLINE_RE.sub("\n\n", text)
    # 7) 去除每行首尾空白，再整体收尾
    text = "\n".join(line.strip() for line in text.split("\n"))
    return text.strip()


def clean_documents(documents: List[Document]) -> List[Document]:
    """对整个文档列表做清洗：规范文本、按"精确内容"去重。"""
    cleaned: List[Document] = []
    seen_text: set[str] = set()
    for doc in documents:
        text = normalize_text(doc.text)
        if not text:
            continue  # 清洗后为空则跳过该文档
        if text in seen_text:
            continue  # 完全相同的文档只保留一份
        seen_text.add(text)
        cleaned.append(
            Document(text=text, source=doc.source, metadata={**doc.metadata})
        )
    return cleaned


def deduplicate_chunks(chunks: List[Document], min_len: int = 10) -> List[Document]:
    """对切片去重并过滤过短碎片；保守处理，不丢弃有语义内容。"""
    out: List[Document] = []
    seen: set[str] = set()
    for chunk in chunks:
        key = chunk.text.strip()
        if len(key) < min_len:
            continue  # 过短（多为噪声/孤立标点）
        if key in seen:
            continue  # 精确重复
        seen.add(key)
        out.append(chunk)
    return out
