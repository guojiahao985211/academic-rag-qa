"""知识库片段元数据推断。

计算机学科知识库的检索与引用需要比"文件名"更细的维度：
- subject     ：所属学科（操作系统/计算机网络/算法/数据库/…）
- source_type ：资料性质（教材/课件/标准RFC/官方文档/代码）
- chapter     ：所属章节（由 Markdown 标题推断）
- has_code / has_formula：是否含代码块 / 公式，便于代码题与公式题定向检索

这些字段既用于检索过滤（filters），也让模型判断资料是否可信、是否过时。
"""
from __future__ import annotations

import os
import re
from datetime import datetime
from typing import List

from .loader import Document
from .router import infer_subject
from .cards import UNKNOWN_LICENSE, LICENSE_WHITELIST, infer_license

_HEADING_RE = re.compile(r"^#{1,6}\s+(.+?)\s*$", re.M)


def infer_source_type(source: str) -> str:
    """从来源文件名判断资料性质。"""
    s = (source or "").upper()
    if "RFC" in s or "IETF" in s:
        return "标准/RFC"
    if "W3C" in s:
        return "官方文档/标准"
    if "ACM" in s:
        return "标准/分类"
    if "MIT" in s or "OCW" in s:
        return "课件/课程资料"
    if re.match(r"^\d{2}_", source or ""):
        return "教材/课程资料"
    return "资料"


def infer_metadata(source: str) -> dict:
    """推断单个来源的基础元数据（学科 + 资料性质 + 权限 + 更新时间 + 许可证）。"""
    base = {
        "subject": infer_subject(source),
        "source_type": infer_source_type(source),
        "course": None,
        "version": None,
        "chapter": "",
        "has_code": False,
        "has_formula": False,
        "permission": "public",   # public / internal / restricted（用于检索权限过滤）
        "updated": "",            # 资料更新时间（取自文件 mtime），用于过期内容打标
        # —— 知识卡（核心层）相关 ——
        "is_card": False,
        "card_id": "",
        "title": "",
        "reviewed": False,        # 是否经人工审核（未审核的卡片只作补充，不优先引用）
        "layer": "开放层",         # 核心层 / 开放层 / 外部层 / 用户层
        "source_urls": [],
        "difficulty": "",
    }
    lic = infer_license(source)
    base["licenses"] = lic
    base["license_ok"] = any(x in LICENSE_WHITELIST for x in lic)
    return base


def enrich_chunks(chunks: List[Document]) -> List[Document]:
    """为切分后的片段补全元数据（原地修改并返回）。

    章节（chapter）按片段在文档中的顺序跟踪最近的 Markdown 标题。
    """
    current_chapter: dict[str, str] = {}
    for c in chunks:
        m = _HEADING_RE.search(c.text or "")
        if m:
            current_chapter[c.source] = m.group(1).strip()
        meta = dict(c.metadata or {})
        base = infer_metadata(c.source)
        for k, v in base.items():
            meta.setdefault(k, v)
        if meta.get("is_card"):
            # 知识卡：章节直接用卡片标题，且保留 front-matter 已给的学科/审校状态
            meta["chapter"] = meta.get("title") or current_chapter.get(c.source, "")
        else:
            meta["chapter"] = current_chapter.get(c.source, meta.get("chapter", ""))
        meta["has_code"] = "```" in (c.text or "")
        meta["has_formula"] = ("$" in (c.text or "")) or ("\\(" in (c.text or ""))
        if not meta.get("updated"):
            meta["updated"] = _file_mtime(meta.get("path", ""))
        c.metadata = meta
    return chunks


def _file_mtime(path: str) -> str:
    """取文件最后修改时间（YYYY-MM-DD），用于判断资料是否过期。"""
    try:
        if path and os.path.exists(path):
            return datetime.fromtimestamp(os.path.getmtime(path)).strftime("%Y-%m-%d")
    except Exception:
        pass
    return ""


def match_filters(metadata: dict, filters: dict) -> bool:
    """判断片段元数据是否满足检索过滤条件。

    支持：course/chapter/version/source_type/subject/permission/layer，
    以及布尔型 reviewed（需人工审核）、license_ok（来源许可证合规）。
    """
    if not filters:
        return True
    for key, want in filters.items():
        if want is None or want == "":
            continue
        got = (metadata or {}).get(key)
        if got is None:
            continue  # 该片段无此维度的标注，不过滤掉
        if isinstance(want, bool):
            if bool(got) != want:
                return False
            continue
        if isinstance(got, (list, tuple)):
            if str(want) not in [str(x) for x in got]:
                return False
            continue
        if str(want) not in str(got):
            return False
    return True
