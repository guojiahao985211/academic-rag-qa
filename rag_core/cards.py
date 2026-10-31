"""结构化知识卡（Knowledge Card）——核心层数据的载体。

为什么需要知识卡而不是"教材全文"：
  1. 版权：官方教材全文不可任意入库；而**自己重写**的知识点 + 引用官方链接是安全的。
  2. 质量：一张卡 = 定义 / 原理 / 例子 / 代码 / 复杂度 / 常见误区 / 来源，密度远高于原文片段。
  3. 可控：带 `reviewed`（是否人工审核）与 `license`（来源许可证），检索可据此排序与过滤。

卡片格式（Markdown 文件 + YAML front-matter）：

    ---
    id: tcp-three-way-handshake
    type: card
    title: TCP 三次握手
    subject: 计算机网络
    difficulty: 基础
    reviewed: true
    version: 2026-10
    key_points:
      - 第一次：客户端发送 SYN
    sources:
      - type: RFC
        title: RFC 9293
        url: https://www.rfc-editor.org/rfc/rfc9293
        license: IETF Trust
    ---

    # TCP 三次握手
    ...正文...

解析器策略：优先用 PyYAML（若环境已安装），否则使用本模块内置的**受限解析器**
（只支持卡片 schema 用到的语法：标量、块标量 `|`、单层列表、列表内键值对）。
这样在无网/纯净环境下依然零依赖可跑。
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple

# ---------------------------------------------------------------------------
# 许可证白名单：只有这些来源才允许进入知识库并参与检索（合规关）
# ---------------------------------------------------------------------------
LICENSE_WHITELIST = {
    "IETF Trust": "IETF RFC，可引用",
    "CC BY 4.0": "署名即可，可商用",
    "CC BY-SA 4.0": "署名 + 相同方式共享",
    "CC BY-NC-SA 4.0": "非商业，署名 + 相同方式共享",
    "PSF": "Python 官方文档",
    "MIT": "宽松开源许可",
    "Apache-2.0": "宽松开源许可",
    "W3C": "W3C 规范文档",
    "Public Domain": "公有领域",
    "自建": "本项目自行撰写，非复制",
}

# 默认排除：未标注许可证的来源（无法证明可合法使用）
UNKNOWN_LICENSE = "unknown"

_FM_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*(?:\n|\Z)", re.S)


def infer_license(source: str) -> List[str]:
    """按来源文件名推断许可证（用于开放层文档的合规标注）。

    说明（2026-10-14 决策，见 docs/data_sources.md 4.2）：
    ACM CCS 属于**事实性分类体系**（分类名与层级结构），决定**保留**在知识库中；
    但仍标为受限（不在引用白名单，license_ok=False），前端显示 ⚠️，
    开启 license_strict 严格模式时被排除——即"保留但不默认无条件引用"。
    """
    s = (source or "").upper()
    if "RFC" in s or "IETF" in s:
        return ["IETF Trust"]
    if "W3C" in s:
        return ["W3C"]
    if "MIT" in s or "OCW" in s:
        return ["CC BY-NC-SA 4.0"]
    if "ACM" in s:
        # 事实性分类体系：保留入库，但只引用分类名与层级结构，不摘录原文
        return ["ACM（事实性分类体系）"]
    if re.match(r"^\d{2}_", source or ""):
        # 01_~06_ 为本项目自行撰写的课程示例，非复制真实教材
        return ["自建"]
    return [UNKNOWN_LICENSE]


def split_front_matter(text: str) -> Tuple[str, str]:
    """拆分 YAML front-matter 与正文；无 front-matter 时返回 ("", 原文)。"""
    m = _FM_RE.match(text or "")
    if not m:
        return "", text or ""
    return m.group(1), text[m.end():]


# ---------------------------------------------------------------------------
# 内置受限 YAML 解析（零依赖兜底）
# ---------------------------------------------------------------------------
def _parse_scalar(raw: str) -> Any:
    s = raw.strip()
    if not s:
        return ""
    if s[0] in "\"'" and s[-1] == s[0] and len(s) >= 2:
        return s[1:-1]
    low = s.lower()
    if low in ("true", "yes"):
        return True
    if low in ("false", "no"):
        return False
    if low in ("null", "~", ""):
        return None
    try:
        return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        pass
    return s


def _mini_yaml_parse(lines: List[str]) -> Dict[str, Any]:
    """解析受限 YAML：支持 `k: v`、`k: |` 块标量、`k:` 后接 `- v` 列表或 `- k: v` 列表项。"""
    data: Dict[str, Any] = {}
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        if not line.strip() or line.lstrip().startswith("#"):
            i += 1
            continue
        m = re.match(r"^([A-Za-z_][\w\-]*)\s*:(.*)$", line)
        if not m:
            i += 1
            continue
        key, rest = m.group(1), m.group(2).strip()

        # 块标量  key: |
        if rest in ("|", "|-", ">", ">-"):
            buf: List[str] = []
            i += 1
            base_indent = None
            while i < n:
                ln = lines[i]
                if ln.strip():
                    ind = len(ln) - len(ln.lstrip())
                    if base_indent is None:
                        base_indent = ind
                    if ind < base_indent:
                        break
                    buf.append(ln[base_indent:])
                else:
                    buf.append("")
                i += 1
            data[key] = "\n".join(buf).rstrip()
            continue

        # 列表  key:\n  - v   或   key:\n  - k: v\n    k2: v2
        if rest == "":
            i += 1
            items: List[Any] = []
            while i < n:
                ln = lines[i]
                if not ln.strip():
                    i += 1
                    continue
                ind = len(ln) - len(ln.lstrip())
                if not ln.lstrip().startswith("- ") and ln.lstrip() != "-":
                    break
                item_raw = ln.lstrip()[1:].strip()
                i += 1
                # 收集该列表项的后续缩进行（形如 `    k: v`）
                sub: Dict[str, Any] = {}
                while i < n:
                    nxt = lines[i]
                    if not nxt.strip():
                        break
                    nind = len(nxt) - len(nxt.lstrip())
                    if nind <= ind:
                        break
                    mm = re.match(r"^([A-Za-z_][\w\-]*)\s*:(.*)$", nxt.strip())
                    if mm:
                        sub[mm.group(1)] = _parse_scalar(mm.group(2))
                    i += 1
                if sub:
                    if item_raw:
                        sub["_value"] = _parse_scalar(item_raw)
                    items.append(sub)
                else:
                    items.append(_parse_scalar(item_raw))
            data[key] = items
            continue

        data[key] = _parse_scalar(rest)
        i += 1
    return data


def parse_front_matter(fm_text: str) -> Dict[str, Any]:
    """解析 front-matter 文本为字典（优先 PyYAML，回退内置解析器）。"""
    if not fm_text.strip():
        return {}
    try:
        import yaml  # type: ignore
        got = yaml.safe_load(fm_text)
        return got if isinstance(got, dict) else {}
    except Exception:
        pass
    return _mini_yaml_parse(fm_text.splitlines())


# ---------------------------------------------------------------------------
# 知识卡元数据抽取
# ---------------------------------------------------------------------------
def is_card(meta: Dict[str, Any]) -> bool:
    """是否为知识卡：显式 type: card，或同时具备 id + title + subject。"""
    if not meta:
        return False
    if str(meta.get("type", "")).lower() == "card":
        return True
    return bool(meta.get("id")) and bool(meta.get("title")) and bool(meta.get("subject"))


def card_metadata(meta: Dict[str, Any]) -> Dict[str, Any]:
    """把 front-matter 转成片段元数据（供检索过滤与前端展示）。"""
    out: Dict[str, Any] = {
        "is_card": True,
        "card_id": meta.get("id") or "",
        "title": meta.get("title") or "",
        "subject": meta.get("subject") or "",
        "difficulty": meta.get("difficulty") or "",
        "reviewed": bool(meta.get("reviewed", False)),
        "version": str(meta.get("version") or ""),
        "key_points": meta.get("key_points") or [],
        "common_mistakes": meta.get("common_mistakes") or [],
        "complexity": meta.get("complexity") or "",
        "layer": "核心层",          # 核心层 / 开放层 / 外部层 / 用户层
        "source_urls": [],
        "licenses": [],
    }
    for s in meta.get("sources") or []:
        if not isinstance(s, dict):
            continue
        url = str(s.get("url") or "").strip()
        lic = str(s.get("license") or UNKNOWN_LICENSE).strip()
        if url:
            out["source_urls"].append(url)
        if lic and lic not in out["licenses"]:
            out["licenses"].append(lic)
    if not out["licenses"]:
        out["licenses"] = [UNKNOWN_LICENSE]
    # 许可证白名单校验：只要有一个来源在白名单内即视为合规
    out["license_ok"] = any(lic in LICENSE_WHITELIST for lic in out["licenses"])
    return out


def load_card(text: str) -> Tuple[Dict[str, Any], str]:
    """从卡片原文中取出（卡片元数据, 正文）。"""
    fm, body = split_front_matter(text)
    meta = parse_front_matter(fm)
    if not is_card(meta):
        return {}, text
    return card_metadata(meta), body
