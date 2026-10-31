"""外部检索层：本地知识库不足时，查询官方外部来源。

设计原则（与「开放资源 + 自建知识卡 + 外部检索」路线一致）：
  1. **只取元数据与链接，不存全文** —— 版权归原作者，全文入库有风险；
     这里检索到的内容只作为"参考链接"呈现，供用户核实。
  2. **不冒充知识库来源** —— 外部结果单独标注为「外部层」，不参与"资料是否充分"的判定，
     避免因外部命中就放松编造门槛。
  3. **可插拔 + 优雅降级** —— 无网络/接口变更时返回空与原因，绝不影响主流程。

当前适配器：
  - RfcSearcher      ：IETF Datatracker API，检索 RFC 标题与摘要（真实可用，无需 Key）
  - OfficialDocSearcher：官方文档站内搜索（占位，需配置 endpoint 后启用）
"""
from __future__ import annotations

import json
import re
from typing import Dict, List, Optional

try:  # requests 是可选依赖，缺失时外部检索自动不可用
    import requests
except Exception:  # pragma: no cover
    requests = None  # type: ignore

TIMEOUT = 6.0


class ExternalResult(Dict):
    """外部检索结果：title / url / snippet / source_name / license。"""


class ExternalSearcher:
    """外部检索适配器基类。"""

    name: str = "base"

    def available(self) -> bool:
        return requests is not None

    def search(self, query: str, limit: int = 3) -> List[dict]:
        raise NotImplementedError


class RfcSearcher(ExternalSearcher):
    """检索 IETF RFC：用 Datatracker 公开 API 取标题与摘要，不取全文。"""

    name = "RFC"
    API = "https://datatracker.ietf.org/api/v1/doc/document/"

    def search(self, query: str, limit: int = 3) -> List[dict]:
        if not self.available():
            return []
        kw = _rfc_keyword(query)
        if not kw:
            return []
        try:
            # 注意：Datatracker 只支持 title__icontains（title__contains 恒返回 0 条）
            r = requests.get(self.API, params={          # type: ignore[union-attr]
                "title__icontains": kw, "format": "json", "limit": str(limit * 3),
            }, timeout=TIMEOUT)
            if r.status_code != 200:
                return []
            objs = (r.json() or {}).get("objects", [])
        except Exception:
            return []
        out = []
        for o in objs:
            num = o.get("rfc_number")
            if not num:
                m = re.match(r"^rfc(\d+)$", (o.get("name") or "").lower())
                num = int(m.group(1)) if m else None
            if not num:
                continue
            title = (o.get("title") or "").strip()
            out.append({
                "title": f"RFC {num}" + (f"：{title}" if title else ""),
                "url": f"https://www.rfc-editor.org/rfc/rfc{num}",
                "snippet": (o.get("abstract") or "")[:300],
                "source_name": "IETF RFC",
                "license": "IETF Trust",
                "layer": "外部层",
            })
            if len(out) >= limit:
                break
        return out


class OfficialDocSearcher(ExternalSearcher):
    """官方文档站内搜索（占位实现）。

    启用方式：在 config.json 设置 official_docs_endpoint（形如
    https://your-search-service/search?q={query}&site={site}），返回 JSON 数组
    [{title, url, snippet}]。未配置时本适配器不产生结果。
    """

    name = "官方文档"
    SITES = {
        "python": "docs.python.org",
        "mdn": "developer.mozilla.org",
        "w3c": "www.w3.org",
    }

    def __init__(self, endpoint: str = ""):
        self.endpoint = endpoint or ""

    def available(self) -> bool:
        return bool(self.endpoint) and requests is not None

    def search(self, query: str, limit: int = 3) -> List[dict]:
        if not self.available():
            return []
        try:
            r = requests.get(self.endpoint, params={"query": query},  # type: ignore[union-attr]
                             timeout=TIMEOUT)
            if r.status_code != 200:
                return []
            data = r.json()
        except Exception:
            return []
        if not isinstance(data, list):
            return []
        out = []
        for it in data[:limit]:
            if not isinstance(it, dict) or not it.get("url"):
                continue
            out.append({
                "title": it.get("title") or it["url"],
                "url": it["url"],
                "snippet": (it.get("snippet") or "")[:300],
                "source_name": "官方文档",
                "license": "unknown",
                "layer": "外部层",
            })
        return out


def _rfc_keyword(query: str) -> str:
    """从问题里抽出适合查 RFC 的英文关键词（中文问题先尝试常见术语映射）。"""
    q = (query or "").strip()
    table = {
        "三次握手": "transmission control", "握手": "handshake",
        "拥塞控制": "congestion", "tcp": "tcp", "udp": "udp",
        "ip": "ip", "路由": "routing", "dns": "domain name",
        "http": "http", "tls": "transport layer security",
        "quic": "quic", "子网": "cidr", "cidr": "cidr",
    }
    low = q.lower()
    for zh, en in table.items():
        if zh in low:
            return en
    en = re.findall(r"[A-Za-z][A-Za-z0-9\-]{2,}", q)
    return en[0] if en else ""


def search_external(query: str, limit: int = 3,
                    endpoint: str = "") -> Dict[str, List[dict]]:
    """并发（顺序）调用各外部适配器；返回 {适配器名: 结果列表}。"""
    out: Dict[str, List[dict]] = {}
    if requests is None:
        return out
    for s in (RfcSearcher(), OfficialDocSearcher(endpoint)):
        try:
            res = s.search(query, limit=limit)
        except Exception:
            res = []
        if res:
            out[s.name] = res
    return out
