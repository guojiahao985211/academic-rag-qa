"""知识卡与外部检索层测试（无需 API Key、无需真实网络）。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rag_core.cards import (                      # noqa: E402
    split_front_matter, parse_front_matter, is_card, card_metadata,
    load_card, infer_license, LICENSE_WHITELIST,
)
from rag_core.loader import load_file, chunk_documents      # noqa: E402
from rag_core.external_search import RfcSearcher, _rfc_keyword, search_external  # noqa: E402

fails = []


def ok(cond, msg):
    print(("  ✅ " if cond else "  ❌ ") + msg)
    if not cond:
        fails.append(msg)


print("=" * 70)
print("知识卡 + 外部检索层测试")
print("=" * 70)

# ---------------------------------------------------------------- 1. 解析
print("\n[1] front-matter 解析（内置解析器，零依赖）")
fm_text = """id: demo
type: card
title: 演示卡
subject: 计算机网络
difficulty: 基础
reviewed: true
key_points:
  - 要点一
  - 要点二
sources:
  - type: RFC
    title: RFC 9999
    url: https://example.org/rfc9999
    license: IETF Trust
"""
meta = parse_front_matter(fm_text)
ok(meta.get("title") == "演示卡", "顶层 title 不被 sources 内的 title 覆盖")
ok(meta.get("reviewed") is True, "布尔值解析正确")
ok(len(meta.get("key_points") or []) == 2, "列表解析正确")
ok(isinstance((meta.get("sources") or [{}])[0], dict), "sources 列表项为 dict")

cm = card_metadata(meta)
ok(cm["license_ok"] is True, "IETF Trust 命中白名单")
ok(cm["source_urls"] == ["https://example.org/rfc9999"], "出处链接抽取正确")

# ---------------------------------------------------------------- 2. 清洗顺序
print("\n[2] 数据清洗不得破坏 front-matter（顺序回归）")
p = ROOT / "sample_data" / "cards" / "tcp-three-way-handshake.md"
if p.exists():
    doc = load_file(p)
    m2, body = load_card(doc.text)
    ok(m2.get("title") == "TCP 三次握手", f"清洗后卡片标题仍正确（得到 {m2.get('title')!r}）")
    ok(m2.get("license_ok") is True, "清洗后许可证标注仍正确")
    chunks = chunk_documents([doc], 500, 80)
    ok(len(chunks) == 1, "知识卡整篇成 1 个片段（不被切碎）")
else:
    ok(False, "缺少示例卡片，请先运行 tools/gen_core_cards.py")

# ---------------------------------------------------------------- 3. 许可证推断
print("\n[3] 开放层许可证推断")
ok(infer_license("S7_IETF_TCP.md")[0] == "IETF Trust", "IETF → IETF Trust")
ok(infer_license("S8_W3C_Web.md")[0] == "W3C", "W3C → W3C")
# 决策（2026-10-14）：ACM CCS 保留入库但标为受限——不在白名单 = license_ok=False = 前端 ⚠️
ok(infer_license("S1_ACM_CCS.md")[0] not in LICENSE_WHITELIST,
   "ACM 保留但标为受限（不在白名单，严格模式下排除）")
ok(infer_license("03_计算机网络.md")[0] == "自建", "01~06 示例 → 自建")
ok(infer_license("随便.md")[0] == "unknown", "未知来源 → unknown")

# ---------------------------------------------------------------- 4. 外部检索
print("\n[4] 外部检索层")
ok(_rfc_keyword("TCP 三次握手") == "transmission control", "中文→英文关键词映射")
ok(_rfc_keyword("子网划分怎么做") == "cidr", "子网 → cidr")


class _FakeResp:
    status_code = 200

    def json(self):
        return {"objects": [
            {"name": "rfc9293", "rfc_number": 9293, "title": "Transmission Control Protocol",
             "abstract": "TCP 摘要"},
            {"name": "draft-x", "title": "非 RFC 文档"},
        ]}


class _FakeRequests:
    @staticmethod
    def get(url, params=None, timeout=None):
        assert "title__icontains" in (params or {}), "必须使用 title__icontains"
        return _FakeResp()


import rag_core.external_search as es  # noqa: E402
_orig = es.requests
es.requests = _FakeRequests  # type: ignore
try:
    res = RfcSearcher().search("TCP 三次握手", limit=3)
    ok(len(res) == 1, "非 RFC 文档被过滤，只保留 1 条")
    ok(res[0]["url"] == "https://www.rfc-editor.org/rfc/rfc9293", "RFC 链接构造正确")
    ok(res[0]["layer"] == "外部层", "外部结果标注为外部层")
finally:
    es.requests = _orig

# 无网络降级
class _BrokenRequests:
    @staticmethod
    def get(*a, **k):
        raise OSError("no network")


es.requests = _BrokenRequests  # type: ignore
try:
    ok(search_external("TCP") == {}, "无网络时优雅降级返回空，不抛异常")
finally:
    es.requests = _orig

print("\n" + "=" * 70)
if fails:
    print(f"❌ {len(fails)} 项未通过")
    for f in fails:
        print("   -", f)
    sys.exit(1)
print("✅ 知识卡与外部检索层全部测试通过")
print("=" * 70)
