"""诊断：查询改写是否反而稀释了检索分数。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rag_core.config import load_settings     # noqa: E402
from rag_core.kb import KnowledgeBase          # noqa: E402
from rag_core.router import classify           # noqa: E402
from rag_core.qa_chain import _core_terms      # noqa: E402

kb = KnowledgeBase(load_settings())
kb.load_index()
if not kb.is_built:
    kb.build_from_all(include_sample=True)

CASES = [
    "根据《计算机网络》解释 TCP 三次握手",
    "TCP 三次握手",
    "进程和线程的区别是什么？",
    "数据库第一范式和第二范式的区别",
    "快速排序的时间复杂度是多少",
]

print("=" * 78)
print("查询改写对检索分数的影响（离线 TF-IDF，阈值 0.12）")
print("=" * 78)
worse = 0
for q in CASES:
    d = classify(q)
    variants = [("原句", q)]
    if d.expanded_query and d.expanded_query != q:
        variants.append(("扩展式", d.expanded_query))
    core = _core_terms(q)
    variants.append(("改写1·核心术语", core))
    variants.append(("改写2·学科+核心", f"{d.subject} {core}".strip() if d.subject else core))

    print(f"\n问：{q}")
    print(f"   意图={d.intent} 学科={d.subject}")
    scores = {}
    for label, v in variants:
        items = kb.pipeline.search_cs_knowledge(v, subject=d.subject, top_k=4)
        best = max((float(i.get("score", 0.0)) for i in items), default=0.0)
        top = items[0]["source"] if items else "-"
        scores[label] = best
        flag = "✅过线" if best >= 0.12 else "❌不足"
        print(f"   {label:<16} {best:.3f} {flag}  Top1={top}")
    base = scores["原句"]
    final = list(scores.values())[-1]
    if final < base:
        worse += 1
        print(f"   ⚠️ 改写后分数下降 {base:.3f} → {final:.3f}（原句本可命中，改写反而丢失）")

print("\n" + "=" * 78)
print(f"{len(CASES)} 例中 {worse} 例出现「改写后分数低于原句」")
print("=" * 78)
