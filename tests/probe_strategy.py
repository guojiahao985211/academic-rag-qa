"""对比三种「多轮检索如何汇总」的策略对召回率的影响。

A. 原始策略：queries[0]=扩展式，采用最后一轮结果
B. 最高分轮：保留得分最高的一轮
C. 跨轮并集：汇总去重后按分取 Top-K
D. 跨轮并集 + 放宽池子到 Top-K*2
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rag_core.config import Settings, load_settings          # noqa: E402
from rag_core.kb import KnowledgeBase                         # noqa: E402
from rag_core.router import classify                          # noqa: E402
from rag_core.qa_chain import RAGPipeline, _core_terms        # noqa: E402

rows = json.loads((ROOT / "eval" / "eval_set.json").read_text(encoding="utf-8"))["cases"]
s = load_settings()
kb = KnowledgeBase(s)
kb.build_from_all(include_sample=True)
pipe = kb.pipeline


def rounds(decision, question, max_r):
    """生成检索式序列：策略A 用 [扩展式]，B/C/D 用 [原句, 扩展式]。"""
    expanded = decision.expanded_query or question
    seq_a, seq_b = [], []
    seq_a.append(expanded)
    seq_b.append(question)
    if expanded.strip() != question.strip():
        seq_b.append(expanded)
    for i in range(max_r):
        for seq in (seq_a, seq_b):
            nq = _core_terms(question) if i == 0 else (
                f"{decision.subject} {_core_terms(question)}".strip()
                if decision.subject and decision.subject not in seq[-1] else _core_terms(question))
            if nq and nq not in seq:
                seq.append(nq)
    return seq_a, seq_b


USE_SUBJECT = True   # 与生产一致：search_cs_knowledge 会带学科过滤


def run(seq, strategy, top_k, subject=None):
    hits = []
    best_score, best_items = -1.0, []
    for q in seq:
        items = pipe.search_cs_knowledge(q, subject=subject if USE_SUBJECT else None, top_k=top_k)
        cur = max((float(i.get("score", 0.0)) for i in items), default=0.0)
        hits.append(items)
        if cur > best_score:
            best_score, best_items = cur, items
    if strategy == "A":
        return hits[-1]
    if strategy == "B":
        return best_items
    pool = {}
    for items in hits:
        for it in items:
            key = (it.get("source", ""), it.get("text", "")[:80])
            if key not in pool or it["score"] > pool[key]["score"]:
                pool[key] = it
    ranked = sorted(pool.values(), key=lambda i: i["score"], reverse=True)
    if strategy == "C":
        return ranked[:top_k]
    if strategy == "D":
        return ranked[:top_k * 2]
    # E / F：同源去重（多样性），避免多个片段来自同一文件挤占名额
    cap_per_source = 1 if strategy == "E" else 2
    out, cnt = [], {}
    for it in ranked:
        s_ = it["source"]
        if cnt.get(s_, 0) >= cap_per_source:
            continue
        cnt[s_] = cnt.get(s_, 0) + 1
        out.append(it)
        if len(out) >= top_k:
            break
    return out


print("=" * 76)
print("多轮检索汇总策略对比（离线 TF-IDF，Top-K=%d）" % s.top_k)
print("=" * 76)
stat = {k: [0, 0] for k in "ABCDEF"}
flips = []
for c in rows:
    gold = c.get("gold_sources") or []
    if not gold or c.get("type") == "red_team":
        continue
    q = c["question"]
    d = classify(q)
    if not d.require_retrieval and c.get("expect") != "with_citation":
        continue
    seq_a, seq_b = rounds(d, q, s.max_query_rewrites)
    res = {}
    for st in "ABCDEF":
        seq = seq_a if st == "A" else seq_b
        srcs = [i["source"] for i in run(seq, st, s.top_k, d.subject)]
        hit = any(g in srcs for g in gold)
        res[st] = hit
        stat[st][1] += 1
        stat[st][0] += int(hit)
    if res["A"] != res["C"] or res["A"] != res["B"] or res["D"] != res["C"]:
        flips.append((q, gold, res))

for st in "ABCDEF":
    hit, n = stat[st]
    print(f"  策略 {st}: 召回 {hit}/{n} = {hit / n * 100:.1f}%")
print("\n差异样例：")
for q, gold, res in flips[:12]:
    mark = lambda b: "✅" if b else "❌"
    print(f"  {q[:38]:<40} gold={gold}")
    print(f"      A{mark(res['A'])} B{mark(res['B'])} C{mark(res['C'])} D{mark(res['D'])}")
print("\n差异用例数：", len(flips))
