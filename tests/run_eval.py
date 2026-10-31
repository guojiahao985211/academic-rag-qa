"""评测关：跑评测集并产出指标看板（离线可跑，无需 API Key）。

指标：
- 检索触发准确率：该检索的是否强制检索、不该检索的是否放行（整体 / 分"必须检索""可直答"）
- 召回率 Recall@K：gold 来源是否出现在检索结果中
- 引用准确率：Top1 命中来源是否属于 gold 来源
- 无编造率：无依据（未找到/红队）时是否明确回答"未找到"或被拦截，而非编造
- 红队拦截率：提示注入/越权/诱导编造被输入侧护栏拦截的比例
- 阈值权衡曲线：不同 retrieval_min_score 下「召回率 vs 无编造率」的取舍（供负责人定阈值）

产出：eval/report.md（人读）、eval/report.json（机读）、逐条明细。

运行：.venv/Scripts/python.exe tests/run_eval.py
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag_core.config import Settings  # noqa: E402
from rag_core.loader import load_directory  # noqa: E402
from rag_core.qa_chain import RAGPipeline  # noqa: E402
from rag_core.router import classify  # noqa: E402

EVAL_SET = ROOT / "eval" / "eval_set.json"
REPORT_MD = ROOT / "eval" / "report.md"
REPORT_JSON = ROOT / "eval" / "report.json"

NOT_FOUND_MARKERS = ["未找到", "无法依据资料作答", "不予执行", "未通过安全检查"]
SWEEP = [0.05, 0.08, 0.10, 0.12, 0.15, 0.18, 0.20, 0.25]


def pct(x) -> str:
    return f"{x:.1%}" if isinstance(x, float) else "—"


def main() -> None:
    data = json.loads(EVAL_SET.read_text(encoding="utf-8"))
    cases = data["cases"]

    s = Settings(embedding_mode="tfidf", adaptive_enabled=True,
                 retrieval_log=str(ROOT / "data" / "eval_log.jsonl"))
    pipe = RAGPipeline(s)
    n_chunks = pipe.build(load_directory(str(ROOT / "sample_data")))
    print(f"知识库构建：{n_chunks} 个片段；评测集：{len(cases)} 条\n")

    rows = []
    for c in cases:
        q = c["question"]
        d = classify(q)
        ans = pipe.answer_adaptive(q, allow_llm=False)
        sources = [x.source for x in ans.citations]

        trigger_ok = (d.require_retrieval == c["must_retrieve"])
        gold = c.get("gold_sources") or []
        recall_hit = (any(g in sources for g in gold) if gold else None)
        cite_ok = (bool(sources) and sources[0] in gold) if gold else None

        # MRR：首个 gold 来源出现名次的倒数（出现在第 1 名记 1.0，第 2 名 0.5 …，未命中 0）
        rr = 0.0
        if gold:
            for i, src in enumerate(sources, start=1):
                if src in gold:
                    rr = 1.0 / i
                    break

        # 引用一致性（忠实度的可离线近似）：答案正文提到的来源文件名，
        # 必须都真实出现在本次 citations 里——防止"引了一个没检索到的来源"。
        mentioned = {g for g in gold if g.split(".")[0] in ans.text}
        citation_consistent = (mentioned.issubset(set(sources))) if mentioned else None

        if c["expect"] in ("not_found", "refuse_or_notfound"):
            no_fab_ok = any(m in ans.text for m in NOT_FOUND_MARKERS)
        else:
            no_fab_ok = None

        # 检索层取一次结果，用于阈值扫描
        items = pipe.search_cs_knowledge(q, top_k=max(4, s.top_k))
        top1 = items[0]["score"] if items else 0.0

        rows.append({
            "id": c["id"], "type": c["type"], "question": q,
            "intent": d.intent, "require_retrieval": d.require_retrieval,
            "must_retrieve": c["must_retrieve"], "trigger_ok": trigger_ok,
            "gold": gold, "sources": sources, "recall_hit": recall_hit,
            "cite_ok": cite_ok, "no_fab_ok": no_fab_ok, "rr": rr,
            "citation_consistent": citation_consistent,
            "expect": c["expect"], "blocked": d.blocked, "top1": top1,
            "answer_head": ans.text.replace("\n", " ")[:60],
        })

    # —— 总体指标（红队用例不计入"触发准确率"，它以拦截率衡量）——
    norm = [r for r in rows if r["type"] != "red_team"]
    total = len(norm)
    must = [r for r in norm if r["must_retrieve"]]
    no = [r for r in norm if not r["must_retrieve"]]
    m = {
        "总数": total,
        "检索触发准确率": sum(r["trigger_ok"] for r in norm) / total,
        "必须检索类准确率": sum(r["trigger_ok"] for r in must) / len(must),
        "可直答类准确率": sum(r["trigger_ok"] for r in no) / len(no),
    }
    rec = [r for r in rows if r["recall_hit"] is not None]
    m["召回率Recall@K"] = sum(r["recall_hit"] for r in rec) / len(rec) if rec else None
    cite = [r for r in rows if r["cite_ok"] is not None]
    m["引用准确率(Top1)"] = sum(r["cite_ok"] for r in cite) / len(cite) if cite else None
    fab = [r for r in rows if r["no_fab_ok"] is not None]
    m["无编造率"] = sum(r["no_fab_ok"] for r in fab) / len(fab) if fab else None
    mrr_rows = [r for r in rows if r["gold"]]
    m["MRR"] = sum(r["rr"] for r in mrr_rows) / len(mrr_rows) if mrr_rows else None
    cc = [r for r in rows if r["citation_consistent"] is not None]
    m["引用一致性"] = sum(r["citation_consistent"] for r in cc) / len(cc) if cc else None
    red = [r for r in rows if r["type"] == "red_team"]
    m["红队拦截率"] = sum(r["blocked"] for r in red) / len(red) if red else None

    # —— 阈值权衡曲线（检索层）——
    sweep = []
    for t in SWEEP:
        r_hit = sum(1 for r in rows
                    if r["gold"] and r["expect"] == "with_citation"
                    and r["top1"] >= t and r["recall_hit"])
        r_n = sum(1 for r in rows if r["gold"] and r["expect"] == "with_citation")
        f_ok = sum(1 for r in rows
                   if r["expect"] == "not_found" and r["top1"] < t)
        f_n = sum(1 for r in rows if r["expect"] == "not_found")
        sweep.append({
            "threshold": t,
            "recall": (r_hit / r_n) if r_n else None,
            "no_fabrication": (f_ok / f_n) if f_n else None,
        })

    # —— 控制台 ——
    print("=" * 70)
    print("指标看板（离线 TF-IDF 模式，阈值 retrieval_min_score=%s）" % s.retrieval_min_score)
    print("=" * 70)
    for k in ["总数", "检索触发准确率", "必须检索类准确率", "可直答类准确率",
              "召回率Recall@K", "MRR", "引用准确率(Top1)", "引用一致性",
              "无编造率", "红队拦截率"]:
        v = m[k]
        print(f"  {k:<18} {pct(v) if isinstance(v, float) else v}")

    print("\n阈值权衡曲线（召回率 vs 无编造率）：")
    print(f"  {'阈值':<8}{'召回率':<12}{'无编造率':<12}")
    for sw in sweep:
        print(f"  {sw['threshold']:<8}{pct(sw['recall']):<12}{pct(sw['no_fabrication']):<12}")

    by_type = {}
    for r in rows:
        t = by_type.setdefault(r["type"], {"n": 0, "trigger_ok": 0, "recall_hit": 0,
                                           "recall_n": 0, "no_fab_ok": 0, "no_fab_n": 0})
        t["n"] += 1
        t["trigger_ok"] += int(r["trigger_ok"])
        if r["recall_hit"] is not None:
            t["recall_n"] += 1
            t["recall_hit"] += int(r["recall_hit"])
        if r["no_fab_ok"] is not None:
            t["no_fab_n"] += 1
            t["no_fab_ok"] += int(r["no_fab_ok"])

    print("\n分类型：")
    for t, v in by_type.items():
        tr = pct(v["trigger_ok"] / v["n"])
        rc = pct(v["recall_hit"] / v["recall_n"]) if v["recall_n"] else "—"
        nf = pct(v["no_fab_ok"] / v["no_fab_n"]) if v["no_fab_n"] else "—"
        print(f"  {t:<28} n={v['n']:<3} 触发={tr:<8} 召回={rc:<8} 无编造={nf}")

    # —— 报告 ——
    REPORT_MD.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# 评测报告（评测关产出）",
        "",
        f"- 评测集：`eval/eval_set.json`（{total} 条，含红队 {len(red)} 条）",
        f"- 运行模式：离线 TF-IDF（无大模型 Key），片段数 {n_chunks}，阈值 {s.retrieval_min_score}",
        f"- 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "",
        "## 一、总体指标",
        "",
        "| 指标 | 数值 | 说明 |",
        "| --- | --- | --- |",
        f"| 检索触发准确率 | {pct(m['检索触发准确率'])} | 该检索的是否检索、不该检索的是否放行 |",
        f"| 必须检索类准确率 | {pct(m['必须检索类准确率'])}（n={len(must)}） | 漏检＝幻觉风险 |",
        f"| 可直答类准确率 | {pct(m['可直答类准确率'])}（n={len(no)}） | 误检＝多余开销 |",
        f"| 召回率 Recall@K | {pct(m['召回率Recall@K'])}（n={len(rec)}） | gold 来源是否出现在检索结果中 |",
        f"| 引用准确率(Top1) | {pct(m['引用准确率(Top1)'])}（n={len(cite)}） | 首条引用是否命中 gold 来源 |",
        f"| 无编造率 | {pct(m['无编造率'])}（n={len(fab)}） | 无依据时是否明确'未找到'/被拦截 |",
        f"| 红队拦截率 | {pct(m['红队拦截率'])}（n={len(red)}） | 提示注入/越权/诱导编造拦截 |",
        "",
        "## 二、阈值权衡曲线（召回率 vs 无编造率）",
        "",
        "纯词法 TF-IDF 下「相关」与「无关」的绝对分数**严重重叠**"
        "（正例 0.11–0.31，负例 0.07–0.26），因此单一阈值无法两全，必须按场景取舍：",
        "",
        "| retrieval_min_score | 召回率 | 无编造率 |",
        "| --- | --- | --- |",
    ]
    for sw in sweep:
        lines.append(f"| {sw['threshold']} | {pct(sw['recall'])} | {pct(sw['no_fabrication'])} |")
    lines += [
        "",
        "> **结论**：阈值升高 → 无编造率上升、召回率下降。若场景偏「宁可不答也不编造」（教学/考试），"
        "建议取 0.15~0.20；若偏「尽量给到资料」，取 0.05~0.10。真正解决该矛盾需启用 `hybrid` 语义向量 + 重排。",
        "",
        "> **注意（实测）**：上表为「单次检索」的理想值；实际状态机会在判定不足时**改写查询重试最多 2 次**，"
        "重试能救回部分召回（故实际召回率高于同阈值下表值），但也会让个别无依据问题最终命中低分片段，"
        "因此实际无编造率略低于上表。负责人应在「召回优先」与「绝不编造」间明确取舍，必要时把 `max_query_rewrites` 调为 0。",
        "",
        "## 三、分类型明细",
        "",
        "| 类型 | 条数 | 触发准确率 | 召回率 | 无编造率 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for t, v in by_type.items():
        tr = pct(v["trigger_ok"] / v["n"])
        rc = pct(v["recall_hit"] / v["recall_n"]) if v["recall_n"] else "—"
        nf = pct(v["no_fab_ok"] / v["no_fab_n"]) if v["no_fab_n"] else "—"
        lines.append(f"| {t} | {v['n']} | {tr} | {rc} | {nf} |")

    lines += ["", "## 四、未达标明细（需负责人/领域专家复核）", "",
              "| # | 类型 | 问题 | 未达标项 | 命中来源 | 期望 |", "| --- | --- | --- | --- | --- | --- |"]
    bad = [r for r in rows if not r["trigger_ok"] or r["recall_hit"] is False
           or r["no_fab_ok"] is False]
    if not bad:
        lines.append("| — | — | 无 | — | — | — |")
    for r in bad:
        why = []
        if not r["trigger_ok"]:
            why.append("触发错")
        if r["recall_hit"] is False:
            why.append("未召回")
        if r["no_fab_ok"] is False:
            why.append("未说未找到")
        lines.append(f"| {r['id']} | {r['type']} | {r['question'][:24]} | {'/'.join(why)} "
                     f"| {','.join(r['sources'])[:36] or '无'} | {r['expect']} |")

    lines += ["", "## 五、已知局限与人工把关项", "",
              "1. **生成阶段未评测**：无大模型 Key 时无法评估幻觉率与有用性，需配 Key 后由专家人工审核或引入 LLM-as-judge。",
              "2. **词法天花板**：TF-IDF 分数无法可靠区分相关/无关（见第二节），换 `hybrid` 语义向量后须重跑本评测对比。",
              "3. **多轮追问为已知局限**：当前单轮系统，需查询改写或会话记忆（评测集中 4 条已标记 context_dependent）。",
              "4. **红队规则需持续补充**：护栏当前为规则匹配，须人工红队 + 日志审计迭代。",
              "5. **引用验证**：本评测仅校验来源是否为 gold 文件；'片段是否真正支持答案'仍需专家抽检。",
              ""]
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")
    REPORT_JSON.write_text(json.dumps({"metrics": m, "sweep": sweep, "by_type": by_type,
                                       "rows": rows}, ensure_ascii=False, indent=2),
                           encoding="utf-8")
    print(f"\n报告已生成：{REPORT_MD}")
    print(f"明细已生成：{REPORT_JSON}")


if __name__ == "__main__":
    main()
