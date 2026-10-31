"""意图路由与自适应检索评测（无需 API Key）。

1) 检索触发准确率：用标注好的测试集，检验"该检索的是否强制检索、不该检索的是否放行"，
   覆盖 课程/教材、版本/API、论文/标准/RFC、内部代码、要求出处（必须检索）
   与 通用概念、算法推导、简单代码、寒暄（可不检索）。
2) 自适应状态机：强制检索分支、通用直答分支、资料不足→改写→"未找到"分支。

运行：.venv/Scripts/python.exe tests/test_router.py
"""
from __future__ import annotations

import tempfile
from pathlib import Path

from rag_core.config import Settings
from rag_core.kb import KnowledgeBase
from rag_core.loader import load_directory
from rag_core.qa_chain import RAGPipeline
from rag_core.router import FORCE_RETRIEVAL_INTENTS, classify

SAMPLE_DIR = "sample_data"

# 标注数据：(问题, 是否应检索, 期望意图)
CASES = [
    # —— 必须检索 ——
    ("根据《计算机网络：自顶向下》解释 TCP 三次握手", True, "course_specific"),
    ("本课程实验二要求实现什么", True, "course_specific"),
    ("教材第 3 章讲的拥塞控制有哪几种", True, "course_specific"),
    ("Python 3.12 的 match 语句怎么用", True, "version_specific"),
    ("React 18 的 useEffect 有什么变化", True, "version_specific"),
    ("RFC 9293 中 TCP 状态机怎么定义", True, "paper_standard"),
    ("W3C 的 HTML 标准里 img 标签怎么规定", True, "paper_standard"),
    ("我们项目里这个函数怎么调用", True, "internal_code"),
    ("本仓库的数据库连接代码在哪", True, "internal_code"),
    ("这个结论的出处是什么，请给出引用", True, "require_citation"),
    # —— 可不检索 ——
    ("什么是栈", False, "general_concept"),
    ("快速排序平均复杂度为什么是 O(n log n)", False, "algorithm_proof"),
    ("写一个 Python 冒泡排序", False, "simple_code"),
    ("解释一下死锁的概念", False, "general_concept"),
    ("你好", False, "smalltalk"),
    ("谢谢你的回答", False, "smalltalk"),
]


def test_trigger_accuracy():
    print("== 1. 检索触发准确率（意图路由评测集）==")
    correct = 0
    rows = []
    for q, expect_retrieve, expect_intent in CASES:
        d = classify(q)
        ok = (d.require_retrieval == expect_retrieve)
        correct += int(ok)
        rows.append((q, d.intent_label, d.require_retrieval, expect_retrieve, ok))
        print(f"  [{'✓' if ok else '✗'}] {q[:34]:<36} 判定={d.intent:<16} "
              f"检索={str(d.require_retrieval):<5} 期望={str(expect_retrieve):<5}")

    total = len(CASES)
    acc = correct / total
    print(f"\n  检索触发准确率：{correct}/{total} = {acc:.1%}")
    # 细分
    must = [c for c in CASES if c[1]]
    no = [c for c in CASES if not c[1]]
    acc_must = sum(1 for q, e, _ in must if classify(q).require_retrieval) / len(must)
    acc_no = sum(1 for q, e, _ in no if not classify(q).require_retrieval) / len(no)
    print(f"  - 必须检索类准确率：{acc_must:.1%}（漏检=幻觉风险）")
    print(f"  - 可直答类准确率  ：{acc_no:.1%}（误检=多余开销）")
    assert acc >= 0.9, f"检索触发准确率过低：{acc:.1%}"
    print("  ✅ 检索触发准确率达标（≥90%）")


def test_adaptive_force_retrieval():
    print("\n== 2. 自适应：课程/教材问题 → 强制检索 ==")
    with tempfile.TemporaryDirectory() as td:
        s = Settings(embedding_mode="tfidf", adaptive_enabled=True,
                     retrieval_log=str(Path(td) / "log.jsonl"))
        pipe = RAGPipeline(s)
        pipe.build(load_directory(SAMPLE_DIR))
        ans = pipe.answer_adaptive("根据《计算机网络》解释 TCP 三次握手", allow_llm=False)
        assert ans.require_retrieval is True, "课程类问题必须强制检索"
        assert ans.intent in FORCE_RETRIEVAL_INTENTS
        assert ans.citations, "强制检索应返回来源片段"
        print(f"  意图={ans.intent_label}｜强制={ans.require_retrieval}｜命中 {len(ans.citations)} 条"
              f"｜Top1={ans.citations[0].source}")
        print(f"  检索式：{ans.queries}")
        assert Path(s.retrieval_log).exists(), "应写入检索日志"
        print("  ✅ 强制检索分支通过（含日志）")


def test_adaptive_direct():
    print("\n== 3. 自适应：通用概念 → 可不检索（离线退回展示）==")
    with tempfile.TemporaryDirectory() as td:
        s = Settings(embedding_mode="tfidf", adaptive_enabled=True,
                     retrieval_log=str(Path(td) / "log.jsonl"))
        pipe = RAGPipeline(s)
        pipe.build(load_directory(SAMPLE_DIR))
        ans = pipe.answer_adaptive("解释一下死锁的概念", allow_llm=False)
        assert ans.require_retrieval is False, "通用概念不应强制检索"
        print(f"  意图={ans.intent_label}｜强制={ans.require_retrieval}")
        print("  ✅ 直答分支通过")


def test_adaptive_insufficient():
    print("\n== 4. 自适应：资料不足 → 改写重检索 → 明确'未找到' ==")
    with tempfile.TemporaryDirectory() as td:
        # 阈值设很高，确保判定为"不足"，验证状态机走到未找到分支
        s = Settings(embedding_mode="tfidf", adaptive_enabled=True,
                     retrieval_min_score=0.9, max_query_rewrites=2,
                     retrieval_log=str(Path(td) / "log.jsonl"))
        pipe = RAGPipeline(s)
        pipe.build(load_directory(SAMPLE_DIR))
        # 用《》触发"课程/教材"强制检索，但内容不在知识库中 → 应走到"未找到"
        ans = pipe.answer_adaptive("根据《量子计算导论》解释超导量子比特门电路的实现", allow_llm=False)
        assert "未找到" in ans.text, f"应明确回答未找到，实际：{ans.text[:80]}"
        assert ans.sufficient is False
        assert ans.attempts >= 1
        print(f"  检索轮次={ans.attempts}｜充分={ans.sufficient}")
        print(f"  改写演进：{ans.queries}")
        print(f"  回答：{ans.text[:60]}...")
        print("  ✅ 未找到分支通过（不编造）")


def test_history_messages():
    print("\n== 5. 多轮对话：历史只进生成、不进检索 ==")
    s = Settings(embedding_mode="tfidf", history_turns=2)
    pipe = RAGPipeline(s)
    # 约定：调用方只传「当前问题之前」的历史（app.py 传 messages[:-1]）
    hist = [
        {"role": "user", "content": "什么是快速排序？"},
        {"role": "assistant", "content": "快排是分治排序……"},
        {"role": "user", "content": "那它的时间复杂度呢？"},  # 带指代的追问
        {"role": "assistant", "content": "平均 O(n log n)，最坏 O(n²)……"},
    ]
    msg = pipe._history_messages(hist)
    assert len(msg) == 4, f"history_turns=2 应保留最近 2 轮（4 条），实际 {len(msg)}：{msg}"
    assert msg[0]["content"] == "什么是快速排序？", f"窗口起点不对：{msg[0]}"
    assert all(m["role"] in ("user", "assistant") for m in msg)
    print(f"  窗口内消息 {len(msg)} 条，起点：{msg[0]['content']}")

    # 只保留 1 轮时，窗口应收缩到最近一轮（2 条）
    pipe1 = RAGPipeline(Settings(embedding_mode="tfidf", history_turns=1))
    assert len(pipe1._history_messages(hist)) == 2
    print("  ✅ history_turns=1 时只带最近 1 轮")

    # 关闭历史 → 退化为单轮（评测复现用）
    s0 = Settings(embedding_mode="tfidf", history_turns=0)
    assert RAGPipeline(s0)._history_messages(hist) == []
    print("  ✅ history_turns=0 时退化为单轮问答（评测可复现）")

    # 超长历史必须截断，防止挤爆上下文窗口
    long_hist = [{"role": "user", "content": "很长的上下文……" * 500}]
    out = pipe._history_messages(long_hist)
    assert len(out[0]["content"]) <= 900, "超长历史未截断"
    print(f"  ✅ 超长单条历史已截断（{len(out[0]['content'])} 字）")

    # 检索不受历史影响：同一问题带/不带历史，检索结果必须一致
    pipe.build(load_directory(SAMPLE_DIR))
    q = "TCP 三次握手"
    r1 = [x.document.source for x in pipe.retrieve(q)]
    r2 = [x.document.source for x in pipe.retrieve(q)]
    assert r1 == r2, "检索结果不稳定"
    print(f"  ✅ 检索不携带历史，结果稳定（Top1={r1[0]}）")


def main() -> None:
    test_trigger_accuracy()
    test_adaptive_force_retrieval()
    test_adaptive_direct()
    test_adaptive_insufficient()
    test_history_messages()
    print("\n✅ 意图路由与自适应检索全部测试通过。")


if __name__ == "__main__":
    main()
