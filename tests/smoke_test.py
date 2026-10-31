"""核心管线冒烟测试（无需外部 API / 大模型 Key）。

验证：文档加载 → 递归切分 → TF-IDF 向量化 → NumPy 余弦检索 → 离线检索预览。
运行：.venv/Scripts/python.exe tests/smoke_test.py
"""
from __future__ import annotations

from rag_core.config import Settings
from rag_core.kb import KnowledgeBase
from rag_core.loader import load_directory, chunk_documents

SAMPLE_DIR = "sample_data"


def main() -> None:
    print("== 1. 加载示例知识库 ==")
    docs = load_directory(SAMPLE_DIR)
    assert docs, "未加载到任何文档"
    print(f"  加载文档数：{len(docs)}，来源：{[d.source for d in docs]}")

    print("== 2. 递归切分 ==")
    chunks = chunk_documents(docs, chunk_size=500, chunk_overlap=80)
    print(f"  切分后得到片段数：{len(chunks)}")
    assert len(chunks) > 10

    print("== 3. 构建 RAG 索引（TF-IDF 离线）==")
    kb = KnowledgeBase(Settings(embedding_mode="tfidf"), data_dir="data")
    n = kb.build_from_all(include_sample=True)
    print(f"  索引片段数：{n}，向量维度：{kb.pipeline.lexical_embedder.dim}")
    assert n == len(chunks)

    print("== 4. 向量检索 ==")
    for q in ["进程和线程的区别是什么？", "TCP 三次握手", "什么是死锁的必要条件？"]:
        res = kb.pipeline.retrieve(q)
        assert res, f"检索失败：{q}"
        top = res[0]
        print(f"  问：{q}")
        print(f"    最相关 → 《{top.document.source}》 相似度={top.score:.3f}")

    print("== 5. 离线检索预览问答 ==")
    ans = kb.pipeline.offline_preview("进程和线程的区别是什么？")
    assert ans.citations
    print(f"  预览答案前 120 字：\n  {ans.text[:120]}...")

    print("\n✅ 全部冒烟测试通过。核心 RAG 管线可离线运行。")


if __name__ == "__main__":
    main()
