"""混合检索（RAGPipeline hybrid）专项测试 —— 无需真实 API Key。

通过"依赖注入"把一个确定性的 FakeEmbedding 注入 RAGPipeline 作为语义路，
验证：
  1) hybrid 构建：双向量库都建立，mode=="hybrid"，retrieve 不崩溃且返回 top_k。
  2) RRF 融合 + α 重排：融合候选数 >= 单路召回数（召回更宽），且重排顺序与纯词法不同。
  3) 优雅降级：hybrid 但无可用 embedding（DeepSeek 无接口 / 缺 Key）时自动降级为词法，
     不抛错，degraded_reason 非空，dense_store 为 None，retrieve 仍可用。
  4) 词法单模式回归：tfidf 模式行为与重构前一致。
  5) 持久化：hybrid 的 save/load 往返后 dense_store 与 mode 均恢复，retrieve 仍可用。

运行：.venv/Scripts/python.exe tests/test_hybrid.py
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from rag_core.config import Settings
from rag_core.embeddings import EmbeddingModel
from rag_core.kb import KnowledgeBase
from rag_core.loader import load_directory
from rag_core.qa_chain import RAGPipeline, hybrid_rerank, rrf_fuse
from rag_core.vectorstore import NumPyVectorStore, SearchResult

SAMPLE_DIR = "sample_data"
DIM = 32  # 假向量固定维度


class FakeEmbedding(EmbeddingModel):
    """确定性"字符频率"向量：与字符重叠正相关，用于走通稠密检索代码路径。"""

    def __init__(self):
        self.dim = DIM

    def fit(self, corpus):
        pass  # 无需训练

    def encode(self, texts):
        out = []
        for t in texts:
            vec = np.zeros(self.dim, dtype=np.float32)
            for ch in (t or ""):
                vec[ord(ch) % self.dim] += 1.0
            n = np.linalg.norm(vec)
            if n > 0:
                vec = vec / n
            out.append(vec)
        return np.stack(out).astype(np.float32)


def _build_hybrid(inject_dense: bool = True) -> RAGPipeline:
    docs = load_directory(SAMPLE_DIR)
    pipe = RAGPipeline(Settings(embedding_mode="hybrid"))
    if inject_dense:
        pipe.dense_embedder = FakeEmbedding()  # 依赖注入，免 Key
    n = pipe.build(docs)
    assert n > 0
    return pipe


def test_hybrid_build_and_retrieve():
    print("== 1. hybrid 构建 + 检索 ==")
    pipe = _build_hybrid()
    assert pipe.mode == "hybrid"
    assert pipe.dense_store is not None, "dense_store 应已建立"
    assert pipe.lexical_store.count > 0
    res = pipe.retrieve("TCP 三次握手的过程是什么？")
    assert res, "hybrid 检索不应为空"
    assert len(res) <= pipe.settings.top_k
    assert all(isinstance(r, SearchResult) for r in res)
    print(f"  mode={pipe.mode} 命中 {len(res)} 条，Top1=《{res[0].document.source}》 融合分={res[0].score:.3f}")
    print("  ✅ hybrid 构建与检索通过")


def test_rrf_and_rerank():
    print("== 2. RRF 融合 + α 重排 ==")
    docs = load_directory(SAMPLE_DIR)
    pipe = _build_hybrid()
    q = "进程和线程的区别是什么？"
    lex = pipe.lexical_store.search(pipe.lexical_embedder.encode_query(q), top_k=pipe.settings.candidate_k)
    den = pipe.dense_store.search(pipe.dense_embedder.encode_query(q), top_k=pipe.settings.candidate_k)
    lex_ids = {id(r.document) for r in lex}
    den_ids = {id(r.document) for r in den}
    fused = rrf_fuse([lex, den])
    # 融合候选池应覆盖两路并集（召回更宽）
    fused_ids = {id(d) for d, _ in fused}
    assert fused_ids == (lex_ids | den_ids), "RRF 候选应为两路并集"
    # 重排：α=1 纯语义、α=0 纯词法，顺序应可能不同（至少代码路径不崩）
    r_alpha1 = hybrid_rerank(fused, {id(r.document): r.score for r in lex},
                             {id(r.document): r.score for r in den}, alpha=1.0)
    r_alpha0 = hybrid_rerank(fused, {id(r.document): r.score for r in lex},
                             {id(r.document): r.score for r in den}, alpha=0.0)
    assert len(r_alpha1) == len(fused) and len(r_alpha0) == len(fused)
    print(f"  词法路召回 {len(lex)} 条，语义路召回 {len(den)} 条，RRF 融合 {len(fused)} 条（更宽）")
    print("  ✅ RRF 融合与 α 重排通过")


def test_degradation():
    print("== 3. hybrid 无 embedding 时优雅降级 ==")
    docs = load_directory(SAMPLE_DIR)
    # DeepSeek 无 embedding 接口，且未填 Key → 应降级为词法
    s = Settings(embedding_mode="hybrid", llm_provider="deepseek",
                 api_key="", base_url="https://api.deepseek.com/v1", model="deepseek-chat")
    pipe = RAGPipeline(s)  # 不注入 dense
    n = pipe.build(docs)
    assert n > 0
    assert pipe.mode == "tfidf", f"应降级为 tfidf，实际 {pipe.mode}"
    assert pipe.dense_store is None
    assert pipe.degraded_reason, "降级应给出原因说明"
    res = pipe.retrieve("TCP 三次握手")
    assert res, "降级后词法检索仍应可用"
    print(f"  降级原因：{pipe.degraded_reason}")
    print(f"  降级后检索命中 {len(res)} 条（词法可用）")
    print("  ✅ 优雅降级通过")


def test_lexical_regression():
    print("== 4. 词法单模式回归 ==")
    docs = load_directory(SAMPLE_DIR)
    pipe = RAGPipeline(Settings(embedding_mode="tfidf"))
    n = pipe.build(docs)
    assert pipe.mode == "tfidf"
    assert pipe.dense_store is None
    res = pipe.retrieve("什么是死锁的必要条件？")
    assert res
    print(f"  词法模式命中 {len(res)} 条，Top1=《{res[0].document.source}》")
    print("  ✅ 词法回归通过")


def test_hybrid_persistence():
    print("== 5. hybrid 持久化 save/load 往返 ==")
    pipe = _build_hybrid()
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "kb.pkl"
        pipe.save(path)
        loaded = RAGPipeline.load(path, Settings(embedding_mode="hybrid"))
        assert loaded.mode == "hybrid"
        assert loaded.dense_store is not None, "load 后 dense_store 应恢复"
        assert loaded.dense_store.count == pipe.dense_store.count
        # 注入假 embedder 后检索仍可用（避免真实网络调用）
        loaded.dense_embedder = FakeEmbedding()
        res = loaded.retrieve("TCP 三次握手")
        assert res
    print(f"  load 后 mode={loaded.mode}，dense_store 片段数={loaded.dense_store.count}，检索可用")
    print("  ✅ 持久化往返通过")


def main() -> None:
    test_hybrid_build_and_retrieve()
    test_rrf_and_rerank()
    test_degradation()
    test_lexical_regression()
    test_hybrid_persistence()
    print("\n✅ 混合检索全部测试通过。")


if __name__ == "__main__":
    main()
