"""向量检索：基于 NumPy 的稠密向量余弦相似度检索。

小规模知识库（数千片段内）下，NumPy 实现已足够快且零额外依赖；
若日后规模扩大，可平滑替换为 FAISS（接口一致）。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np

from .loader import Document


@dataclass
class SearchResult:
    document: Document
    score: float


class NumPyVectorStore:
    def __init__(self):
        self._matrix: np.ndarray | None = None
        self._docs: List[Document] = []

    @property
    def count(self) -> int:
        return len(self._docs)

    def add(self, embeddings: np.ndarray, documents: List[Document]) -> None:
        embeddings = np.asarray(embeddings, dtype=np.float32)
        if self._matrix is None:
            self._matrix = embeddings
        else:
            self._matrix = np.vstack([self._matrix, embeddings])
        self._docs.extend(documents)

    def search(self, query_vec: np.ndarray, top_k: int = 4, threshold: float = 0.0) -> List[SearchResult]:
        if self._matrix is None or len(self._docs) == 0:
            return []
        q = np.asarray(query_vec, dtype=np.float32)
        n = np.linalg.norm(q)
        if n > 0:
            q = q / n
        # 余弦相似度 = 归一化后的点积
        sims = self._matrix @ q
        # 取 top_k（稳定排序）
        idx = np.argsort(-sims)[:top_k]
        results: List[SearchResult] = []
        for i in idx:
            score = float(sims[i])
            if threshold and score < threshold:
                continue
            results.append(SearchResult(document=self._docs[i], score=score))
        return results

    # —— 持久化 ——
    def get_state(self) -> dict:
        return {
            "matrix": self._matrix if self._matrix is not None else None,
            "docs": [
                {"text": d.text, "source": d.source, "metadata": d.metadata}
                for d in self._docs
            ],
        }

    @classmethod
    def from_state(cls, state: dict) -> "NumPyVectorStore":
        vs = cls()
        if state.get("matrix") is not None:
            vs._matrix = np.asarray(state["matrix"], dtype=np.float32)
        vs._docs = [
            Document(text=d["text"], source=d["source"], metadata=d.get("metadata", {}))
            for d in state.get("docs", [])
        ]
        return vs
