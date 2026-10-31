"""向量化（Embedding）模块：可插拔设计。

- TfidfEmbedding：本地离线 TF-IDF，零模型下载，开箱即用，适合无 Key 演示与基线对比。
  针对中文做了字符 + 二元文法（bigram）分词，避免引入 jieba 等额外依赖。
- ApiEmbedding：调用兼容 OpenAI 协议的 /embeddings 接口，获得更高质量的语义向量。
"""
from __future__ import annotations

import math
import re
from abc import ABC, abstractmethod
from typing import List

import numpy as np


def _tokenize(text: str) -> List[str]:
    """中英文混合分词：
    - 英文/数字按词；
    - 中文按单字 + 相邻字二元文法（bigram），兼顾语义与覆盖率。
    """
    text = (text or "").lower()
    tokens: List[str] = []
    for m in re.findall(r"[a-z0-9]+", text):
        tokens.append(m)
    cn_chars = re.findall(r"[一-鿿]", text)
    tokens.extend(cn_chars)
    for i in range(len(cn_chars) - 1):
        tokens.append(cn_chars[i] + cn_chars[i + 1])
    return tokens


class EmbeddingModel(ABC):
    dim: int = 0

    @abstractmethod
    def fit(self, corpus: List[str]) -> None:
        """在语料上训练/准备（如 TF-IDF 的 IDF）。"""

    @abstractmethod
    def encode(self, texts: List[str]) -> np.ndarray:
        """将一批文本编码为矩阵 (n, dim)。"""

    def encode_query(self, text: str) -> np.ndarray:
        return self.encode([text])[0]


class TfidfEmbedding(EmbeddingModel):
    """基于 TF-IDF 的稀疏→稠密向量，L2 归一化后可用余弦相似度检索。"""

    def __init__(self, min_df: int = 1, max_df_ratio: float = 0.85):
        self.min_df = min_df
        self.max_df_ratio = max_df_ratio
        self.vocab: dict[str, int] = {}
        self.idf: np.ndarray | None = None
        self.dim = 0

    def fit(self, corpus: List[str]) -> None:
        docs_tokens: List[List[str]] = [_tokenize(t) for t in corpus]
        df: dict[str, int] = {}
        for tokens in docs_tokens:
            seen = set(tokens)
            for tok in seen:
                df[tok] = df.get(tok, 0) + 1
        n_docs = max(1, len(corpus))
        # 过滤掉过于罕见或过于常见的词；用独立计数器保证下标连续 0..N-1。
        # 关键：按 token 排序后再编号。集合迭代顺序受 PYTHONHASHSEED 随机化影响，
        # 若不排序，同一语料在不同进程会得到不同的词表列顺序，导致持久化下来的
        # 文档矩阵与查询向量列对不上，检索分数静默变差。
        vocab: dict[str, int] = {}
        idx = 0
        for tok in sorted(df):
            c = df[tok]
            if c >= self.min_df and (c / n_docs) <= self.max_df_ratio:
                vocab[tok] = idx
                idx += 1
        self.vocab = vocab
        self.dim = len(vocab)
        # 平滑 IDF
        idf = np.zeros(self.dim, dtype=np.float32)
        for tok, i in vocab.items():
            idf[i] = math.log((1 + n_docs) / (1 + df[tok])) + 1.0
        self.idf = idf

    def _vectorize(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        if self.dim == 0:
            return vec
        counts: dict[int, int] = {}
        for tok in _tokenize(text):
            idx = self.vocab.get(tok)
            if idx is not None:
                counts[idx] = counts.get(idx, 0) + 1
        for idx, c in counts.items():
            tf = 1.0 + math.log(c)  # 次线性 TF
            vec[idx] = tf * self.idf[idx]
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec

    def encode(self, texts: List[str]) -> np.ndarray:
        if self.idf is None:
            self.fit(texts)
        return np.stack([self._vectorize(t) for t in texts]).astype(np.float32)

    # —— 持久化：直接保存词表与 IDF，避免加载时重新 fit 产生顺序漂移 ——
    def get_state(self) -> dict:
        return {
            "vocab": self.vocab,
            "idf": self.idf,
            "dim": self.dim,
            "min_df": self.min_df,
            "max_df_ratio": self.max_df_ratio,
        }

    @classmethod
    def from_state(cls, state: dict) -> "TfidfEmbedding":
        obj = cls(min_df=state.get("min_df", 1),
                  max_df_ratio=state.get("max_df_ratio", 0.85))
        obj.vocab = dict(state.get("vocab") or {})
        idf = state.get("idf")
        obj.idf = np.asarray(idf, dtype=np.float32) if idf is not None else None
        obj.dim = int(state.get("dim") or len(obj.vocab))
        return obj


class ApiEmbedding(EmbeddingModel):
    """调用 OpenAI 兼容的 embeddings 接口。"""

    def __init__(self, base_url: str, api_key: str, model: str):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.dim = 0

    def _post(self, texts: List[str]) -> List[List[float]]:
        import requests

        url = f"{self.base_url}/embeddings"
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        resp = requests.post(
            url, headers=headers, json={"model": self.model, "input": texts}, timeout=60
        )
        if resp.status_code != 200:
            raise RuntimeError(f"Embedding 接口错误 {resp.status_code}: {resp.text[:300]}")
        data = resp.json()["data"]
        # 兼容返回顺序
        data.sort(key=lambda x: x.get("index", 0))
        return [d["embedding"] for d in data]

    def fit(self, corpus: List[str]) -> None:
        # API 模式无需训练；探测一次维度
        if not self.dim:
            emb = self._post(["探测维度"])[0]
            self.dim = len(emb)

    def encode(self, texts: List[str]) -> np.ndarray:
        out = []
        # 分批避免超长
        batch = 32
        for i in range(0, len(texts), batch):
            out.extend(self._post(texts[i : i + batch]))
        arr = np.array(out, dtype=np.float32)
        # L2 归一化，便于余弦检索
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return (arr / norms).astype(np.float32)
