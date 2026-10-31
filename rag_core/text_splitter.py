"""递归字符切分器：按语义优先级逐级切分，尽量不打断完整句子/段落。

参考 LangChain 的 RecursiveCharacterTextSplitter 思路，但零依赖实现，
便于在论文中说明"为什么这样切分"以及自行可控。
"""
from __future__ import annotations

import re
from typing import List


class RecursiveCharacterTextSplitter:
    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 80,
        separators: List[str] | None = None,
    ):
        self.chunk_size = max(50, chunk_size)
        self.chunk_overlap = min(max(0, chunk_overlap), self.chunk_size - 1)
        # 中文友好的分隔符优先级：段落 > 换行 > 句号/问号/感叹号 > 逗号 > 空格 > 字符
        self.separators = separators or [
            "\n\n", "\n", "。", "！", "？", "；", "，", "、", " ",
            "",  # 兜底：逐字符切
        ]

    def split_text(self, text: str) -> List[str]:
        text = text or ""
        return self._split(text, self.separators)

    def _split(self, text: str, separators: List[str]) -> List[str]:
        # 到达最后一级（空分隔符）做硬截断
        if len(separators) == 1:
            sep = separators[0]
            if sep == "":
                return self._hard_split(text)
            parts = text.split(sep)
            return self._merge_small(parts, sep)

        sep = separators[0]
        rest = separators[1:]
        if sep == "":
            return self._split(text, rest)
        # 用当前分隔符切，再对过长的块递归下一级
        raw_parts = re.split(re.escape(sep), text)
        result: List[str] = []
        for part in raw_parts:
            if not part:
                continue
            if len(part) > self.chunk_size:
                result.extend(self._split(part, rest))
            else:
                result.append(part)
        return self._merge_small(result, sep)

    def _merge_small(self, parts: List[str], sep: str) -> List[str]:
        """把过小的片段按顺序合并到 chunk_size 以内，并保持重叠。"""
        chunks: List[str] = []
        current = ""
        for part in parts:
            candidate = current + (sep if current else "") + part if sep else current + part
            if len(candidate) <= self.chunk_size:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                # 当前片段本身就超长，进入硬切
                if len(part) > self.chunk_size:
                    chunks.extend(self._hard_split(part))
                    current = ""
                else:
                    current = part
        if current:
            chunks.append(current)
        return chunks

    def _hard_split(self, text: str) -> List[str]:
        step = self.chunk_size - self.chunk_overlap
        step = max(1, step)
        out: List[str] = []
        for i in range(0, len(text), step):
            out.append(text[i : i + self.chunk_size])
        return [o for o in out if o.strip()]
