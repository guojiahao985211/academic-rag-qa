"""知识库管理：组织示例资料与用户上传文件，构建/加载索引，对外提供问答接口。"""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import List, Optional

from .config import Settings, save_settings
from .loader import Document, load_directory, load_file
from .qa_chain import Answer, RAGPipeline

DEFAULT_SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_data"
INDEX_FILENAME = "kb_index.pkl"


class KnowledgeBase:
    def __init__(self, settings: Optional[Settings] = None, data_dir: Optional[str] = None):
        self.settings = settings or Settings()
        self.data_dir = Path(data_dir or self.settings.data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.upload_dir = self.data_dir / "uploads"
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.sample_dir = DEFAULT_SAMPLE_DIR
        self.pipeline: Optional[RAGPipeline] = None
        self._doc_count = 0
        self.index_notice: str = ""   # 索引陈旧/重建等提示，供界面显示

    # ------------------------------------------------------------------
    @property
    def index_path(self) -> Path:
        return self.data_dir / INDEX_FILENAME

    @property
    def is_built(self) -> bool:
        return self.pipeline is not None and self.pipeline.store.count > 0

    @property
    def chunk_count(self) -> int:
        return self.pipeline.store.count if self.pipeline else 0

    # ------------------------------------------------------------------
    def list_sources(self) -> List[str]:
        """当前索引包含的来源文件列表。"""
        if not self.pipeline:
            return []
        seen = []
        for d in self.pipeline.store._docs:
            if d.source not in seen:
                seen.append(d.source)
        return seen

    # ------------------------------------------------------------------
    def build_from_all(self, include_sample: bool = True) -> int:
        """汇总示例资料 + 已上传文件，重建索引。"""
        docs: List[Document] = []
        if include_sample and self.sample_dir.exists():
            docs.extend(load_directory(self.sample_dir))
        if self.upload_dir.exists():
            docs.extend(load_directory(self.upload_dir))
        if not docs:
            return 0
        self.pipeline = RAGPipeline(self.settings)
        n = self.pipeline.build(docs)
        self._doc_count = len(docs)
        self.pipeline.save(self.index_path)
        save_settings(self.settings)
        return n

    def add_files(self, file_paths: List[str]) -> List[str]:
        """把用户文件拷贝到 uploads 并（可选）重建索引。"""
        added = []
        for fp in file_paths:
            doc = load_file(fp)
            if doc is None:
                continue
            dest = self.upload_dir / Path(fp).name
            shutil.copyfile(fp, dest)
            added.append(dest.name)
        return added

    def rebuild(self) -> int:
        return self.build_from_all(include_sample=True)

    def load_index(self, auto_rebuild: bool = True) -> bool:
        """加载磁盘索引；若索引与当前代码/配置不匹配，默认自动重建，避免静默使用陈旧向量。"""
        if not self.index_path.exists():
            return False
        try:
            self.pipeline = RAGPipeline.load(self.index_path, self.settings)
        except Exception as e:
            print(f"[kb] 加载索引失败: {e}")
            return False

        if getattr(self.pipeline, "index_stale", False):
            reason = self.pipeline.index_stale_reason
            self.index_notice = reason
            if auto_rebuild:
                try:
                    n = self.build_from_all(include_sample=True)
                    self.index_notice = reason + f"（重建完成，{n} 个片段）"
                except Exception as e:
                    self.index_notice = reason + f"（自动重建失败：{e}）"
        return True

    # ------------------------------------------------------------------
    def ask(self, question: str, stream: bool = False, adaptive: Optional[bool] = None,
            history: Optional[List[dict]] = None):
        """问答入口。

        - adaptive=True（默认随配置）：走意图路由 + 自适应检索状态机（非流式）。
        - adaptive=False：旧行为，总是检索（有 Key 可流式）。
        - history：上一轮及更早的对话记录 [{"role":"user"/"assistant","content":str}]，
          仅用于**生成阶段**消解指代（"那它的复杂度呢？"）；检索仍按当前问题独立进行，
          避免历史噪声污染检索（见设计文档 4.9 多轮对话的取舍）。
        """
        if self.pipeline is None:
            if not self.load_index():
                return Answer(text="知识库尚未建立，请先在左侧上传资料并点击「构建知识库」。",
                              citations=[], context_used=False)
        has_llm = bool(self.settings.api_key and self.settings.base_url and self.settings.model)
        use_adaptive = self.settings.adaptive_enabled if adaptive is None else adaptive
        if use_adaptive:
            return self.pipeline.answer_adaptive(question, allow_llm=has_llm, history=history)
        if has_llm:
            if stream:
                return self.pipeline.answer_stream(question, history=history)
            return self.pipeline.answer(question, history=history)
        return self.pipeline.offline_preview(question)

    def save_config(self) -> None:
        save_settings(self.settings)
