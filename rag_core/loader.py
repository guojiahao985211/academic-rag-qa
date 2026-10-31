"""文档加载：支持 PDF / DOCX / TXT / Markdown，统一为 Document 结构。"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from .text_splitter import RecursiveCharacterTextSplitter
from .cleaner import normalize_text
from .cards import split_front_matter, parse_front_matter, is_card, card_metadata


@dataclass
class Document:
    """一段可检索的文本单元（通常是一篇文档或一个切片）。"""

    text: str
    source: str = ""               # 来源文件名
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        self.text = (self.text or "").strip()


def load_text(path: Path) -> str:
    return Path(path).read_text(encoding="utf-8", errors="ignore")


def load_markdown(path: Path) -> str:
    # Markdown 直接取纯文本即可（标题/列表文本对检索同样有效）
    return load_text(path)


def load_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("未安装 pypdf，请执行 pip install pypdf") from e
    reader = PdfReader(str(path))
    parts = []
    for page in reader.pages:
        try:
            parts.append(page.extract_text() or "")
        except Exception:
            parts.append("")
    return "\n".join(parts)


def load_docx(path: Path) -> str:
    try:
        from docx import Document as DocxDocument
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("未安装 python-docx，请执行 pip install python-docx") from e
    doc = DocxDocument(str(path))
    parts = [p.text for p in doc.paragraphs if p.text]
    # 表格文本也纳入，避免漏掉重点
    for table in doc.tables:
        for row in table.rows:
            cells = [c.text for c in row.cells if c.text]
            if cells:
                parts.append(" ".join(cells))
    return "\n".join(parts)


_EXT_LOADERS = {
    ".txt": load_text,
    ".md": load_markdown,
    ".markdown": load_markdown,
    ".pdf": load_pdf,
    ".docx": load_docx,
}


def load_file(path: str | Path) -> Optional[Document]:
    """加载单个文件，按扩展名分派；不支持的类型返回 None。"""
    p = Path(path)
    if not p.exists():
        return None
    loader = _EXT_LOADERS.get(p.suffix.lower())
    if loader is None:
        return None
    try:
        text = loader(p)
    except Exception as e:
        print(f"[loader] 加载失败 {p.name}: {e}")
        return None
    # 数据清洗：规范化、去 HTML 标签/控制字符/多余空白。
    # ⚠️ 顺序至关重要：必须先拆出 YAML front-matter 再清洗。
    # normalize_text 的 NFKC 归一化会吃掉行首缩进、把全角标点转半角，
    # 若先清洗会破坏 front-matter 的缩进结构（sources 内的 title 会顶格，
    # 被误解析成顶层键并覆盖卡片标题）。front-matter 保持原样，只清洗正文。
    fm, body = split_front_matter(text)
    body = normalize_text(body)
    text = (f"---\n{fm}\n---\n{body}") if fm.strip() else body
    if not text:
        return None
    return Document(text=text, source=p.name, metadata={"path": str(p)})


def load_directory(directory: str | Path, recursive: bool = True) -> List[Document]:
    """加载目录下所有支持的文件。"""
    d = Path(directory)
    if not d.is_dir():
        return []
    docs: List[Document] = []
    iterator = d.rglob("*") if recursive else d.glob("*")
    for p in iterator:
        if p.is_file() and p.suffix.lower() in _EXT_LOADERS:
            doc = load_file(p)
            if doc:
                docs.append(doc)
    return docs


def chunk_documents(
    documents: List[Document],
    chunk_size: int = 500,
    chunk_overlap: int = 80,
) -> List[Document]:
    """把长文档切成可检索的片段，并保留来源信息。"""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    chunks: List[Document] = []
    for doc in documents:
        # 知识卡：整篇作为一个片段，保证「定义/原理/误区/来源」不被切断
        fm, body = split_front_matter(doc.text)
        card_meta = parse_front_matter(fm)
        if is_card(card_meta):
            piece = normalize_text(body)
            if piece:
                chunks.append(Document(
                    text=piece, source=doc.source,
                    metadata={**doc.metadata, **card_metadata(card_meta), "chunk_index": 0},
                ))
            continue
        pieces = splitter.split_text(doc.text)
        for i, piece in enumerate(pieces):
            piece = normalize_text(piece)
            if not piece:
                continue
            chunks.append(
                Document(
                    text=piece,
                    source=doc.source,
                    metadata={**doc.metadata, "chunk_index": i},
                )
            )
    return chunks
