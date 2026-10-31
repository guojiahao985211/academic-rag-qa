"""基于 RAG 的计算机学科专业问答助手 —— 核心包。

轻量自研 RAG 管线，不依赖 LangChain，核心模块包括：
文档加载、文本切分、可插拔向量化、NumPy 向量检索、OpenAI 兼容大模型客户端、带溯源的问答链。
"""

from .config import Settings, LLM_PRESETS, load_settings, save_settings
from .loader import Document, load_file, load_directory
from .text_splitter import RecursiveCharacterTextSplitter
from .embeddings import EmbeddingModel, TfidfEmbedding, ApiEmbedding
from .vectorstore import NumPyVectorStore
from .llm_client import OpenAICompatClient
from .qa_chain import RAGPipeline
from .kb import KnowledgeBase

__all__ = [
    "Settings", "LLM_PRESETS", "load_settings", "save_settings",
    "Document", "load_file", "load_directory",
    "RecursiveCharacterTextSplitter",
    "EmbeddingModel", "TfidfEmbedding", "ApiEmbedding",
    "NumPyVectorStore",
    "OpenAICompatClient",
    "RAGPipeline",
    "KnowledgeBase",
]

__version__ = "1.0.0"
