"""FastAPI 服务层：把 RAG 问答、检索、工具层封装为 HTTP 接口。

启动：
    uvicorn serve:app --host 0.0.0.0 --port 8000     # 或 python serve.py
交互文档：http://127.0.0.0:8000/docs

设计要点：
  - 知识库实例全局单例 + 互斥锁（构建索引与问答不能并发改同一份内存状态）；
  - `/health` 暴露索引状态与沙箱能力，便于容器健康检查与上线巡检；
  - 鉴权可选：`Settings.api_token` 非空时要求请求头 `Authorization: Bearer <token>`；
  - 所有接口均不抛栈到客户端，异常统一转 500 + 简短 message。
"""
from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
    from fastapi.middleware.cors import CORSMiddleware
    from pydantic import BaseModel, Field
except ImportError as e:  # pragma: no cover
    raise SystemExit(
        "缺少 FastAPI 依赖，请先安装：pip install fastapi uvicorn python-multipart\n"
        f"（原始错误：{e}）") from e

from rag_core.config import Settings, load_settings, provider_has_embedding
from rag_core.kb import KnowledgeBase
from rag_core import diagram, simulator, solver
from rag_core.sandbox import sandbox_info
from rag_core.tools import run_tool

APP_TITLE = "计算机学科 RAG 问答助手 · 服务层"
APP_VERSION = "1.4.0"

# ---------------------------------------------------------------------------
# 单例知识库（构建/问答共享同一份索引；写操作加锁）
# ---------------------------------------------------------------------------
_kb: Optional[KnowledgeBase] = None
_lock = threading.RLock()


def get_kb() -> KnowledgeBase:
    global _kb
    with _lock:
        if _kb is None:
            settings = load_settings()
            kb = KnowledgeBase(settings)
            kb.load_index()
            _kb = kb
        return _kb


def _settings() -> Settings:
    return get_kb().settings


# ---------------------------------------------------------------------------
# 鉴权（可选）
# ---------------------------------------------------------------------------
def require_auth(authorization: Optional[str] = Header(None)) -> None:
    token = (_settings().api_token or os.getenv("RAG_API_TOKEN", "")).strip()
    if not token:
        return  # 未配置 token → 不鉴权（本地演示）
    scheme, _, value = (authorization or "").partition(" ")
    if scheme.lower() != "bearer" or value.strip() != token:
        raise HTTPException(status_code=401, detail="缺少或错误的 Bearer Token")


# ---------------------------------------------------------------------------
# 请求 / 响应模型
# ---------------------------------------------------------------------------
class HistoryItem(BaseModel):
    role: str = Field(..., description="user 或 assistant")
    content: str = ""


class AskRequest(BaseModel):
    question: str = Field(..., description="问题")
    history: List[HistoryItem] = Field(default_factory=list, description="历史对话（只影响生成，不影响检索）")
    adaptive: Optional[bool] = Field(None, description="是否走自适应路由；None 表示跟随配置")
    use_tools: Optional[bool] = Field(None, description="是否启用工具层；None 表示跟随配置")


class SearchRequest(BaseModel):
    query: str
    top_k: Optional[int] = None


class SimulateRequest(BaseModel):
    kind: str = Field(..., description="quicksort|mergesort|dijkstra|bfs_dfs|avl|huffman")
    params: Dict[str, Any] = Field(default_factory=dict)


class DrawRequest(BaseModel):
    kind: str = Field(..., description="tree|graph")
    params: Dict[str, Any] = Field(default_factory=dict, description="tree: {keys:[...]}；graph: {graph:{...}}")


class SolveRequest(BaseModel):
    question: str = Field("", description="题目；提供 code 时可留空（直接执行给定代码）")
    code: Optional[str] = Field(None, description="可选：直接执行给定代码（调试/评测用）")
    sandbox: Optional[str] = Field(None, description="thread|docker|auto，None 表示跟随配置")


class RebuildResponse(BaseModel):
    chunks: int
    sources: int
    mode: str
    notice: str = ""


# ---------------------------------------------------------------------------
# 序列化辅助
# ---------------------------------------------------------------------------
def _citation_dict(c) -> Dict[str, Any]:
    return {
        "source": c.source, "score": round(float(c.score), 4),
        "snippet": c.snippet, "chapter": c.chapter, "subject": c.subject,
        "source_type": c.source_type, "is_card": c.is_card,
        "reviewed": c.reviewed, "license": c.license,
        "license_ok": c.license_ok, "source_urls": list(c.source_urls or []),
        "layer": c.layer,
    }


def _answer_dict(ans, tool: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    return {
        "text": ans.text,
        "citations": [_citation_dict(c) for c in ans.citations],
        "context_used": ans.context_used,
        "intent": ans.intent, "intent_label": ans.intent_label,
        "require_retrieval": ans.require_retrieval, "route_reason": ans.route_reason,
        "queries": list(ans.queries or []), "attempts": ans.attempts,
        "sufficient": ans.sufficient, "escalate": ans.escalate,
        "academic_integrity": ans.academic_integrity, "blocked": ans.blocked,
        "prompt_version": ans.prompt_version,
        "external_refs": list(ans.external_refs or []),
        "branch": getattr(ans, "branch", ""),
        "tool": tool,
    }


# ---------------------------------------------------------------------------
# 应用
# ---------------------------------------------------------------------------
def create_app() -> FastAPI:
    s = _settings()
    app = FastAPI(title=APP_TITLE, version=APP_VERSION,
                  description="RAG 检索问答 + 工具层（计算/作图/算法演示）的 REST 封装")

    origins = [o.strip() for o in (s.api_cors_origins or "*").split(",") if o.strip()]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins or ["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health", tags=["运维"])
    def health() -> Dict[str, Any]:
        """健康检查 + 索引与沙箱能力快照（供容器 healthcheck 与上线巡检使用）。"""
        kb = get_kb()
        sb = sandbox_info()
        return {
            "status": "ok",
            "index_built": kb.pipeline is not None,
            "chunks": kb.chunk_count,
            "sources": len(kb.list_sources()),
            "index_notice": kb.index_notice or "",
            "llm_configured": bool(kb.settings.api_key and kb.settings.base_url),
            "embedding_mode": kb.settings.embedding_mode,
            "embedding_ready": provider_has_embedding(kb.settings.llm_provider),
            "sandbox": sb,
            "sandbox_backend": kb.settings.sandbox_backend,
        }

    @app.get("/config", tags=["运维"])
    def config(_: None = Depends(require_auth)) -> Dict[str, Any]:
        """当前生效配置（API Key 脱敏）。"""
        d = _settings().to_dict()
        if d.get("api_key"):
            d["api_key"] = "***已配置***"
        if d.get("api_token"):
            d["api_token"] = "***已配置***"
        return d

    @app.post("/ask", tags=["问答"])
    def ask(req: AskRequest, _: None = Depends(require_auth)) -> Dict[str, Any]:
        kb = get_kb()
        history = [{"role": h.role, "content": h.content} for h in req.history]
        tool = None
        if (req.use_tools if req.use_tools is not None else kb.settings.enable_tools):
            try:
                tool = run_tool(req.question, kb=kb)
            except Exception:  # noqa: BLE001
                tool = None
        with _lock:
            ans = kb.ask(req.question, stream=False, adaptive=req.adaptive,
                         history=history or None)
        return _answer_dict(ans, tool)

    @app.post("/search", tags=["检索"])
    def search(req: SearchRequest, _: None = Depends(require_auth)) -> Dict[str, Any]:
        kb = get_kb()
        if kb.pipeline is None:
            raise HTTPException(status_code=400, detail="知识库未构建，请先调用 /knowledge/rebuild")
        items = kb.pipeline.search_cs_knowledge(req.query, top_k=req.top_k or kb.settings.top_k)
        return {"query": req.query, "count": len(items), "items": items}

    @app.get("/knowledge/sources", tags=["知识库"])
    def sources(_: None = Depends(require_auth)) -> Dict[str, Any]:
        kb = get_kb()
        return {"count": len(kb.list_sources()), "sources": sorted(kb.list_sources())}

    @app.post("/knowledge/rebuild", tags=["知识库"], response_model=RebuildResponse)
    def rebuild(include_sample: bool = True, _: None = Depends(require_auth)):
        kb = get_kb()
        with _lock:
            n = kb.build_from_all(include_sample=include_sample)
        return RebuildResponse(
            chunks=n, sources=len(kb.list_sources()),
            mode=getattr(kb.pipeline, "mode", "tfidf"),
            notice=kb.index_notice or "")

    @app.post("/knowledge/upload", tags=["知识库"])
    async def upload(file: UploadFile = File(...), _: None = Depends(require_auth)):
        """上传资料到用户层目录（data/uploads/），需再调用 /knowledge/rebuild 生效。"""
        kb = get_kb()
        dest_dir = Path(kb.upload_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / Path(file.filename or "upload.bin").name
        data = await file.read()
        dest.write_bytes(data)
        return {"saved": str(dest), "bytes": len(data),
                "need_rebuild": True}

    @app.post("/tools/simulate", tags=["工具层"])
    def tool_simulate(req: SimulateRequest, _: None = Depends(require_auth)) -> Dict[str, Any]:
        """算法过程模拟（确定性，不依赖大模型与 Key）。"""
        out = simulator.simulate(req.kind, **(req.params or {}))
        if not out:
            raise HTTPException(status_code=400, detail=f"未知的算法类型：{req.kind}")
        return {"kind": req.kind, **out}

    @app.post("/tools/draw", tags=["工具层"])
    def tool_draw(req: DrawRequest, _: None = Depends(require_auth)) -> Dict[str, Any]:
        """作图：生成 Mermaid / Graphviz 并做语法校验，附带 ASCII 兜底图。"""
        p = dict(req.params or {})
        try:
            if req.kind == "tree":
                keys = p.get("keys") or []
                root = p.get("root")
                if root is None:
                    root = simulator.build_bst([int(k) for k in keys]) if keys else None
                if root is None:
                    raise HTTPException(status_code=400, detail="tree 需要提供 keys 或 root")
                out = diagram.draw("tree", root=root)
            elif req.kind == "graph":
                g = p.get("graph") or {}
                if not g:
                    raise HTTPException(status_code=400, detail="graph 需要提供 graph（邻接表）")
                out = diagram.draw("graph", graph=g)
            else:
                raise HTTPException(status_code=400, detail=f"未知的作图类型：{req.kind}")
        except HTTPException:
            raise
        except Exception as e:  # noqa: BLE001
            raise HTTPException(status_code=500, detail=f"作图失败：{e}")
        if not out:
            raise HTTPException(status_code=400, detail="作图输入不足")
        return out

    @app.post("/tools/solve", tags=["工具层"])
    def tool_solve(req: SolveRequest, _: None = Depends(require_auth)) -> Dict[str, Any]:
        """计算题求解：先走确定性模拟器，再（可选）代码生成 + 沙箱执行。"""
        kb = get_kb()
        backend = req.sandbox or kb.settings.sandbox_backend or "thread"
        if req.code:  # 直接执行给定代码（用于沙箱自检与评测）
            from rag_core.sandbox import run_code
            r = run_code(req.code, backend=backend, timeout=kb.settings.sandbox_timeout,
                         image=kb.settings.docker_image, memory=kb.settings.docker_memory,
                         cpus=kb.settings.docker_cpus)
            return {"mode": "直接执行给定代码", "exec": r, "sandbox": backend}
        out = solver.solve(req.question, client=None, sandbox=backend,
                           docker_image=kb.settings.docker_image,
                           timeout=kb.settings.sandbox_timeout,
                           max_retry=kb.settings.sandbox_max_retry)
        return out

    @app.get("/tools/sandbox", tags=["工具层"])
    def tool_sandbox(_: None = Depends(require_auth)) -> Dict[str, Any]:
        """沙箱能力探测：Docker 是否可用、当前后端。"""
        kb = get_kb()
        return {"backend": kb.settings.sandbox_backend, "image": kb.settings.docker_image,
                **sandbox_info()}

    @app.get("/", tags=["运维"])
    def root() -> Dict[str, Any]:
        return {"service": APP_TITLE, "version": APP_VERSION,
                "docs": "/docs", "health": "/health"}

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("RAG_API_PORT", "8000"))
    uvicorn.run(app, host=os.getenv("RAG_API_HOST", "0.0.0.0"), port=port)
