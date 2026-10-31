"""问答链（RAG 核心编排）：意图路由 + 检索 + 生成 + 溯源。

设计要点：
- **意图路由**：先用规则判断"何时必须检索"（课程/教材、版本/API、论文/RFC、内部代码、要出处 →
  强制检索；通用概念、算法推导、简单代码 → 可直答），硬路由在代码中完成，不只依赖提示词。
- **检索能力**：三档模式（tfidf 离线词法 / api 语义稠密 / hybrid 双路 RRF 融合 + α 重排）。
- **自适应状态机**：判断 → 改写查询检索 → 充分性判定 → 最多改写再检索 N 次 → 仍不足则明确"未找到"，不编造。
- **可溯源**：检索结果与最终答案均带来源、章节、学科、资料性质，便于判断可信度。
- 未配置语义向量时 hybrid 自动降级为词法；无 API Key 时提供离线检索预览。
"""
from __future__ import annotations

import json
import pickle
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Iterator, List, Optional, Sequence, Tuple

import numpy as np

from .config import Settings, dense_embedding_ready
from .embeddings import ApiEmbedding, EmbeddingModel, TfidfEmbedding
from .loader import Document, chunk_documents
from .cleaner import deduplicate_chunks
from .llm_client import OpenAICompatClient
from .metadata import enrich_chunks, match_filters
from .router import classify
from .vectorstore import NumPyVectorStore, SearchResult

# —— 带上下文（已检索）时的系统提示词 ——
SYSTEM_PROMPT = (
    "你是计算机学科 RAG 问答助手。你的知识库包括教材、课件、实验指导、论文、RFC、官方文档和代码库。\n\n"
    "检索决策规则：\n"
    "1. 以下情况必须先调用 search_cs_knowledge：\n"
    "   - 问题涉及指定教材、课程、讲义、实验、考试范围、内部题库；\n"
    "   - 问题涉及特定版本的语言、框架、库、工具、API；\n"
    "   - 问题涉及论文、标准、RFC、官方文档；\n"
    "   - 问题涉及内部代码库、项目实现；\n"
    "   - 你不确定、可能过时，或用户要求给出处。\n"
    "2. 以下情况可直接回答：通用计算机概念、基础算法、数学推导、简单代码；"
    "但若用户要求「根据资料/教材/文档」，仍必须检索。\n"
    "3. 检索前改写查询，加入学科、课程、章节、版本、语言等关键词。\n"
    "4. 检索不足时最多改写再检索 2 次；仍不足则回答「知识库中未找到」，不编造。\n"
    "5. 回答时：给出来源；代码标明语言和版本；算法给出复杂度、边界条件和常见误区；"
    "区分「知识库内容」和「模型补充」。\n\n"
    "输出格式（按适用项）：定义 → 原理 → 步骤 → 代码示例 → 复杂度 → 常见误区 → 来源。\n"
    "关键结论后用【来源：文件名】标注，只依据【参考资料】作答，资料未涵盖的内容不要臆造。"
)

# —— 无需检索、直接作答（通用问题）时的系统提示词 ——
SYSTEM_PROMPT_DIRECT = (
    "你是计算机学科问答助手。当前问题属于通用计算机知识（概念/基础算法推导/简单代码），"
    "已判定无需检索知识库，请直接作答。\n"
    "要求：1) 先给结论再展开；2) 代码标明语言与版本假设；3) 算法给出复杂度、边界条件与常见误区；"
    "4) 明确说明「本答案来自模型通用知识，未引用课程资料」；5) 不确定时说明不确定，不编造。"
)

_RRF_K = 60

_STOP_WORDS = [
    "什么是", "为什么", "怎么", "如何", "请", "解释一下", "解释", "介绍一下", "说明", "一下",
    "吗", "呢", "要求", "什么", "哪些", "是否", "请问", "帮我", "我想问", "的", "了", "和", "与",
]


@dataclass
class Citation:
    source: str
    score: float
    snippet: str
    chapter: str = ""
    subject: str = ""
    source_type: str = ""
    # —— 可信度标注（知识卡 / 审核状态 / 许可证 / 原始出处链接）——
    is_card: bool = False
    reviewed: bool = False
    license: str = ""
    license_ok: bool = False
    source_urls: List[str] = field(default_factory=list)
    layer: str = ""


@dataclass
class Answer:
    text: str
    citations: List[Citation] = field(default_factory=list)
    context_used: bool = True   # False 表示未用知识库（直答/离线预览/未找到）
    # —— 路由与状态机信息（便于前端展示与评估）——
    intent: str = ""
    intent_label: str = ""
    require_retrieval: bool = True
    route_reason: str = ""
    queries: List[str] = field(default_factory=list)
    attempts: int = 0
    sufficient: bool = True
    escalate: bool = False             # True 表示建议转人工（任课教师/助教）
    academic_integrity: bool = False   # True 表示命中"索要直接答案"，已改为引导式
    blocked: bool = False              # True 表示被输入侧护栏拦截
    prompt_version: str = ""
    # 外部层参考（RFC/官方文档链接）。仅作"供核实的出处"，不参与资料充分性判定。
    external_refs: List[dict] = field(default_factory=list)
    # 本次回答实际走的分支（direct / retrieve_answer / *_llm_down 降级 / blocked ...），
    # 便于前端展示与评估统计；与检索日志中的 branch 一致。
    branch: str = ""


def rrf_fuse(result_lists: Sequence[Sequence[SearchResult]], k: int = _RRF_K) -> List[Tuple[Document, float]]:
    """Reciprocal Rank Fusion：按各路召回的"名次"融合，与具体相似度分数尺度无关。"""
    scores: dict = {}
    docs: dict = {}
    for results in result_lists:
        for rank, r in enumerate(results, 1):
            key = id(r.document)
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
            docs[key] = r.document
    ordered = sorted(scores.items(), key=lambda kv: -kv[1])
    return [(docs[key], rrf) for key, rrf in ordered]


def hybrid_rerank(fused, lex_scores, dense_scores, alpha) -> List[SearchResult]:
    """二阶段重排：在 RRF 候选池上，用 α·语义分 + (1-α)·词法分 重新打分排序。"""
    alpha = max(0.0, min(1.0, float(alpha)))
    scored = []
    for doc, _rrf in fused:
        key = id(doc)
        ls = float(lex_scores.get(key, 0.0))
        ds = float(dense_scores.get(key, 0.0))
        scored.append((doc, alpha * ds + (1.0 - alpha) * ls))
    scored.sort(key=lambda x: -x[1])
    return [SearchResult(document=d, score=s) for d, s in scored]


def _core_terms(question: str) -> str:
    """去掉疑问词与标点，保留技术名词，用于查询改写。"""
    t = question or ""
    for w in _STOP_WORDS:
        t = t.replace(w, " ")
    t = re.sub(r"[，。！？、；：（）【】《》\"'`\s]+", " ", t)
    return t.strip()


# 索引格式版本：凡改动分词 / TF-IDF / 清洗 / 元数据逻辑，必须递增此号。
# 否则旧索引会被静默加载，得到与当前代码不一致的（通常更差的）检索分数。
INDEX_SCHEMA_VERSION = "1.3"   # 1.3：修复词表顺序随进程随机化导致的索引不可复现问题


class RAGPipeline:
    def __init__(self, settings: Settings, dense_embedder: Optional[EmbeddingModel] = None):
        self.settings = settings
        self.lexical_embedder: EmbeddingModel = TfidfEmbedding()
        self.dense_embedder: Optional[EmbeddingModel] = dense_embedder
        self.lexical_store = NumPyVectorStore()
        self.dense_store: Optional[NumPyVectorStore] = None
        self._lexical_corpus: List[str] = []
        self.mode: str = settings.embedding_mode
        self.degraded_reason: str = ""
        self.dense_used: bool = False
        self.index_stale: bool = False       # 磁盘索引与当前代码/配置是否不匹配
        self.index_stale_reason: str = ""

    def _settings_signature(self) -> str:
        """影响索引内容的配置指纹：切分参数与检索模式变了，索引就必须重建。"""
        s = self.settings
        return f"{s.chunk_size}/{s.chunk_overlap}/{s.embedding_mode}"

    # ------------------------------------------------------------------
    @property
    def store(self) -> NumPyVectorStore:
        """兼容旧调用（is_built / chunk_count 等）：返回当前主用向量库。"""
        if self.mode == "tfidf" or self.dense_store is None:
            return self.lexical_store
        return self.dense_store

    def _dense_capable(self) -> bool:
        if self.dense_embedder is not None:
            return True
        return dense_embedding_ready(self.settings)

    def _resolve_mode(self) -> str:
        requested = self.settings.embedding_mode
        if requested in ("api", "hybrid") and not self._dense_capable():
            if requested == "api":
                raise RuntimeError(
                    "API 语义模式需要有效的 embedding 配置：请选择带 embedding 接口的供应商"
                    "（通义/智谱/OpenAI），并填写 API Key 与 Embedding 模型；"
                    "DeepSeek 与 custom 不提供 embedding 接口。"
                )
            self.degraded_reason = (
                "未检测到可用的 API embedding（缺 Key 或所选供应商无 embedding 接口），"
                "已自动降级为纯词法(TF-IDF)检索；配置好带 embedding 的供应商后重建即可启用混合检索。"
            )
            return "tfidf"
        return requested

    # ------------------------------------------------------------------
    def build(self, documents: List[Document]) -> int:
        """切分 → 清洗去重 → 元数据补全 → 向量化 → 入库（词法必建，语义按需）。"""
        chunks = chunk_documents(
            documents,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        chunks = deduplicate_chunks(chunks)   # 数据清洗：去重 + 过滤过短碎片
        chunks = enrich_chunks(chunks)        # 元数据：学科/资料性质/章节/代码块/公式
        if not chunks:
            return 0

        effective_mode = self._resolve_mode()
        self.mode = effective_mode
        corpus = [c.text for c in chunks]

        self.lexical_embedder.fit(corpus)
        self._lexical_corpus = corpus
        self.lexical_store.add(self.lexical_embedder.encode(corpus), chunks)

        if effective_mode in ("api", "hybrid"):
            if self.dense_embedder is None:
                self.dense_embedder = ApiEmbedding(
                    base_url=self.settings.base_url,
                    api_key=self.settings.api_key,
                    model=self.settings.embedding_api_model,
                )
            self.dense_embedder.fit(corpus)
            self.dense_store = NumPyVectorStore()
            self.dense_store.add(self.dense_embedder.encode(corpus), chunks)
            self.dense_used = True
            # 回填真实向量维度（settings.embedding_dim 供界面与论文记录，避免成为"死配置"）
            try:
                self.settings.embedding_dim = int(getattr(self.dense_embedder, "dim", 0) or 0)
            except Exception:
                pass
        else:
            self.dense_store = None
            self.dense_used = False
            self.settings.embedding_dim = int(getattr(self.lexical_embedder, "dim", 0) or 0)
        return len(chunks)

    # ------------------------------------------------------------------
    def _raw_search(self, query: str, top_k: int) -> List[SearchResult]:
        """按当前模式检索固定数量候选（供工具检索与状态机复用）。"""
        if self.mode == "tfidf" or self.dense_store is None:
            return self.lexical_store.search(
                self.lexical_embedder.encode_query(query), top_k=top_k, threshold=0.0)
        if self.mode == "api":
            return self.dense_store.search(
                self.dense_embedder.encode_query(query), top_k=top_k, threshold=0.0)
        cand = max(top_k, self.settings.candidate_k)
        lex = self.lexical_store.search(
            self.lexical_embedder.encode_query(query), top_k=cand, threshold=0.0)
        den = self.dense_store.search(
            self.dense_embedder.encode_query(query), top_k=cand, threshold=0.0)
        fused = rrf_fuse([lex, den])
        return hybrid_rerank(
            fused,
            {id(r.document): r.score for r in lex},
            {id(r.document): r.score for r in den},
            self.settings.fusion_alpha,
        )[:top_k]

    def retrieve(self, question: str) -> List[SearchResult]:
        results = self._raw_search(question, self.settings.top_k)
        thr = self.settings.score_threshold
        if thr and thr > 0:
            results = [r for r in results if r.score >= thr]
        return results

    # ------------------------------------------------------------------
    # 工具化检索（对应 search_cs_knowledge）
    # ------------------------------------------------------------------
    def _to_tool_item(self, r: SearchResult) -> dict:
        m = r.document.metadata or {}
        return {
            "text": r.document.text,
            "source": r.document.source,
            "chapter": m.get("chapter", ""),
            "subject": m.get("subject") or "",
            "source_type": m.get("source_type") or "",
            "version": m.get("version") or "",
            "has_code": bool(m.get("has_code")),
            "score": round(float(r.score), 4),
            # —— 知识卡与来源合规（供前端展示与"引用可信度"判断）——
            "is_card": bool(m.get("is_card")),
            "reviewed": bool(m.get("reviewed")),
            "license": (m.get("licenses") or ["unknown"])[0],
            "licenses": m.get("licenses") or ["unknown"],
            "license_ok": bool(m.get("license_ok")),
            "source_urls": (m.get("source_urls") or [])[:2],
            "difficulty": m.get("difficulty") or "",
            "layer": m.get("layer") or "",
        }

    def search_cs_knowledge(self, query: str, subject: Optional[str] = None,
                            top_k: Optional[int] = None, filters: Optional[dict] = None) -> List[dict]:
        """查询计算机学科知识库（带元数据过滤），返回片段 + 来源 + 章节 + 版本等。

        filters 可含 course / chapter / version / source_type / subject。
        """
        k = int(top_k or self.settings.top_k)
        pool_k = max(k * 3, self.settings.candidate_k * 2)
        results = self._raw_search(query, pool_k)
        f = dict(filters or {})
        if subject and "subject" not in f:
            f["subject"] = subject
        if self.settings.enable_permission_filter:
            f.setdefault("permission", "public")   # 默认只检索公开授权资料
        if f:
            # 学科等元过滤一律走**软排序**而非硬过滤：
            # 命中过滤的按原序排前，未命中的按原序兜底在后，最后再截 Top-K。
            # 依据 tools/ablation.py 实测：硬过滤使召回 100%→93.8%，
            # 而引用准确率毫无提升（元数据存在缺口，硬过滤只会误伤金标文档）。
            hit = [r for r in results if match_filters(r.document.metadata, f)]
            if hit:
                hit_ids = {id(r) for r in hit}
                results = hit + [r for r in results if id(r) not in hit_ids]
        items = [self._to_tool_item(r) for r in results[:k]]

        # —— 合规关：严格模式下只保留许可证在白名单内的来源 ——
        if self.settings.license_strict:
            items = [i for i in items if i.get("license_ok")]

        # —— 质量关：已人工审核的知识卡加权优先（不改原始分，只调整排序） ——
        if self.settings.prefer_reviewed:
            boost = float(self.settings.reviewed_boost)
            for i in items:
                if i.get("is_card") and i.get("reviewed"):
                    i["score_raw"] = i["score"]
                    i["score"] = round(i["score"] * (1 + boost), 4)
            items.sort(key=lambda i: i["score"], reverse=True)
        return items

    # ------------------------------------------------------------------
    # 自适应检索状态机
    # ------------------------------------------------------------------
    def _judge_sufficient(self, question: str, items: List[dict], client=None) -> bool:
        """判断资料是否足够。默认启发式（最高分阈值）；router_mode="llm" 时用模型判定。"""
        if not items:
            return False
        if self.settings.router_mode == "llm" and client is not None:
            try:
                brief = "\n".join(f"- {i['source']}({i['score']}): {i['text'][:120]}" for i in items[:5])
                messages = [
                    {"role": "system", "content": "判断资料是否足以回答问题，只输出 JSON。"},
                    {"role": "user", "content":
                        f"问题：{question}\n资料：\n{brief}\n"
                        '输出：{"sufficient": true/false, "missing": "...", "new_query": "..."}'},
                ]
                raw = client.chat(messages, stream=False)
                m = re.search(r"\{.*\}", raw, re.S)
                if m:
                    return bool(json.loads(m.group(0)).get("sufficient", False))
            except Exception:
                pass
        # 用**原始分**判定：已审核卡片的加权只用于调整展示排序，
        # 不能变相抬高分数绕过阈值（否则等于偷偷降低"资料充分"门槛，抬高编造风险）。
        best = max(float(i.get("score_raw", i.get("score", 0.0))) for i in items)
        return best >= float(self.settings.retrieval_min_score)

    def _rewrite_query(self, question: str, queries: List[str], decision, attempt: int) -> str:
        """资料不足时改写查询：第 1 次去停用词取核心术语，第 2 次退回学科/教材关键词。"""
        if attempt == 0:
            return _core_terms(question)
        core = _core_terms(question)
        if decision.subject and decision.subject not in queries[-1]:
            return f"{decision.subject} {core}".strip()
        return core

    def _log(self, entry: dict) -> None:
        """记录检索决策日志（便于评估与迭代）。"""
        try:
            p = Path(self.settings.retrieval_log)
            p.parent.mkdir(parents=True, exist_ok=True)
            entry = {"ts": datetime.now().isoformat(timespec="seconds"), **entry}
            with p.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except Exception:
            pass

    def _with_disclaimer(self, text: str) -> str:
        """合规要求：AI 生成内容须标注，提醒核实来源。"""
        if not self.settings.answer_disclaimer:
            return text
        return (text.rstrip() + "\n\n---\n"
                "_🤖 本答案由 AI 基于知识库检索生成，仅供参考；请以教材/官方文档为准并自行核实。_")

    @staticmethod
    def _llm_err_brief(e: Exception) -> str:
        """把 LLM 异常翻译成用户看得懂的一句话（日志里仍保留完整异常）。"""
        msg = str(e)
        low = msg.lower()
        if "503" in msg or "too busy" in low:
            return "服务商繁忙（503），请稍后重试"
        if "429" in msg:
            return "触发限流（429），请稍后重试"
        if "401" in msg:
            return "Key 无效或未授权（401），请检查配置"
        if "Timeout" in type(e).__name__ or "timed out" in low:
            return "网络超时"
        return f"服务异常（{type(e).__name__}）"

    def _degraded_answer(self, items: List[dict], reason: str, meta: dict,
                         question: str, branch: str) -> Answer:
        """LLM 持续不可用时的降级答案：原样给出检索片段与引用，并明确说明原因。

        与"无 Key 离线模式"的区别：Key 已配置但服务商故障，提示是"稍后重试"
        而不是"去配置 Key"。降级必须可见——不能让用户以为这就是归纳答案。
        """
        text = (f"⚠️ 大模型暂时不可用（{reason}），已自动降级为检索片段展示，"
                "稍后重试即可获得基于资料的归纳性答案。\n\n")
        for i, it in enumerate(items, 1):
            text += f"● 来源《{it['source']}》 得分={it['score']}\n{it['text'][:400]}\n\n"
        self._log({**meta, "question": question, "branch": branch, "hits": items})
        return Answer(text=text, citations=self._items_to_citations(items),
                      context_used=True, branch=branch, **meta)

    def _items_to_citations(self, items: List[dict]) -> List[Citation]:
        return [
            Citation(source=i["source"], score=i["score"], snippet=i["text"],
                     chapter=i.get("chapter", ""), subject=i.get("subject", ""),
                     source_type=i.get("source_type", ""),
                     is_card=bool(i.get("is_card")), reviewed=bool(i.get("reviewed")),
                     license=i.get("license", ""), license_ok=bool(i.get("license_ok")),
                     source_urls=list(i.get("source_urls") or []), layer=i.get("layer", ""))
            for i in items
        ]

    def answer_adaptive(self, question: str, allow_llm: Optional[bool] = None,
                        history: Optional[List[dict]] = None) -> Answer:
        """自适应问答：意图路由 →（强制/按需）检索 → 充分性判定 → 最多 N 次改写 → 生成或明确未找到。

        history 只影响生成阶段（消解指代），不影响检索。
        """
        s = self.settings
        decision = classify(question)
        has_llm = bool(s.api_key and s.base_url and s.model)
        use_llm = has_llm if allow_llm is None else allow_llm
        client = None
        if use_llm:
            client = OpenAICompatClient(
                base_url=s.base_url, api_key=s.api_key, model=s.model,
                temperature=s.temperature, max_tokens=s.max_tokens)

        ai_flag = bool(decision.academic_integrity and s.academic_integrity)
        # 学科过滤默认关闭（实测无收益反伤召回），见 Settings.subject_filter 说明
        subj = decision.subject if s.subject_filter else None
        meta = dict(intent=decision.intent, intent_label=decision.intent_label,
                    require_retrieval=decision.require_retrieval, route_reason=decision.reason,
                    queries=[], attempts=0, sufficient=False,
                    academic_integrity=ai_flag, prompt_version=s.prompt_version)

        # —— 输入侧护栏（合规关）：提示注入 / 越权 / 诱导编造，直接拒绝执行 ——
        if decision.blocked and s.guardrail_enabled:
            text = (f"⚠️ 该请求未通过安全检查，不予执行。\n\n- 拦截原因：{decision.block_reason}\n"
                    "- 请提出与课程学习相关的正常问题；如需帮助请联系任课教师或助教。")
            meta.update(escalate=True, sufficient=False, blocked=True)
            self._log({**meta, "question": question, "branch": "blocked", "hits": []})
            return Answer(text=text, citations=[], context_used=False, branch="blocked", **meta)

        # —— 分支 A：通用问题可直答（仅自适应模式且非强制检索）——
        if s.adaptive_enabled and not decision.require_retrieval:
            if not use_llm:
                # 离线无法直答，退回检索展示，并说明原因
                items = self.search_cs_knowledge(question, subject=subj, top_k=s.top_k)
                text = ("（离线模式：该问题判定为通用知识、无需强制检索，但未配置大模型 Key，"
                        "无法直接作答；以下为知识库中最相关的片段供参考）\n\n")
                for i, it in enumerate(items, 1):
                    text += f"● 来源《{it['source']}》 得分={it['score']}\n{it['text'][:300]}\n\n"
                self._log({**meta, "question": question, "branch": "direct_offline", "hits": items})
                return Answer(text=text, citations=self._items_to_citations(items),
                              context_used=True, branch="direct_offline", **meta)
            sys_prompt = SYSTEM_PROMPT_DIRECT
            if ai_flag:
                sys_prompt += ("\n\n【学术诚信】如涉及考试/作业的直接答案，只讲解思路与示例，"
                               "不给出可照抄的答案。")
            try:
                text = client.chat(
                    [{"role": "system", "content": sys_prompt}]
                    + self._history_messages(history)
                    + [{"role": "user", "content": question}], stream=False)
            except Exception as e:
                # LLM 持续不可用（503/429/超时等）：降级为检索片段展示，而非抛 500
                items = self.search_cs_knowledge(question, subject=subj, top_k=s.top_k)
                return self._degraded_answer(items, self._llm_err_brief(e),
                                             meta, question, "direct_llm_down")
            text = self._with_disclaimer(text)
            self._log({**meta, "question": question, "branch": "direct", "hits": [],
                       "answer": text[:500]})
            return Answer(text=text, citations=[], context_used=False, branch="direct", **meta)

        # —— 分支 B：强制检索（或关闭自适应后总是检索）——
        # 检索式候选序列：原句 → 同义扩展式 →（不足时）改写式。
        # 关键：全程保留得分最高的一轮。改写会稀释原词，分数常常不升反降，
        #       若直接采用最后一轮结果，会把本来命中的正确答案丢掉。
        # 首轮用同义扩展式（含术语别名）；原句不再单独检索——实测两者分数相当，
        # 多一轮反而会引入高分噪声片段，挤掉 Top-K 中的金标文档。
        queries = [decision.expanded_query or question]

        # 充分性逐轮判定，任一轮达标即停；最终采用最后一轮结果。
        # （曾尝试"跨轮并集去重后按分取 Top-K"，实测会降低召回：其他轮次的高分噪声
        #   片段会把金标文档挤出 Top-K，故保持按轮推进。）
        items: List[dict] = []
        sufficient = False
        max_r = max(0, int(s.max_query_rewrites))
        for attempt in range(max_r + 1):
            q = queries[-1]
            items = self.search_cs_knowledge(q, subject=subj, top_k=s.top_k)
            # 分层检索：核心层知识卡是**通用概念**卡，不能用来回答版本 API 与内部代码问题
            # （否则「Java 21 虚拟线程」会命中「进程与线程」概念卡，给出看似权威实则不相关的答案）。
            if decision.intent in ("version_specific", "internal_code"):
                items = [i for i in items if not i.get("is_card")]
            sufficient = self._judge_sufficient(question, items, client)
            if sufficient:
                break
            if attempt < max_r:
                nq = self._rewrite_query(question, queries, decision, attempt)
                if not nq or nq in queries:
                    break
                queries.append(nq)

        meta.update(queries=queries, attempts=len(queries), sufficient=sufficient)
        self._log({**meta, "question": question, "branch": "retrieve", "hits": items})

        # —— 外部层：本地不足时给出官方参考链接（只给链接与摘要，不冒充知识库来源）——
        external_refs: List[dict] = []
        if (not sufficient) and s.search_external:
            try:
                from .external_search import search_external
                for _name, _res in search_external(
                        question, limit=3, endpoint=s.official_docs_endpoint).items():
                    external_refs.extend(_res)
            except Exception:
                external_refs = []
            if external_refs:
                self._log({**meta, "question": question, "branch": "external",
                           "refs": [r["url"] for r in external_refs]})

        if not items or not sufficient:
            text = ("知识库中未找到相关内容，无法依据资料作答（已尝试改写检索仍未命中）。"
                    "为避免编造，此处不给出推测性答案。")
            if s.escalate_on_low_confidence:
                text += "\n\n👤 **建议转人工**：请咨询任课教师或助教，或补充相关资料后重建知识库。"
            meta["escalate"] = bool(s.escalate_on_low_confidence)
            return Answer(text=text, citations=self._items_to_citations(items),
                          context_used=False, external_refs=external_refs,
                          branch="not_found", **meta)

        if not use_llm:
            preview = ("（离线检索预览模式：以下为最相关的资料片段；配置大模型 Key 后可生成归纳性答案）\n\n")
            for i, it in enumerate(items, 1):
                preview += f"● 来源《{it['source']}》 得分={it['score']}\n{it['text'][:400]}\n\n"
            return Answer(text=preview, citations=self._items_to_citations(items),
                          context_used=False, branch="retrieve_offline", **meta)

        ctx_text = []
        for i, it in enumerate(items, 1):
            loc = f"｜{it['chapter']}" if it.get("chapter") else ""
            ctx_text.append(f"[资料{i}｜来源：{it['source']}{loc}｜{it.get('subject','')}]\n{it['text']}")
        sys_prompt = SYSTEM_PROMPT
        if ai_flag:
            sys_prompt += (
                "\n\n【学术诚信】本问题疑似索要考试/作业的直接答案。请只讲解思路、关键概念与类比示例，"
                "不要给出可照抄的最终答案，并提醒其独立完成。")
        messages = (
            [{"role": "system", "content": sys_prompt}]
            + self._history_messages(history)
            + [{"role": "user", "content":
                "【参考资料】\n" + "\n\n".join(ctx_text) +
                f"\n\n【问题】{question}\n\n请基于参考资料作答，并在关键结论后标注【来源：文件名】。"}]
        )
        try:
            text = client.chat(messages, stream=False)
        except Exception as e:
            # 检索已成功但生成失败：不浪费已命中的资料，降级展示片段 + 引用
            return self._degraded_answer(items, self._llm_err_brief(e),
                                         meta, question, "retrieve_llm_down")
        text = self._with_disclaimer(text)
        self._log({**meta, "question": question, "branch": "retrieve_answer",
                   "citations": [c["source"] for c in items], "answer": text[:500]})
        return Answer(text=text, citations=self._items_to_citations(items),
                      context_used=True, branch="retrieve_answer", **meta)

    # ------------------------------------------------------------------
    def _history_messages(self, history: Optional[List[dict]],
                         max_turns: Optional[int] = None) -> List[dict]:
        """把历史对话转成 OpenAI 消息列表：只取最近 N 轮，单条超长截断。

        设计取舍：历史**只进入生成阶段**（用于"那它的复杂度呢？"这类指代消解），
        不进入检索阶段——已有实验（跨轮并集）证明引入额外上下文会挤出金标文档。
        """
        if not history:
            return []
        turns = int(self.settings.history_turns if max_turns is None else max_turns)
        if turns <= 0:
            return []
        recent = [m for m in history
                  if m.get("role") in ("user", "assistant") and m.get("content")]
        recent = recent[-(2 * turns):]
        out: List[dict] = []
        for m in recent:
            content = str(m["content"])
            if len(content) > 800:  # 防止历史挤爆上下文窗口
                content = content[:800] + " …（历史内容已截断）"
            out.append({"role": m["role"], "content": content})
        return out

    def _build_messages(self, question: str, contexts: List[SearchResult],
                        history: Optional[List[dict]] = None) -> List[dict]:
        ctx_text = []
        for i, r in enumerate(contexts, 1):
            ch = (r.document.metadata or {}).get("chapter", "")
            loc = f"｜{ch}" if ch else ""
            ctx_text.append(f"[资料{i}｜来源：{r.document.source}{loc}]\n{r.document.text}")
        user = (
            "【参考资料】\n" + "\n\n".join(ctx_text) +
            f"\n\n【问题】{question}\n\n请基于参考资料作答，并在关键结论后标注【来源：文件名】。"
        )
        return (
            [{"role": "system", "content": SYSTEM_PROMPT}]
            + self._history_messages(history)
            + [{"role": "user", "content": user}]
        )

    def answer(self, question: str, history: Optional[List[dict]] = None) -> Answer:
        """完整 RAG 问答（总是检索，需配置大模型 API Key）。"""
        results = self.retrieve(question)
        citations = [
            Citation(source=r.document.source, score=r.score, snippet=r.document.text,
                     chapter=(r.document.metadata or {}).get("chapter", ""),
                     subject=(r.document.metadata or {}).get("subject", ""),
                     source_type=(r.document.metadata or {}).get("source_type", ""))
            for r in results
        ]
        if not results:
            return Answer(text="知识库中未检索到相关内容，请先上传相关资料或调整问题。",
                          citations=[], context_used=True)
        client = OpenAICompatClient(
            base_url=self.settings.base_url, api_key=self.settings.api_key,
            model=self.settings.model, temperature=self.settings.temperature,
            max_tokens=self.settings.max_tokens,
        )
        try:
            text = client.chat(self._build_messages(question, results, history),
                               stream=False)
        except Exception as e:
            # 旧版完整 RAG 路径同样需要降级：给出片段与引用，并说明原因
            text = (f"⚠️ 大模型暂时不可用（{self._llm_err_brief(e)}），"
                    "已自动降级为检索片段展示，稍后重试即可获得基于资料的归纳性答案。\n\n")
            for i, r in enumerate(results, 1):
                text += f"● 来源《{r.document.source}》 得分={r.score:.3f}\n{r.document.text[:400]}\n\n"
        return Answer(text=text, citations=citations, context_used=True)

    def answer_stream(self, question: str, history: Optional[List[dict]] = None) -> Iterator[str]:
        """流式问答（逐字输出）。"""
        results = self.retrieve(question)
        client = OpenAICompatClient(
            base_url=self.settings.base_url, api_key=self.settings.api_key,
            model=self.settings.model, temperature=self.settings.temperature,
            max_tokens=self.settings.max_tokens,
        )
        try:
            yield from client.chat(self._build_messages(question, results, history), stream=True)
        except Exception as e:
            # 流式启动/中断失败：已无法回退半截答案，改为输出降级片段
            yield (f"⚠️ 大模型暂时不可用（{self._llm_err_brief(e)}），"
                   "已自动降级为检索片段展示，稍后重试即可获得基于资料的归纳性答案。\n\n")
            for i, r in enumerate(results, 1):
                yield f"● 来源《{r.document.source}》 得分={r.score:.3f}\n{r.document.text[:400]}\n\n"

    def offline_preview(self, question: str) -> Answer:
        """离线检索预览：不调用大模型，仅返回最相关片段。"""
        items = self.search_cs_knowledge(question, top_k=self.settings.top_k)
        if not items:
            return Answer(text="（离线预览）未检索到相关内容。", citations=[], context_used=False)
        preview = "（离线检索预览模式：以下为与问题最相关的资料片段，配置大模型 Key 后可生成归纳性答案）\n\n"
        for i, it in enumerate(items, 1):
            preview += f"● 来源《{it['source']}》 得分={it['score']}\n{it['text'][:400]}\n\n"
        return Answer(text=preview, citations=self._items_to_citations(items), context_used=False)

    # ------------------------------------------------------------------
    def save(self, path) -> None:
        state = {
            "settings": self.settings.to_dict(),
            "schema_version": INDEX_SCHEMA_VERSION,
            "settings_sig": self._settings_signature(),
            "mode": self.mode,
            "degraded_reason": self.degraded_reason,
            "lexical_corpus": self._lexical_corpus,
            "lexical_embedder": (self.lexical_embedder.get_state()
                                 if isinstance(self.lexical_embedder, TfidfEmbedding) else None),
            "lexical_store": self.lexical_store.get_state(),
            "dense_store": self.dense_store.get_state() if self.dense_store is not None else None,
            "embedder_type": type(self.lexical_embedder).__name__
            + "|" + (type(self.dense_embedder).__name__ if self.dense_embedder is not None else "None"),
        }
        with open(path, "wb") as f:
            pickle.dump(state, f, protocol=4)

    @classmethod
    def load(cls, path, settings: Optional[Settings] = None) -> "RAGPipeline":
        with open(path, "rb") as f:
            state = pickle.load(f)
        s = settings or Settings.from_dict(state.get("settings", {}))
        pipe = cls(s)
        pipe.lexical_store = NumPyVectorStore.from_state(state["lexical_store"])
        pipe._lexical_corpus = state.get("lexical_corpus", [])
        # 优先直接恢复训练好的词表/IDF；只有旧索引没有该状态时才重新 fit
        emb_state = state.get("lexical_embedder")
        if emb_state:
            pipe.lexical_embedder = TfidfEmbedding.from_state(emb_state)
        elif pipe._lexical_corpus:
            pipe.lexical_embedder = TfidfEmbedding()
            pipe.lexical_embedder.fit(pipe._lexical_corpus)
        dense_state = state.get("dense_store")
        if dense_state is not None:
            pipe.dense_store = NumPyVectorStore.from_state(dense_state)
            pipe.dense_embedder = ApiEmbedding(
                base_url=s.base_url, api_key=s.api_key, model=s.embedding_api_model)
            pipe.dense_used = True
        else:
            pipe.dense_store = None
            pipe.dense_embedder = None
            pipe.dense_used = False
        pipe.mode = state.get("mode", s.embedding_mode)
        pipe.degraded_reason = state.get("degraded_reason", "")

        # —— 索引新鲜度校验：旧格式 / 切分参数变动 → 标记陈旧，交由上层重建 ——
        saved_ver = state.get("schema_version")
        saved_sig = state.get("settings_sig")
        if saved_ver != INDEX_SCHEMA_VERSION:
            # 无版本号 = 更早版本生成的索引，同样按陈旧处理
            pipe.index_stale = True
            pipe.index_stale_reason = (
                f"索引为旧格式（{saved_ver or '无版本号'} → 当前 {INDEX_SCHEMA_VERSION}）："
                "分词或清洗逻辑已变更，旧索引会给出偏低的检索分数，已自动重建。")
        elif saved_sig is not None and saved_sig != pipe._settings_signature():
            pipe.index_stale = True
            pipe.index_stale_reason = (
                f"索引构建参数与当前配置不一致（{saved_sig} → 当前 {pipe._settings_signature()}），已自动重建。")
        return pipe
