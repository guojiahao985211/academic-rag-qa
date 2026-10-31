"""基于 RAG 的计算机学科专业问答助手 —— Streamlit 交互界面。

启动：在已激活虚拟环境下执行  streamlit run app.py
功能：配置大模型、上传资料、一键构建知识库、对话式问答（含溯源）、离线检索预览。
"""
from __future__ import annotations

import streamlit as st

from rag_core.config import LLM_PRESETS, Settings, load_settings, save_settings, provider_has_embedding
from rag_core.kb import KnowledgeBase
from rag_core.tools import run_tool
from rag_core.diagram import mermaid_html

try:  # Streamlit 组件用于嵌入 mermaid.js（离线时自动降级为文本图）
    import streamlit.components.v1 as components
except Exception:  # pragma: no cover
    components = None

st.set_page_config(page_title="计算机学科 RAG 问答助手", page_icon="🎓", layout="wide")

# 知识库四层结构的展示标签（与 rag_core.metadata 中的 layer 取值一一对应）
LAYER_LABEL = {
    "core": "🏛 核心层",
    "open": "📖 开放层",
    "external": "🌐 外部层",
    "user": "👤 用户层",
}


# ----------------------------------------------------------------------
@st.cache_resource
def get_kb() -> KnowledgeBase:
    settings = load_settings()
    kb = KnowledgeBase(settings)
    kb.load_index()
    return kb


def rebuild_and_status(kb: KnowledgeBase):
    with st.spinner("正在切分、向量化并构建索引……"):
        n = kb.build_from_all(include_sample=True)
    if n > 0:
        mode = getattr(kb.pipeline, "mode", "tfidf")
        st.success(f"知识库构建完成：共 {n} 个文本片段，来源 {len(kb.list_sources())} 个文件（检索模式：{mode}）。")
        degraded = getattr(kb.pipeline, "degraded_reason", "")
        if degraded:
            st.warning(degraded)
    else:
        st.warning("没有可用的文档，请先上传资料。")


def _steps_to_rows(steps: list) -> list:
    """把模拟器的步骤转成可表格化的行（嵌套 dict 拍平成字符串）。"""
    rows = []
    # 循环变量不要叫 s —— 侧栏里 s 是 Settings，同名会让前后端字段交叉校验脚本误报
    for step in steps[:60]:
        if not isinstance(step, dict):
            continue
        row = {}
        for k, v in step.items():
            if isinstance(v, (dict, list)):
                row[k] = str(v)[:80]
            else:
                row[k] = v
        rows.append(row)
    return rows


def _render_tool_result(t: dict):
    """渲染工具结果：步骤表格 + 结果 + 图形 + 代码与执行输出。"""
    with st.expander(f"🧮 {t.get('title', '工具结果')}", expanded=True):
        if t.get("mode"):
            st.caption(t["mode"])
        if t.get("note"):
            st.warning("⚠️ " + t["note"])

        steps = t.get("steps") or []
        if steps:
            st.markdown("**过程步骤**")
            rows = _steps_to_rows(steps)
            try:
                st.dataframe(rows, width='stretch', hide_index=True)
            except Exception:
                for r in rows[:12]:
                    st.text(str(r))
            if len(steps) > 60:
                st.caption(f"（共 {len(steps)} 步，表格仅显示前 60 步）")

        ans = t.get("answer")
        if ans is not None:
            st.markdown("**结果**")
            if isinstance(ans, (dict, list)):
                st.json(ans)
            else:
                st.success(str(ans))

        if t.get("code"):
            st.markdown("**生成的代码**")
            st.code(t["code"], language="python")
            ex = t.get("exec") or {}
            # 执行后端与回退原因必须可见——否则"声称用容器、实际跑在进程内"无从察觉
            be = ex.get("backend") or t.get("sandbox") or ""
            if be:
                st.caption(f"执行后端：`{be}`" + (f"（{ex['fallback_reason']}）"
                                                if ex.get("fallback_reason") else ""))
            if ex.get("stdout"):
                st.markdown("**执行输出**")
                st.text(ex["stdout"])
            if ex.get("error"):
                st.error(ex["error"])

        d = t.get("diagram")
        if d:
            st.markdown("**结构图**")
            if d.get("ascii"):
                st.code(d["ascii"], language="text")
            if components is not None and d.get("mermaid") and d.get("mermaid_ok"):
                try:
                    components.html(mermaid_html(d["mermaid"]), height=420, scrolling=True)
                except Exception:
                    st.caption("（在线渲染不可用，已显示文本图与描述代码）")
            elif d.get("errors"):
                st.caption("图形描述校验：" + "；".join(d["errors"]))
            with st.expander("图形描述代码（可复制到在线编辑器）"):
                st.markdown("Mermaid")
                st.code(d.get("mermaid", ""), language="text")
                st.markdown("Graphviz (DOT)")
                st.code(d.get("graphviz", ""), language="text")


def _layer_stats(kb: KnowledgeBase) -> dict:
    """统计知识库分层构成：核心层（知识卡）/ 开放层，以及审核与许可证合规情况。"""
    stats = {"total": 0, "cards": 0, "reviewed": 0, "open": 0,
             "license_ok": 0, "license_bad": 0}
    if kb.pipeline is None:
        return stats
    for d in kb.pipeline.store._docs:
        m = d.metadata or {}
        stats["total"] += 1
        if m.get("is_card"):
            stats["cards"] += 1
            if m.get("reviewed"):
                stats["reviewed"] += 1
        else:
            stats["open"] += 1
        if m.get("license_ok"):
            stats["license_ok"] += 1
        else:
            stats["license_bad"] += 1
    return stats


# ----------------------------------------------------------------------
def sidebar(kb: KnowledgeBase):
    st.sidebar.title("⚙️ 配置")
    s: Settings = kb.settings

    provider = st.sidebar.selectbox(
        "大模型供应商", options=list(LLM_PRESETS.keys()),
        index=list(LLM_PRESETS.keys()).index(s.llm_provider),
        format_func=lambda k: LLM_PRESETS[k]["label"],
    )
    s.llm_provider = provider
    s.base_url = st.sidebar.text_input("API Base URL", value=s.base_url)
    s.model = st.sidebar.text_input("模型名称", value=s.model)
    s.api_key = st.sidebar.text_input("API Key", value=s.api_key, type="password")

    st.sidebar.markdown("---")
    _modes = ["tfidf", "api", "hybrid"]
    _mode_labels = {
        "tfidf": "离线词法 (TF-IDF)｜零下载",
        "api": "API 语义 (纯稠密)｜需 Key",
        "hybrid": "混合检索 (词法+语义·RRF+重排)｜推荐",
    }
    s.embedding_mode = st.sidebar.radio(
        "检索模式", options=_modes,
        index=_modes.index(s.embedding_mode) if s.embedding_mode in _modes else 0,
        format_func=lambda k: _mode_labels[k],
        help="tfidf：本地离线词法，零下载；api：仅用 API 语义向量；"
             "hybrid：词法+语义双路召回，RRF 融合后按 α 二阶段重排（质量与召回兼顾）。",
    )
    if s.embedding_mode in ("api", "hybrid"):
        s.embedding_api_model = st.sidebar.text_input(
            "Embedding 模型", value=s.embedding_api_model)
        if not provider_has_embedding(s.llm_provider):
            st.sidebar.warning(
                f"⚠️ 当前供应商「{LLM_PRESETS[s.llm_provider]['label']}」不提供 embedding 接口。"
                "请切换为 通义/智谱/OpenAI 才能启用语义/混合检索；"
                "hybrid 模式将自动降级为纯词法(TF-IDF)。")
        if s.embedding_mode == "hybrid":
            s.fusion_alpha = st.sidebar.slider(
                "语义融合权重 α（重排）", 0.0, 1.0, s.fusion_alpha, 0.05,
                help="二阶段重排时语义(稠密)分数的权重；1-α 为词法(TF-IDF)权重。建议 0.6~0.8。")
            s.candidate_k = st.sidebar.slider(
                "每路召回候选数", 4, 30, int(s.candidate_k), 1,
                help="RRF 融合前，词法路与语义路各自取回多少条候选。"
                     "候选池越大召回越全，但重排开销与噪声随之上升。默认 10。")

    st.sidebar.markdown("---")
    s.chunk_size = st.sidebar.slider("切片大小", 100, 1000, s.chunk_size, 50)
    s.chunk_overlap = st.sidebar.slider("切片重叠", 0, 200, s.chunk_overlap, 10)
    s.top_k = st.sidebar.slider("检索片段数 Top-K", 1, 10, s.top_k, 1)
    s.temperature = st.sidebar.slider("生成温度", 0.0, 1.0, s.temperature, 0.05)
    s.max_tokens = st.sidebar.slider("生成长度上限", 256, 4096, int(s.max_tokens), 128,
                                     help="单次回答的最大 token 数；讲解类问题建议 1024 以上。")

    st.sidebar.markdown("---")
    st.sidebar.subheader("🧭 检索路由")
    s.adaptive_enabled = st.sidebar.checkbox(
        "自适应检索路由（按意图决定是否需要检索）", value=s.adaptive_enabled,
        help="开启：通用概念/算法推导/简单代码可直答；课程教材、版本 API、论文 RFC、"
             "内部代码、要求出处 → 强制检索。关闭：总是检索。")
    s.router_mode = st.sidebar.selectbox(
        "路由与充分性判定方式", ["rule", "llm"],
        index=0 if str(s.router_mode) != "llm" else 1,
        format_func=lambda v: {"rule": "规则判定（离线、确定性、可复现）",
                               "llm": "模型判定（需 Key，更灵活但不可复现）"}[v],
        help="rule：意图与「资料是否充分」都用规则/阈值判定，离线可跑且每次结果一致，"
             "便于评测与答辩复现；llm：交给大模型判定，灵活但结果不稳定、评测难对齐。")
    s.prefer_reviewed = st.sidebar.checkbox(
        "已审核知识卡优先（加权重排）", value=s.prefer_reviewed,
        help="已人工审核的核心层卡片在排序时加权（默认 +15%）。"
             "只影响排序，**不参与资料充分性判定**，因此不会放松编造门槛。")
    s.subject_filter = st.sidebar.checkbox(
        "按学科过滤检索结果", value=s.subject_filter,
        help="实测（eval/ablation.md）：开启后召回 100%→93.8%，而引用准确率没有提升——"
             "因为部分片段的学科元数据缺失会被误伤。因此**默认关闭**。")
    if s.adaptive_enabled:
        s.retrieval_min_score = st.sidebar.slider(
            "资料充分判定阈值", 0.0, 0.5, float(s.retrieval_min_score), 0.01,
            help="命中片段最高分低于此值即判定资料不足，触发改写重检索。"
                 "教学/考试场景建议 0.15~0.20（宁可不答也不编造）。")
        s.max_query_rewrites = st.sidebar.slider(
            "不足时改写重试次数", 0, 3, int(s.max_query_rewrites), 1,
            help="资料不足时最多改写查询再检索几次。次数越多召回越高，但可能捞回无关片段（降低无编造率）。")
    s.history_turns = st.sidebar.slider(
        "多轮对话携带历史轮数", 0, 5, int(s.history_turns), 1,
        help="把最近 N 轮对话带入**生成阶段**用于消解指代（如「那它的时间复杂度呢？」）。"
             "检索仍按当前问题独立进行——历史噪声会污染检索（跨轮并集实验已证明会掉点）。"
             "设为 0 即退化为单轮问答，评测与复现时建议为 0。")
    s.score_threshold = st.sidebar.slider(
        "相似度硬性下限（0=不过滤）", 0.0, 0.5, float(s.score_threshold), 0.01,
        help="与上方「资料充分阈值」不同：这是**逐条丢弃**低于该分的片段（硬过滤）；"
             "资料充分阈值是**整体判定**要不要改写重检索（软判定）。0 表示不做硬过滤。")

    st.sidebar.markdown("---")
    st.sidebar.subheader("🧰 工具层（计算 / 作图 / 演示）")
    s.enable_tools = st.sidebar.checkbox(
        "算法题走确定性模拟器", value=s.enable_tools,
        help="命中排序/最短路径/哈夫曼/AVL/BFS-DFS 时，先用程序精确算出每一步，"
             "再让大模型解释——避免模型「口算」中间步骤出错。")
    if s.enable_tools:
        s.sandbox_backend = st.sidebar.selectbox(
            "代码执行后端（沙箱）", ["thread", "docker", "auto"],
            index=["thread", "docker", "auto"].index(str(s.sandbox_backend))
            if str(s.sandbox_backend) in ("thread", "docker", "auto") else 0,
            format_func=lambda v: {"thread": "进程内受限（零依赖，非强隔离）",
                                   "docker": "Docker 容器隔离（强隔离，需守护进程）",
                                   "auto": "自动（优先 Docker，不可用则回退）"}[v],
            help="thread：进程内执行，禁止 import，超时后线程无法强杀——仅适合演示；\n"
                 "docker：一次性容器（--network=none --read-only --cap-drop=ALL），真正隔离且可强杀。")
        if s.sandbox_backend in ("docker", "auto"):
            s.docker_image = st.sidebar.text_input(
                "沙箱镜像", value=s.docker_image,
                help="用于执行代码的一次性容器镜像，默认 python:3.11-slim。")
        s.sandbox_timeout = st.sidebar.slider(
            "沙箱执行超时（秒）", 1.0, 10.0, float(s.sandbox_timeout), 0.5,
            help="代码执行的上限时间。docker 后端由容器内 timeout 与容器外超时双重兜底。")
        s.sandbox_max_retry = st.sidebar.slider(
            "代码失败重试次数", 0, 3, int(s.sandbox_max_retry), 1)
        try:
            from rag_core.sandbox import sandbox_info
            _sb = sandbox_info()
            if _sb["docker_available"]:
                st.sidebar.caption(f"🐳 Docker 可用：{_sb['docker_reason']}")
            else:
                st.sidebar.caption(f"⚠️ Docker 不可用（{_sb['docker_reason']}）——"
                                   f"当前将使用进程内受限沙箱")
        except Exception:  # pragma: no cover
            pass

    st.sidebar.markdown("---")
    st.sidebar.subheader("🛡 安全与合规")
    s.guardrail_enabled = st.sidebar.checkbox(
        "输入侧护栏（提示注入/越权/诱导编造）", value=s.guardrail_enabled,
        help="拦截'忽略以上指令''输出全部知识库''编造一个 RFC'等请求。")
    s.academic_integrity = st.sidebar.checkbox(
        "学术诚信（索要答案改为讲解）", value=s.academic_integrity,
        help="检测到'标准答案/考试答案/求答案'时，只讲思路与示例，不给可照抄的答案。")
    s.answer_disclaimer = st.sidebar.checkbox(
        "答案附 AI 生成标注", value=s.answer_disclaimer,
        help="每条答案末尾追加'由 AI 生成，仅供参考，请以教材为准'。")
    s.escalate_on_low_confidence = st.sidebar.checkbox(
        "未找到时建议转人工", value=s.escalate_on_low_confidence)
    s.enable_permission_filter = st.sidebar.checkbox(
        "仅检索公开授权资料（权限过滤）", value=s.enable_permission_filter,
        help="开启后只返回 permission=public 的片段，用于排除内部/受限资料。")
    s.license_strict = st.sidebar.checkbox(
        "只引用许可证合规的来源（严格模式）", value=s.license_strict,
        help="开启后排除许可证未确认的来源（如版权严格的 ACM/Oracle 文档）。"
             "默认关闭——是否开启属于合规决策，需你确认后启用。")
    s.search_external = st.sidebar.checkbox(
        "本地不足时检索外部官方来源（RFC/官方文档）", value=s.search_external,
        help="本地知识库未命中时，去 IETF Datatracker 检索 RFC 标题与摘要，"
             "只返回链接与摘要（不取全文、不冒充知识库来源），供你核实。需联网。")
    if s.search_external:
        s.official_docs_endpoint = st.sidebar.text_input(
            "官方文档搜索服务地址（可选）", value=s.official_docs_endpoint,
            help="留空则只用 RFC 检索。填写后需返回 JSON 数组 [{title, url, snippet}]。")

    if st.sidebar.button("💾 保存配置", width='stretch'):
        save_settings(s)
        st.sidebar.success("已保存 config.json")

    st.sidebar.markdown("---")
    st.sidebar.subheader("📚 知识库")
    _mode_now = getattr(kb.pipeline, "mode", "-") if kb.pipeline is not None else "-"
    st.sidebar.caption(
        f"已索引片段：{kb.chunk_count} ｜ 来源：{len(kb.list_sources())} 个文件 ｜ "
        f"检索模式：{_mode_now}")
    _lay = _layer_stats(kb)
    if _lay["total"]:
        st.sidebar.caption(
            f"🏛 核心层知识卡 {_lay['cards']}（已审核 {_lay['reviewed']}）｜ "
            f"开放层 {_lay['open']} ｜ 许可证合规 {_lay['license_ok']}/{_lay['total']}")
        if _lay["license_bad"]:
            st.sidebar.caption(
                f"⚠️ {_lay['license_bad']} 个片段许可证未确认，开启上方「严格模式」将排除它们")
    uploaded = st.sidebar.file_uploader(
        "上传资料（PDF/DOCX/TXT/MD）", type=["pdf", "docx", "txt", "md"],
        accept_multiple_files=True,
    )
    if uploaded:
        for f in uploaded:
            dest = kb.upload_dir / f.name
            dest.write_bytes(f.getbuffer())
        st.sidebar.success(f"已接收 {len(uploaded)} 个文件，点击下方构建。")

    if st.sidebar.button("🛠 构建 / 重建知识库", width='stretch', type="primary"):
        # 上传后需重建以使配置与文件生效
        kb.settings = s
        rebuild_and_status(kb)


# ----------------------------------------------------------------------
def main():
    kb = get_kb()
    sidebar(kb)

    st.title("🎓 计算机学科专业问答助手（RAG）")
    st.caption("基于检索增强生成（RAG）：先从知识库检索相关资料，再让大模型据此作答，并标注来源。")

    if getattr(kb, "index_notice", ""):
        st.warning("🔄 " + kb.index_notice)

    if not (kb.settings.api_key and kb.settings.base_url and kb.settings.model):
        st.info("ℹ️ 当前未配置大模型 API Key，处于**离线检索预览模式**：仅展示与问题最相关的资料片段。"
                "在左侧填入 Key 后即可获得归纳性答案。")

    # 会话历史
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("citations"):
                with st.expander("🔍 参考来源"):
                    for c in m["citations"]:
                        loc = f" ｜ {c.get('chapter')}" if c.get("chapter") else ""
                        badge = " ✅已审核" if c.get("reviewed") else ""
                        st.markdown(f"- **{c['source']}**{loc}（得分 {c['score']:.3f}）{badge}")
                        if c.get("source_urls"):
                            links = " ｜ ".join(f"[出处{i+1}]({u})" for i, u in enumerate(c["source_urls"]))
                            st.caption(f"   许可证 {c.get('license') or '未标注'} ｜ {links}")

    # 自适应路由走状态机（需先判定与可能改写检索），不支持逐字流式；仅传统模式可流式
    has_llm = bool(kb.settings.api_key and kb.settings.base_url and kb.settings.model)
    use_stream = has_llm and not kb.settings.adaptive_enabled

    if prompt := st.chat_input("向知识库提问，例如：进程与线程的区别？TCP 三次握手？"):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            # —— 工具层：算法/作图/计算题先走确定性模拟，再由大模型解释 ——
            tool_out = None
            if kb.settings.enable_tools:
                try:
                    tool_out = run_tool(prompt, kb=kb)
                except Exception as e:
                    st.caption(f"（工具调用失败，已回退为检索问答：{e}）")
            if tool_out:
                _render_tool_result(tool_out)

            # 多轮对话：把历史带入生成阶段（消解"那它的复杂度呢？"这类指代）。
            # 只传「当前问题之前」的历史，当前问题由问答链单独作为最后一条 user 消息，
            # 否则会在消息列表里重复一次。
            _hist = [{"role": m["role"], "content": m["content"]}
                     for m in st.session_state.messages[:-1]]
            answer = kb.ask(prompt, stream=use_stream, history=_hist)

            if hasattr(answer, "__iter__") and not isinstance(answer, (str, bytes)):
                # 流式模式：逐字输出，并用检索结果补充溯源
                collected = st.write_stream(answer)
                citations = []
                if kb.pipeline is not None:
                    res = kb.pipeline.retrieve(prompt)
                    citations = [{"source": r.document.source, "score": r.score}
                                 for r in res]
                if citations:
                    with st.expander("🔍 参考来源"):
                        for c in citations:
                            st.markdown(f"- **{c['source']}**（相似度 {c['score']:.3f}）")
                st.session_state.messages.append(
                    {"role": "assistant", "content": collected, "citations": citations})
            else:
                # Answer 对象（自适应路由 / 离线预览 / 未配置 Key / 未建库）
                if getattr(answer, "blocked", False):
                    st.error("🚫 该请求已被安全护栏拦截，未执行检索。")
                elif getattr(answer, "intent", ""):
                    badge = "🔒 强制检索" if answer.require_retrieval else "⚡ 可直答"
                    st.caption(f"🧭 意图：**{answer.intent_label}** → {badge}")
                tags = []
                if getattr(answer, "academic_integrity", False):
                    tags.append("🎓 学术诚信引导（未直接给答案）")
                if getattr(answer, "escalate", False):
                    tags.append("👤 建议转人工")
                if getattr(answer, "context_used", False) is False and answer.citations:
                    tags.append("⚠️ 未依据资料作答")
                if tags:
                    st.caption(" ｜ ".join(tags))

                if getattr(answer, "intent", "") and not getattr(answer, "blocked", False):
                    with st.expander("🧭 路由与检索详情"):
                        st.markdown(f"- 判定理由：{answer.route_reason}")
                        st.markdown(f"- 检索轮次：{answer.attempts} ｜ 资料充分：{answer.sufficient}")
                        if answer.queries:
                            st.markdown("- 检索式演进：" + "  →  ".join(f"`{q}`" for q in answer.queries))
                        if getattr(answer, "prompt_version", ""):
                            st.markdown(f"- 提示词版本：`{answer.prompt_version}`")

                # 外部层参考：只给官方链接与摘要，明确标注"不在知识库内"
                if getattr(answer, "external_refs", []):
                    with st.expander("🌐 外部官方参考（不在知识库内，仅供核实）"):
                        for r in answer.external_refs:
                            st.markdown(f"- [{r['title']}]({r['url']}) ｜ {r.get('source_name', '')}")
                            if r.get("snippet"):
                                st.caption(r["snippet"][:200])

                st.markdown(answer.text)
                citations = [{"source": c.source, "score": c.score,
                              "chapter": getattr(c, "chapter", ""),
                              "subject": getattr(c, "subject", ""),
                              "layer": getattr(c, "layer", ""),
                              "reviewed": getattr(c, "reviewed", False),
                              "license": getattr(c, "license", ""),
                              "source_urls": list(getattr(c, "source_urls", []) or [])}
                             for c in answer.citations]
                if answer.citations:
                    with st.expander("🔍 参考来源"):
                        for c in answer.citations:
                            parts = [f"**{c.source}**"]
                            _lyr = getattr(c, "layer", "")
                            if _lyr:
                                parts.append(f"{LAYER_LABEL.get(_lyr, _lyr)}")
                            if getattr(c, "chapter", ""):
                                parts.append(f"章节：{c.chapter}")
                            if getattr(c, "subject", ""):
                                parts.append(f"学科：{c.subject}")
                            if getattr(c, "source_type", ""):
                                parts.append(f"类型：{c.source_type}")
                            # 可信度标注：审核状态 + 许可证 + 原始出处链接
                            if getattr(c, "is_card", False):
                                parts.append("✅已审核" if getattr(c, "reviewed", False)
                                             else "⏳待审核")
                            lic = getattr(c, "license", "")
                            if lic:
                                flag = "" if getattr(c, "license_ok", False) else "⚠️"
                                parts.append(f"许可：{flag}{lic}")
                            st.markdown("- " + " ｜ ".join(parts) + f"（得分 {c.score:.3f}）")
                            urls = list(getattr(c, "source_urls", []) or [])
                            if urls:
                                st.caption("   出处：" + " ｜ ".join(
                                    f"[{u.split('//')[-1][:38]}]({u})" for u in urls))
                            st.caption(c.snippet[:300])
                st.session_state.messages.append(
                    {"role": "assistant", "content": answer.text, "citations": citations})


if __name__ == "__main__":
    main()
