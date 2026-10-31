"""LangGraph Agent 层：在自研 RAG 之上叠加 Agent（Tool Use + 多步推理 + 记忆）。

设计目标（对齐 JD 的 Agent / Tool Use / Multi-Agent 要求）：
- 复用现有自研管线：检索走 RAGPipeline.search_cs_knowledge，算法/作图走 rag_core.tools.run_tool；
  即「Agent 层」建立在已验证的 RAG + 确定性工具之上，而不是另起炉灶。
- 用 LangGraph 编排「模型决策 → 调工具 → 再决策」的循环（ReAct 风格），
  相比原项目里写死的规则路由（tools.run_tool 的 classify_problem），
  Agent 让模型在运行时自主决定何时检索、何时调工具、何时直答，并能多步串联。
- 保留对话记忆（多轮 messages 通过 thread_id 传入 MemorySaver）。

依赖：langgraph + langchain + langchain-openai（OpenAI 兼容协议，可指向 DeepSeek 等供应商）。
"""
from __future__ import annotations

from typing import Any, Annotated, Dict, List, Optional

from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver
from typing import TypedDict

from .config import Settings, load_settings
from .kb import KnowledgeBase
from . import tools as rag_tools


# ---------------------------------------------------------------------------
# 工具返回结果的文本化（让 LLM 读到结构化但可读的内容）
# ---------------------------------------------------------------------------
def _format_retrieval(items: List[Dict[str, Any]]) -> str:
    """把 search_cs_knowledge 的片段列表压成可读文本（带出处与评分）。"""
    if not items:
        return "（知识库未检索到相关片段）"
    lines = []
    for i in items:
        src = i.get("source", "?")
        chap = i.get("chapter", "")
        txt = (i.get("text") or "")[:600]
        lines.append(f"【来源：{src}{('/' + chap) if chap else ''} | 评分 {i.get('score')}】\n{txt}")
    return "\n\n".join(lines)


def _format_tool_result(res: Optional[Dict[str, Any]]) -> str:
    """把 run_tool 的结果压成可读文本（步骤 / 结果 / 备注）。"""
    if not res:
        return "（无需工具，走常规检索问答）"
    title = res.get("title") or res.get("tool") or res.get("kind") or "tool"
    steps = res.get("steps") or []
    answer = res.get("answer")
    out = [f"工具：{title}", f"模式：{res.get('mode', '')}"]
    if steps:
        out.append("步骤：")
        for s in steps[:12]:
            out.append(f"  - {s}")
    if answer is not None:
        out.append(f"结果：{answer}")
    if res.get("note"):
        out.append(f"注：{res['note']}")
    return "\n".join(out)


def build_tools(kb: KnowledgeBase, client=None, settings: Optional[Settings] = None):
    """把现有自研能力包装成 LangChain 工具，供 Agent 的 function calling 调用。"""
    pipeline = kb.pipeline
    enable_tools = bool(getattr(settings, "enable_tools", True))

    @tool
    def search_cs_knowledge(query: str) -> str:
        """检索计算机学科知识库，返回相关片段与出处。当问题需要依据教材、课程、课件、实验、论文、RFC、官方文档，或要求给出处时，先调用本工具。"""
        items = pipeline.search_cs_knowledge(query)
        return _format_retrieval(items)

    @tool
    def run_algorithm_tool(question: str) -> str:
        """解答算法/计算题：能确定性模拟的（快排/归并/AVL/哈夫曼/最短路径/BFS/DFS）走内置模拟器，否则生成代码在沙箱执行；也可按要求画图。"""
        res = rag_tools.run_tool(question, kb=kb, client=client, enable=enable_tools)
        return _format_tool_result(res)

    return [search_cs_knowledge, run_algorithm_tool]


AGENT_SYSTEM = (
    "你是计算机学科智能助教 Agent。你可以调用两个工具来获取准确信息：\n"
    "1) search_cs_knowledge：当问题需要依据教材、课程、课件、实验、论文、RFC、官方文档，或要求给出处时，先检索；\n"
    "2) run_algorithm_tool：当问题是要演示算法过程、求解计算题，或要求画图时，调用它（确定性模拟器给出的步骤比口算更可靠）。\n"
    "决策原则：能用工具拿到准确资料/确定结果，就不要用通用知识硬答；普通概念或纯数学推导可直接作答。\n"
    "回答时带来源，区分【知识库内容】与【模型补充】；不确定的内容不要编造。"
)


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]


def build_agent(
    kb: KnowledgeBase,
    client=None,
    settings: Optional[Settings] = None,
    model=None,
    temperature: float = 0.3,
):
    """构建 LangGraph Agent（ReAct 风格：模型决策 → 调工具 → 再决策 → 直到给出最终答案）。

    返回编译后的 app，可直接 app.invoke({"messages":[HumanMessage(...)]}, config={...})。
    若传入 model（已绑定工具的 LangChain 模型）则复用；否则用 settings 里的 OpenAI 兼容配置新建。
    """
    settings = settings or kb.settings
    tools = build_tools(kb, client=client, settings=settings)

    llm = model or ChatOpenAI(
        model=settings.model,
        base_url=settings.base_url,
        api_key=settings.api_key,
        temperature=temperature,
        max_tokens=settings.max_tokens,
    )
    llm_with_tools = llm.bind_tools(tools)

    def agent_node(state: AgentState):
        msgs = list(state["messages"])
        if not any(isinstance(m, SystemMessage) for m in msgs):
            msgs = [SystemMessage(content=AGENT_SYSTEM)] + msgs
        resp = llm_with_tools.invoke(msgs)
        return {"messages": [resp]}

    def should_continue(state: AgentState):
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and getattr(last, "tool_calls", None):
            return "tools"
        return END

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", ToolNode(tools))
    graph.add_edge("tools", "agent")
    graph.add_conditional_edges(
        "agent", should_continue, {"tools": "tools", END: END}
    )
    graph.set_entry_point("agent")
    return graph.compile(checkpointer=MemorySaver())


def run_query(app, query: str, thread_id: str = "demo") -> Dict[str, Any]:
    """运行一次查询，返回最终答案 + 可展示的推理步骤（调用了哪些工具）。"""
    result = app.invoke(
        {"messages": [HumanMessage(content=query)]},
        config={"configurable": {"thread_id": thread_id}},
    )
    steps: List[str] = []
    for m in result["messages"]:
        if isinstance(m, AIMessage) and getattr(m, "tool_calls", None):
            for tc in m.tool_calls:
                args = tc.get("args", {})
                q = args.get("query") or args.get("question") or ""
                steps.append(f"→ 调用工具 {tc['name']}：{q}")
        elif getattr(m, "name", None) and not isinstance(m, (HumanMessage, AIMessage, SystemMessage)):
            steps.append(f"← 工具 {m.name} 返回结果")
    answer = result["messages"][-1].content
    return {"answer": answer, "steps": steps, "messages": result["messages"]}


def build_default_agent(config_path: Optional[str] = None):
    """便捷入口：加载配置 + 构建知识库（tfidf 可离线）+ 构建 Agent。

    返回的 agent 需要可用的 LLM（settings.api_key 非空）才能运行；
    知识库部分在 tfidf 模式下无需联网即可检索。
    """
    settings = load_settings(config_path)
    kb = KnowledgeBase(settings)
    if not kb.load_index():
        kb.build_from_all(include_sample=True)
    app = build_agent(kb, client=None, settings=settings)
    return app, kb, settings
