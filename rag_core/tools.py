"""工具编排层：让问答不止于"检索 + 生成"，还能算、能画、能演示。

已注册工具：
  1. search_cs_knowledge  —— 检索知识库（已有，见 qa_chain）
  2. simulate_algorithm   —— 算法过程模拟（确定性，不经大模型）
  3. draw_diagram         —— 作图（Mermaid/Graphviz 描述 + 校验 + 兜底渲染）
  4. solve_computation    —— 计算题求解（沙箱执行代码 / 内置模拟器）

路由策略：**规则优先，确定性优先**。
凡能用程序精确算出的（排序过程、最短路径、哈夫曼编码、AVL 旋转），
一律走模拟器而不是让大模型"口算"——大模型口算中间步骤极易出错，
而这恰恰是学生最需要看准的地方。大模型只负责**解释**这些确定性的步骤。

（有需要时可在 `LLM_TOOL_SCHEMAS` 基础上接入 function calling；
 当前用规则路由，离线可跑、可评测，也便于答辩时讲清楚"为什么这么分派"。）
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from . import diagram, simulator, solver

# 供大模型 function calling 使用的 schema（当前由规则路由，schema 备用）
LLM_TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "name": "search_cs_knowledge",
        "description": "检索计算机学科知识库，返回相关片段与出处。",
        "parameters": {"query": "str", "subject": "str", "top_k": "int"},
    },
    {
        "name": "simulate_algorithm",
        "description": "逐步模拟算法过程（快排/归并/Dijkstra/BFS/DFS/AVL/哈夫曼），返回每一步状态。",
        "parameters": {"kind": "str", "params": "dict"},
    },
    {
        "name": "draw_diagram",
        "description": "生成树或图的 Mermaid/Graphviz 描述，并做语法校验。",
        "parameters": {"kind": "str（tree|graph）", "params": "dict"},
    },
    {
        "name": "solve_computation",
        "description": "求解计算题：生成代码并在受限沙箱执行，或调用内置模拟器。",
        "parameters": {"question": "str"},
    },
]


def run_tool(question: str, kb=None, client=None,
             enable: bool = True) -> Optional[Dict[str, Any]]:
    """按问题类型分派工具；不需要工具时返回 None（交由常规检索问答处理）。"""
    if not enable or not question:
        return None

    kind = solver.classify_problem(question)
    # 沙箱后端取自配置：thread（进程内）/ docker（容器隔离）/ auto
    _sb = getattr(getattr(kb, "settings", None), "sandbox_backend", "thread") or "thread"
    _img = getattr(getattr(kb, "settings", None), "docker_image", "python:3.11-slim")
    _mem = getattr(getattr(kb, "settings", None), "docker_memory", "128m")
    _cpu = getattr(getattr(kb, "settings", None), "docker_cpus", "0.5")

    # —— 算法演示 / 计算题：优先用确定性模拟器 ——
    if kind:
        sim = solver.solve(question, client=client, sandbox=_sb, docker_image=_img,
                           docker_memory=_mem, docker_cpus=_cpu)
        out: Dict[str, Any] = {
            "tool": "simulate_algorithm",
            "title": sim.get("extra_title") or f"算法模拟：{kind}",
            "kind": kind,
            "mode": sim.get("mode", ""),
            "steps": sim.get("steps") or [],
            "answer": sim.get("answer"),
            "code": sim.get("code", ""),
            "exec": sim.get("exec"),
            "note": sim.get("note", ""),
        }
        # —— 顺带作图：树类算法能画出结构，图类算法能画出图 ——
        pic = _picture_for(kind, question)
        if pic:
            out["diagram"] = pic
        return out

    # —— 纯作图题（未命中算法，但明确要求画图）——
    if _wants_diagram(question):
        keys = [int(n) for n in solver.extract_numbers(question)][:9]
        pic = None
        if keys:
            root = simulator.build_bst(keys)
            pic = diagram.draw("tree", root=root)
        if pic:
            return {"tool": "draw_diagram", "title": "结构图", "diagram": pic,
                    "kind": "tree", "steps": [], "answer": None}
    return None


def _wants_diagram(q: str) -> bool:
    return any(k in (q or "") for k in ("画", "作图", "画出", "示意图", "结构图", "画出树"))


def _picture_for(kind: str, question: str) -> Optional[Dict[str, Any]]:
    """为算法结果配图：树类画树，图类画图。"""
    try:
        if kind == "avl":
            # 必须画**旋转之后**的 AVL 树；用 build_bst 会画成未旋转的 BST，与步骤不符
            keys = [int(n) for n in solver.extract_numbers(question)][:9] or [3, 2, 1, 4, 5]
            r = simulator.avl_insert_steps(keys)
            root = r.get("tree_root")
            return diagram.draw("tree", root=root) if root is not None else None
        if kind == "huffman":
            ws = [n for n in solver.extract_numbers(question) if n > 0][:8] or [5, 9, 12, 13, 16, 45]
            weights = {chr(ord('a') + i): w for i, w in enumerate(ws)}
            h = simulator.huffman_steps(weights)
            root = _huffman_root(weights)
            if root is not None:
                return diagram.draw("tree", root=root)
        if kind == "dijkstra":
            g = {"A": {"B": 4, "C": 2}, "B": {"C": 1, "D": 5},
                 "C": {"D": 8, "E": 10}, "D": {"E": 2}, "E": {}}
            return diagram.draw("graph", graph=g)
        if kind == "bfs_dfs":
            g = {"A": ["B", "C"], "B": ["D", "E"], "C": ["F"], "D": [], "E": [], "F": []}
            return diagram.draw("graph", graph=g)
    except Exception:
        return None
    return None


def _huffman_root(weights: Dict[str, float]):
    """重建哈夫曼树根（simulator.huffman_steps 内部构造，这里独立重建以便作图）。"""
    import heapq
    if not weights:
        return None
    heap = [(w, i, {"symbol": s, "left": None, "right": None})
            for i, (s, w) in enumerate(weights.items())]
    heapq.heapify(heap)
    seq = 0
    while len(heap) > 1:
        w1, _, n1 = heapq.heappop(heap)
        w2, _, n2 = heapq.heappop(heap)
        seq += 1
        heapq.heappush(heap, (w1 + w2, seq,
                              {"symbol": f"{round(w1 + w2, 6)}",
                               "left": n1, "right": n2}))
    return heap[0][2] if heap else None
