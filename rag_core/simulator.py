"""算法过程模拟器（工具层）。

设计要点：**确定性、可离线、可复现**。
- 不依赖大模型：所有步骤由程序真实计算得出，绝不"编造"中间过程——
  这正是"算法过程演示"与"计算题求解"最忌讳的事。
- 返回结构化 steps，既能被前端渲染成表格，也能被作图模块转成 Mermaid/Graphviz。
- 有大模型时，模型负责**解释**这些步骤；无模型时步骤本身依然正确可用。
"""
from __future__ import annotations

import heapq
from typing import Any, Dict, List, Optional


# ---------------------------------------------------------------------------
# 1. 排序过程
# ---------------------------------------------------------------------------
def quicksort_steps(arr: List[int]) -> Dict[str, Any]:
    """快速排序：记录每次划分的 pivot、分区结果与递归区间。"""
    a = list(arr)
    steps: List[Dict[str, Any]] = []

    def _qs(lo: int, hi: int, depth: int):
        if lo >= hi:
            if lo == hi:
                steps.append({"step": len(steps) + 1, "depth": depth,
                              "action": "单元素区间", "区间": f"[{lo},{hi}]",
                              "pivot": a[lo], "数组": list(a)})
            return
        pivot = a[hi]                      # 取区间末元素为基准（Lomuto 划分）
        i = lo
        for j in range(lo, hi):
            if a[j] <= pivot:
                a[i], a[j] = a[j], a[i]
                i += 1
        a[i], a[hi] = a[hi], a[i]
        steps.append({
            "step": len(steps) + 1, "depth": depth, "action": "划分",
            "区间": f"[{lo},{hi}]", "pivot": pivot, "基准最终位置": i,
            "数组": list(a),
        })
        _qs(lo, i - 1, depth + 1)
        _qs(i + 1, hi, depth + 1)

    _qs(0, len(a) - 1, 0)
    return {"algorithm": "快速排序", "input": list(arr), "steps": steps,
            "result": a, "比较次数下界": None}


def mergesort_steps(arr: List[int]) -> Dict[str, Any]:
    """归并排序：记录每次合并的两段与合并结果。"""
    a = list(arr)
    steps: List[Dict[str, Any]] = []

    def _ms(seg: List[int], depth: int) -> List[int]:
        if len(seg) <= 1:
            return seg
        mid = len(seg) // 2
        left = _ms(seg[:mid], depth + 1)
        right = _ms(seg[mid:], depth + 1)
        merged = _merge(left, right)
        steps.append({"step": len(steps) + 1, "depth": depth, "action": "合并",
                      "左段": left, "右段": right, "合并结果": merged})
        return merged

    def _merge(l: List[int], r: List[int]) -> List[int]:
        out, i, j = [], 0, 0
        while i < len(l) and j < len(r):
            if l[i] <= r[j]:
                out.append(l[i]); i += 1
            else:
                out.append(r[j]); j += 1
        out.extend(l[i:]); out.extend(r[j:])
        return out

    res = _ms(a, 0)
    return {"algorithm": "归并排序", "input": list(arr), "steps": steps, "result": res}


# ---------------------------------------------------------------------------
# 2. 图算法
# ---------------------------------------------------------------------------
def dijkstra_steps(graph: Dict[str, Dict[str, float]], src: str) -> Dict[str, Any]:
    """Dijkstra：记录每轮确定最短距离的顶点与 dist/prev 快照。"""
    dist = {v: float("inf") for v in graph}
    prev: Dict[str, Optional[str]] = {v: None for v in graph}
    dist[src] = 0.0
    visited: set = set()
    steps: List[Dict[str, Any]] = []
    heap: List[tuple] = [(0.0, src)]

    while heap:
        d, u = heapq.heappop(heap)
        if u in visited:
            continue
        visited.add(u)
        steps.append({
            "step": len(steps) + 1, "action": "确定最短路径", "顶点": u,
            "距离": d, "dist": {k: ("∞" if v == float("inf") else v)
                                for k, v in dist.items()},
            "已确定": sorted(visited),
        })
        for w, cost in (graph.get(u) or {}).items():
            if w in visited:
                continue
            nd = d + cost
            if nd < dist[w]:
                dist[w] = nd
                prev[w] = u
                heapq.heappush(heap, (nd, w))
                steps.append({"step": len(steps) + 1, "action": "松弛",
                              "边": f"{u}→{w}", "新距离": nd,
                              "dist": {k: ("∞" if v == float("inf") else v)
                                       for k, v in dist.items()},
                              "已确定": sorted(visited)})
    paths = {}
    for v in graph:
        if dist[v] == float("inf"):
            paths[v] = None
            continue
        p, cur = [], v
        while cur is not None:
            p.append(cur)
            cur = prev[cur]
        paths[v] = {"距离": dist[v], "路径": "→".join(reversed(p))}
    return {"algorithm": "Dijkstra 最短路径", "input": {"graph": graph, "源点": src},
            "steps": steps, "result": paths}


def bfs_dfs_steps(graph: Dict[str, List[str]], start: str) -> Dict[str, Any]:
    """BFS 与 DFS 遍历序列（逐步记录访问顺序与队列/栈状态）。"""
    def _walk(use_queue: bool):
        # 关键区别：
        #   BFS（队列）——入队即"已访问"，因此访问序 == 入队序；
        #   DFS（栈）  ——入栈只是"已发现"，必须**弹出时**才算访问，
        #                否则会得到发现序而非教材期望的"一条路走到底"。
        visited: set = set()
        order: List[str] = []
        steps: List[Dict[str, Any]] = []
        container = [start]
        if use_queue:
            visited.add(start)
        while container:
            u = container.pop(0) if use_queue else container.pop()
            if not use_queue:
                if u in visited:
                    continue
                visited.add(u)
            order.append(u)
            steps.append({"step": len(steps) + 1, "访问": u,
                          "待访问": list(container), "已访问": list(order)})
            nbrs = list(graph.get(u) or [])
            if not use_queue:
                nbrs = list(reversed(nbrs))   # 逆序压栈，弹出才是第一个邻居
            for v in nbrs:
                if v in visited:
                    continue
                if use_queue:
                    visited.add(v)
                container.append(v)
        return order, steps

    bfs_order, bfs_steps = _walk(True)
    dfs_order, dfs_steps = _walk(False)
    return {"algorithm": "BFS / DFS 遍历", "input": {"graph": graph, "起点": start},
            "steps": {"BFS": bfs_steps, "DFS": dfs_steps},
            "result": {"BFS 访问序列": bfs_order, "DFS 访问序列": dfs_order}}


# ---------------------------------------------------------------------------
# 3. 树结构
# ---------------------------------------------------------------------------
class _AVLNode:
    __slots__ = ("key", "left", "right", "h")

    def __init__(self, key: int):
        self.key = key
        self.left: Optional["_AVLNode"] = None
        self.right: Optional["_AVLNode"] = None
        self.h = 1


def _height(n: Optional[_AVLNode]) -> int:
    return n.h if n else 0


def _balance(n: Optional[_AVLNode]) -> int:
    return (_height(n.left) - _height(n.right)) if n else 0


def _rot_right(y: _AVLNode) -> _AVLNode:
    x = y.left
    y.left = x.right
    x.right = y
    y.h = 1 + max(_height(y.left), _height(y.right))
    x.h = 1 + max(_height(x.left), _height(x.right))
    return x


def _rot_left(x: _AVLNode) -> _AVLNode:
    y = x.right
    x.right = y.left
    y.left = x
    x.h = 1 + max(_height(x.left), _height(x.right))
    y.h = 1 + max(_height(y.left), _height(y.right))
    return y


def avl_insert_steps(keys: List[int]) -> Dict[str, Any]:
    """依次插入并记录每次插入后的旋转类型（LL/RR/LR/RL）与树形。"""
    root: Optional[_AVLNode] = None
    steps: List[Dict[str, Any]] = []

    def _insert(n: Optional[_AVLNode], key: int) -> _AVLNode:
        if n is None:
            return _AVLNode(key)
        if key < n.key:
            n.left = _insert(n.left, key)
        elif key > n.key:
            n.right = _insert(n.right, key)
        else:
            return n
        n.h = 1 + max(_height(n.left), _height(n.right))
        b = _balance(n)
        if b > 1 and key < (n.left.key if n.left else 0):
            steps.append({"插入": key, "失衡节点": n.key, "平衡因子": b, "旋转": "LL（右旋）"})
            return _rot_right(n)
        if b < -1 and key > (n.right.key if n.right else 0):
            steps.append({"插入": key, "失衡节点": n.key, "平衡因子": b, "旋转": "RR（左旋）"})
            return _rot_left(n)
        if b > 1 and key > (n.left.key if n.left else 0):
            steps.append({"插入": key, "失衡节点": n.key, "平衡因子": b, "旋转": "LR（先左旋后右旋）"})
            n.left = _rot_left(n.left)
            return _rot_right(n)
        if b < -1 and key < (n.right.key if n.right else 0):
            steps.append({"插入": key, "失衡节点": n.key, "平衡因子": b, "旋转": "RL（先右旋后左旋）"})
            n.right = _rot_right(n.right)
            return _rot_left(n)
        return n

    def _inorder(n):
        return ([] if n is None else _inorder(n.left) + [n.key] + _inorder(n.right))

    for k in keys:
        before = _inorder(root)
        root = _insert(root, k)
        step_no = len(steps)
        rotated = [s for s in steps if s["插入"] == k]
        steps.append({"step": len([s for s in steps if "step" in s]) + 1,
                      "插入": k, "插入前中序": before, "插入后中序": _inorder(root),
                      "旋转": rotated[-1]["旋转"] if rotated else "无",
                      "树高": _height(root)})
    # 去掉临时的旋转明细（上面的 step 里已汇总）
    steps = [s for s in steps if "step" in s]
    return {"algorithm": "AVL 树插入与旋转", "input": keys, "steps": steps,
            "result": {"中序遍历": _inorder(root), "树高": _height(root)},
            "tree_root": root}


def build_bst(keys: List[int]):
    """构建普通二叉搜索树（供作图使用）。"""
    root = None
    for k in keys:
        root = _bst_insert(root, k)
    return root


def _bst_insert(n, key):
    if n is None:
        return _AVLNode(key)
    if key < n.key:
        n.left = _bst_insert(n.left, key)
    elif key > n.key:
        n.right = _bst_insert(n.right, key)
    return n


# ---------------------------------------------------------------------------
# 4. 哈夫曼编码与 WPL
# ---------------------------------------------------------------------------
def huffman_steps(weights: Dict[str, float]) -> Dict[str, Any]:
    """哈夫曼树构造过程 + 编码表 + 带权路径长度 WPL。"""
    if not weights:
        return {"algorithm": "哈夫曼编码", "steps": [], "result": {}}
    heap = [(w, i, {"symbol": s, "left": None, "right": None})
            for i, (s, w) in enumerate(weights.items())]
    heapq.heapify(heap)
    seq = 0
    steps: List[Dict[str, Any]] = []
    while len(heap) > 1:
        w1, _, n1 = heapq.heappop(heap)
        w2, _, n2 = heapq.heappop(heap)
        seq += 1
        merged = {"symbol": f"({w1}+{w2}={round(w1 + w2, 6)})",
                  "left": n1, "right": n2}
        steps.append({"step": len(steps) + 1, "合并": f"{w1} 与 {w2}",
                      "新结点权": round(w1 + w2, 6),
                      "剩余结点": [round(w, 6) for w, _, _ in heap] + [round(w1 + w2, 6)]})
        heapq.heappush(heap, (w1 + w2, seq, merged))
    root = heap[0][2]
    codes: Dict[str, str] = {}

    def _walk(n, prefix):
        if n is None:
            return
        if n["left"] is None and n["right"] is None:
            codes[n["symbol"]] = prefix or "0"
            return
        _walk(n["left"], prefix + "0")
        _walk(n["right"], prefix + "1")

    _walk(root, "")
    wpl = sum(weights[s] * len(c) for s, c in codes.items() if s in weights)
    return {"algorithm": "哈夫曼编码与 WPL", "input": weights, "steps": steps,
            "result": {"编码表": codes, "WPL": round(wpl, 6)},
            "tree_root": root}


# ---------------------------------------------------------------------------
# 统一入口：按题型分派
# ---------------------------------------------------------------------------
def simulate(kind: str, **kwargs) -> Dict[str, Any]:
    """按算法名分派模拟器；未知类型返回空结果（由上层降级为检索问答）。"""
    table = {
        "quicksort": lambda: quicksort_steps(kwargs["arr"]),
        "mergesort": lambda: mergesort_steps(kwargs["arr"]),
        "dijkstra": lambda: dijkstra_steps(kwargs["graph"], kwargs.get("src")),
        "bfs_dfs": lambda: bfs_dfs_steps(kwargs["graph"], kwargs.get("start")),
        "avl": lambda: avl_insert_steps(kwargs["keys"]),
        "huffman": lambda: huffman_steps(kwargs["weights"]),
    }
    fn = table.get(kind)
    if fn is None:
        return {}
    try:
        out = fn()
    except Exception as e:
        return {"algorithm": kind, "error": f"模拟失败：{e}"}
    out.pop("tree_root", None)      # 结点对象不便序列化，作图时另行处理
    return out
