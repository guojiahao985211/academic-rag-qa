"""作图题求解：把结构转成图形描述，校验语法，并尽可能渲染出来。

渲染策略（按可用性降级，保证任何环境都能"出图"）：
  1. **Mermaid / Graphviz 描述文本** —— 永远产出，可复制到任何在线编辑器。
  2. **mermaid.js（CDN）嵌入** —— 有网络时在 Streamlit 中直接渲染成矢量图。
  3. **文本树形图** —— 零依赖兜底（无网络、无 graphviz 二进制时仍能看到结构）。

说明：本机若安装了 Graphviz（提供 `dot` 命令），可用 Streamlit 的
`st.graphviz_chart` 直接渲染；未安装时走上面的降级链路。
"""
from __future__ import annotations

import html
import re
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# 结构适配：同时支持 _AVLNode（.key/.left/.right）与 dict（symbol/left/right）
# ---------------------------------------------------------------------------
def _val(n: Any) -> str:
    if n is None:
        return ""
    if isinstance(n, dict):
        return str(n.get("symbol", ""))
    return str(getattr(n, "key", ""))


def _children(n: Any) -> Tuple[Any, Any]:
    if n is None:
        return None, None
    if isinstance(n, dict):
        return n.get("left"), n.get("right")
    return getattr(n, "left", None), getattr(n, "right", None)


def _slug(s: str) -> str:
    """把节点文本转成合法 id（Mermaid / DOT 都要求标识符合法）。"""
    s = re.sub(r"[^\w\u4e00-\u9fff]+", "_", str(s)).strip("_")
    return s or "node"


# ---------------------------------------------------------------------------
# 1. 生成 Mermaid
# ---------------------------------------------------------------------------
def tree_to_mermaid(root: Any, title: str = "二叉树") -> str:
    lines = ["flowchart TD"]
    edges: List[str] = []
    ids: Dict[int, str] = {}
    counter = [0]

    def _walk(n: Any):
        if n is None:
            return None
        counter[0] += 1
        nid = f"n{counter[0]}"
        ids[id(n)] = nid
        v = _val(n)
        lines.append(f'    {nid}["{_esc(v)}"]')
        l, r = _children(n)
        if l is not None:
            lid = _walk(l)
            if lid:
                edges.append(f"    {nid} --> {lid}")
        if r is not None:
            rid = _walk(r)
            if rid:
                edges.append(f"    {nid} --> {rid}")
        return nid

    _walk(root)
    return "\n".join(lines + edges)


def graph_to_mermaid(graph: Dict[str, Any], title: str = "图") -> str:
    """graph 支持两种形式：{u: {v: weight}}（带权）或 {u: [v]}（无权）。"""
    lines = ["flowchart LR"]
    for u, nbrs in graph.items():
        if isinstance(nbrs, dict):
            for v, w in nbrs.items():
                lines.append(f'    {_slug(u)}["{_esc(u)}"] -->|{_esc(w)}| {_slug(v)}["{_esc(v)}"]')
        else:
            for v in nbrs or []:
                lines.append(f'    {_slug(u)}["{_esc(u)}"] --> {_slug(v)}["{_esc(v)}"]')
    if len(lines) == 1:
        for u in graph:
            lines.append(f'    {_slug(u)}["{_esc(u)}"]')
    return "\n".join(lines)


def _esc(s: str) -> str:
    return str(s).replace('"', "'").replace("\n", " ")


# ---------------------------------------------------------------------------
# 2. 生成 Graphviz（DOT）
# ---------------------------------------------------------------------------
def tree_to_graphviz(root: Any, title: str = "二叉树") -> str:
    lines = [f"digraph G {{", '    rankdir=TB; node [shape=circle, fontname="SimHei"];']
    counter = [0]
    ids: Dict[int, str] = {}
    edges: List[str] = []

    def _walk(n: Any) -> Optional[str]:
        if n is None:
            return None
        counter[0] += 1
        nid = f"n{counter[0]}"
        ids[id(n)] = nid
        lines.append(f'    {nid} [label="{_esc(_val(n))}"];')
        l, r = _children(n)
        if l is not None:
            lid = _walk(l)
            if lid:
                edges.append(f"    {nid} -> {lid};")
        if r is not None:
            rid = _walk(r)
            if rid:
                edges.append(f"    {nid} -> {rid};")
        return nid

    _walk(root)
    return "\n".join(lines + edges + ["}"])


def graph_to_graphviz(graph: Dict[str, Any], title: str = "图") -> str:
    lines = ['digraph G {', '    rankdir=LR; node [shape=circle, fontname="SimHei"];']
    for u, nbrs in graph.items():
        lines.append(f'    {_slug(u)} [label="{_esc(u)}"];')
    for u, nbrs in graph.items():
        if isinstance(nbrs, dict):
            for v, w in nbrs.items():
                lines.append(f'    {_slug(u)} -> {_slug(v)} [label="{_esc(w)}"];')
        else:
            for v in nbrs or []:
                lines.append(f"    {_slug(u)} -> {_slug(v)};")
    lines.append("}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 3. 语法校验
# ---------------------------------------------------------------------------
def validate_mermaid(code: str) -> Tuple[bool, List[str]]:
    """轻量语法校验：声明、括号/引号配对、边语法。不做完整解析（避免引入解析器依赖）。"""
    errs: List[str] = []
    if not (code or "").strip():
        return False, ["代码为空"]
    lines = [l.rstrip() for l in code.strip().splitlines() if l.strip()]
    if not re.match(r"^(flowchart|graph)\s+(TD|TB|LR|RL|BT)\s*$", lines[0].strip()):
        errs.append(f"首行必须是图形声明，如 `flowchart TD`（当前：{lines[0][:30]}）")
    for i, l in enumerate(lines[1:], start=2):
        s = l.strip()
        if s.count('"') % 2:
            errs.append(f"第 {i} 行引号未配对：{s[:40]}")
        if s.count("[") != s.count("]"):
            errs.append(f"第 {i} 行方括号未配对：{s[:40]}")
        if "-->" in s or "---" in s:
            parts = re.split(r"-->\|[^|]*\|+|-->|---", s)
            if len(parts) != 2 or not all(p.strip() for p in parts):
                errs.append(f"第 {i} 行边语法可疑：{s[:40]}")
    return (not errs), errs


def validate_graphviz(code: str) -> Tuple[bool, List[str]]:
    errs: List[str] = []
    if not (code or "").strip():
        return False, ["代码为空"]
    if not code.strip().startswith(("digraph", "graph")):
        errs.append("必须以 `digraph` 或 `graph` 开头")
    if code.count("{") != code.count("}"):
        errs.append("花括号未配对")
    if code.count('"') % 2:
        errs.append("引号未配对")
    if not re.search(r"->|--", code):
        errs.append("未发现任何边（-> 或 --）")
    return (not errs), errs


# ---------------------------------------------------------------------------
# 4. 零依赖兜底：文本树形图
# ---------------------------------------------------------------------------
def ascii_tree(root: Any) -> str:
    """用等宽字符画出树形结构（无网络、无 graphviz 时仍可展示结构）。"""
    out: List[str] = []

    def _walk(n: Any, prefix: str, is_left: bool, is_root: bool):
        if n is None:
            return
        if is_root:
            out.append(str(_val(n)))
        else:
            out.append(prefix + ("├── " if is_left else "└── ") + str(_val(n)))
        l, r = _children(n)
        # 根没有父级，其子层不应带竖线前缀
        nxt = "" if is_root else prefix + ("│   " if is_left else "    ")
        if l is not None:
            _walk(l, nxt, True, False)
        if r is not None:
            _walk(r, nxt, False, False)

    _walk(root, "", True, True)
    return "\n".join(out)


def adjacency_table(graph: Dict[str, Any]) -> List[Dict[str, str]]:
    """图的邻接表（表格形式），可直接在 Streamlit 里 st.table 展示。"""
    rows = []
    for u, nbrs in graph.items():
        if isinstance(nbrs, dict):
            rows.append({"顶点": str(u),
                         "邻接顶点及权重": "、".join(f"{v}({w})" for v, w in nbrs.items()) or "—"})
        else:
            rows.append({"顶点": str(u),
                         "邻接顶点及权重": "、".join(str(v) for v in (nbrs or [])) or "—"})
    return rows


# ---------------------------------------------------------------------------
# 5. 渲染：mermaid.js 嵌入（有网时）
# ---------------------------------------------------------------------------
_MERMAID_HTML = """
<div class="mermaid" style="text-align:center;">
{code}
</div>
<script src="https://cdn.jsdelivr.net/npm/mermaid@10/dist/mermaid.min.js"></script>
<script>
  try {{
    mermaid.initialize({{ startOnLoad: true, theme: 'default', securityLevel: 'loose' }});
  }} catch (e) {{
    document.body.insertAdjacentHTML('beforeend',
      '<p style="color:#888">图形渲染脚本未加载（可能处于离线环境），以上为图形描述代码。</p>');
  }}
</script>
"""


def mermaid_html(code: str) -> str:
    """生成可嵌入 Streamlit 的 HTML（需要网络加载 mermaid.js；离线时页面显示提示）。"""
    return _MERMAID_HTML.format(code=html.escape(code or ""))


# ---------------------------------------------------------------------------
# 6. 统一入口
# ---------------------------------------------------------------------------
def draw(kind: str, **kwargs) -> Dict[str, Any]:
    """按作图类型生成描述。

    kind: tree（树）/ graph（图）
    返回：mermaid、graphviz 代码 + 校验结果 + 文本兜底图 + 邻接表（图时）
    """
    try:
        if kind == "tree":
            root = kwargs.get("root")
            if root is None:
                return {}
            mm = tree_to_mermaid(root)
            gv = tree_to_graphviz(root)
            ok_m, err_m = validate_mermaid(mm)
            ok_g, err_g = validate_graphviz(gv)
            return {"kind": "tree", "mermaid": mm, "graphviz": gv,
                    "mermaid_ok": ok_m, "graphviz_ok": ok_g,
                    "errors": err_m + err_g, "ascii": ascii_tree(root)}
        if kind == "graph":
            g = kwargs.get("graph") or {}
            if not g:
                return {}
            mm = graph_to_mermaid(g)
            gv = graph_to_graphviz(g)
            ok_m, err_m = validate_mermaid(mm)
            ok_g, err_g = validate_graphviz(gv)
            return {"kind": "graph", "mermaid": mm, "graphviz": gv,
                    "mermaid_ok": ok_m, "graphviz_ok": ok_g,
                    "errors": err_m + err_g, "adjacency": adjacency_table(g),
                    "ascii": "\n".join(f"{r['顶点']} → {r['邻接顶点及权重']}"
                                       for r in adjacency_table(g))}
    except Exception as e:
        return {"kind": kind, "error": f"作图失败：{e}"}
    return {}
