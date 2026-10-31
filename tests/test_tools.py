"""工具层测试：算法模拟器 / 计算题求解 / 作图 / 工具路由。

全部**无需 API Key、无需网络**（模拟器与作图是确定性的，沙箱在本机执行）。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rag_core import diagram, simulator, solver, tools  # noqa: E402

fails = []


def ok(cond, msg):
    print(("  ✅ " if cond else "  ❌ ") + msg)
    if not cond:
        fails.append(msg)


print("=" * 70)
print("工具层测试（模拟器 / 求解 / 作图 / 路由）")
print("=" * 70)

# ---------------------------------------------------------------- 1. 模拟器
print("\n[1] 算法模拟器（确定性，不经大模型）")
q = simulator.quicksort_steps([5, 3, 8, 4, 2])
ok(q["result"] == [2, 3, 4, 5, 8], "快排结果正确")
ok(len(q["steps"]) >= 3, "快排记录了每一步划分")

m = simulator.mergesort_steps([5, 3, 8, 4, 2])
ok(m["result"] == [2, 3, 4, 5, 8], "归并排序结果正确")

g = {"A": {"B": 4, "C": 2}, "B": {"C": 1, "D": 5},
     "C": {"D": 8, "E": 10}, "D": {"E": 2}, "E": {}}
d = simulator.dijkstra_steps(g, "A")
ok(d["result"]["E"]["距离"] == 11.0, "Dijkstra：A→E 最短距离 11（A→B→D→E）")
ok(d["result"]["E"]["路径"] == "A→B→D→E", "Dijkstra：路径正确（非 A→C→E=12）")

t = simulator.bfs_dfs_steps({"A": ["B", "C"], "B": ["D", "E"], "C": ["F"],
                             "D": [], "E": [], "F": []}, "A")
ok(t["result"]["BFS 访问序列"] == ["A", "B", "C", "D", "E", "F"], "BFS 层次序正确")
ok(t["result"]["DFS 访问序列"] == ["A", "B", "D", "E", "C", "F"],
   "DFS 一条路走到底（栈式 DFS 须弹出时才记访问）")

a = simulator.avl_insert_steps([3, 2, 1, 4, 5])
ok(a["result"]["中序遍历"] == [1, 2, 3, 4, 5], "AVL 中序有序")
ok(any("LL" in s["旋转"] for s in a["steps"]) and any("RR" in s["旋转"] for s in a["steps"]),
   "AVL 记录了 LL 与 RR 旋转")
ok(a["result"]["树高"] == 3, "AVL 插入 5 个键后树高为 3（保持平衡）")

h = simulator.huffman_steps({"a": 5, "b": 9, "c": 12, "d": 13, "e": 16, "f": 45})
ok(h["result"]["WPL"] == 224, "哈夫曼 WPL=224（与教材算例一致）")
ok(len(h["result"]["编码表"]) == 6, "哈夫曼为每个符号生成编码")

# ---------------------------------------------------------------- 2. 沙箱
print("\n[2] 计算题求解：受限沙箱")
r = solver.run_sandboxed("result = sum(range(1, 11))")
ok(r["ok"] and r["result"] == 55, "沙箱可正常执行计算")

r2 = solver.run_sandboxed("""
def fib(n): return n if n < 2 else fib(n-1) + fib(n-2)
print(fib(10))
result = fib(10)
""")
ok(r2["ok"] and r2["result"] == 55 and "55" in r2["stdout"], "沙箱可捕获 stdout 与 result")

for bad, kw in [("import os", "import"), ("open('x')", "文件"),
                ("eval('1+1')", "求值"), ("__import__('os')", "双下"),
                ("while True: pass", "无限循环"), ("while 1: pass", "无限循环")]:
    passed, why = solver.static_check(bad)
    ok(not passed, f"拦截危险代码：{bad}")

ok(not solver.run_sandboxed("import os")["ok"], "沙箱拒绝执行 import")

# ---------------------------------------------------------------- 3. 题型路由
print("\n[3] 题型识别与求解路由")
cases = [("哈夫曼编码 5,9,12", "huffman"), ("AVL 树插入 3,2,1", "avl"),
         ("avl 旋转", "avl"), ("Dijkstra 最短路径", "dijkstra"),
         ("快速排序的过程", "quicksort"), ("BFS 遍历", "bfs_dfs"),
         ("进程和线程的区别", "")]
for q, want in cases:
    got = solver.classify_problem(q)
    ok(got == want, f"识别「{q[:16]}」→ {got or '(走检索问答)'}")

s = solver.solve("哈夫曼编码，权值 5,9,12,13,16,45")
ok(s["answer"] and s["answer"].get("WPL") == 224, "求解哈夫曼题得到 WPL=224")
ok("确定性" in s["mode"], "走确定性模拟器而非大模型口算")

# ---------------------------------------------------------------- 4. 作图
print("\n[4] 作图（Mermaid / Graphviz / 文本兜底）")
root = simulator.build_bst([5, 3, 8, 1, 4])
dr = diagram.draw("tree", root=root)
ok(dr["mermaid_ok"], "树的 Mermaid 通过语法校验")
ok(dr["graphviz_ok"], "树的 Graphviz 通过语法校验")
ok(dr["ascii"].startswith("5") and "├──" in dr["ascii"], "文本树形图正确（零依赖兜底）")

dg = diagram.draw("graph", graph={"A": {"B": 4}, "B": {}})
ok(dg["mermaid_ok"] and dg["graphviz_ok"], "图的两种描述均通过校验")
ok(len(dg["adjacency"]) == 2, "图的邻接表生成正确")

okm, _ = diagram.validate_mermaid('flowchart TD\n  A["x --> B')
ok(not okm, "错误 Mermaid 能被校验发现（引号/括号未配对）")
okg, _ = diagram.validate_graphviz("digraph G { A -> B")
ok(not okg, "错误 Graphviz 能被校验发现（花括号未配对）")

# ---------------------------------------------------------------- 5. 工具路由
print("\n[5] 工具编排")
to = tools.run_tool("哈夫曼编码，权值 5,9,12,13,16,45，求 WPL")
ok(to is not None and to["tool"] == "simulate_algorithm", "算法题命中模拟器")
ok(to.get("diagram") is not None, "算法题自动配图")
ok(tools.run_tool("进程和线程的区别是什么？") is None, "普通问答题不走工具（交给检索问答）")
to2 = tools.run_tool("画一棵二叉搜索树 5,3,8,1,4")
ok(to2 is not None and to2["tool"] == "draw_diagram", "作图题命中作图工具")

print("\n" + "=" * 70)
if fails:
    print(f"❌ {len(fails)} 项未通过")
    for f in fails:
        print("   -", f)
    sys.exit(1)
print("✅ 工具层全部测试通过")
print("=" * 70)
