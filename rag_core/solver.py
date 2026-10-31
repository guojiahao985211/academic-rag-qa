"""计算题求解：题目理解 → 代码生成 → 沙箱执行 → 结果验证 → 步骤展示 → 错误重试。

沙箱后端（**务必阅读**）：
  - `thread`（默认）：进程内受限执行，零依赖，但**不是强隔离**；
  - `docker`：一次性容器强隔离（`--network=none --read-only --cap-drop=ALL` 等）；
  - `auto`：有 Docker 就用 Docker，否则回退 thread 并在结果里写明回退原因。

推荐在教学/生产场景把 `Settings.sandbox_backend` 设为 `auto` 或 `docker`。
实现见 `rag_core/sandbox.py`，本节仅做编排与重试。
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from . import simulator
from .sandbox import (DEFAULT_TIMEOUT, MAX_OUTPUT, STRICT_PATTERNS,  # noqa: F401
                      _SAFE_BUILTINS, _SAFE_MATH,  # noqa: F401
                      run_code, run_thread_sandbox, static_check)

# 兼容旧调用名（tests/tools 均使用 solver.static_check / solver.run_sandboxed）
_FORBIDDEN_PATTERNS = STRICT_PATTERNS


def run_sandboxed(code: str, timeout: float = DEFAULT_TIMEOUT,
                  backend: str = "thread", **kw) -> Dict[str, Any]:
    """执行代码。默认保持旧的进程内受限行为；传 backend="docker"/"auto" 走容器隔离。"""
    return run_code(code, backend=backend, timeout=timeout, **kw)


# ---------------------------------------------------------------------------
# 3. 题型识别（规则；有大模型时可由模型补充）
# ---------------------------------------------------------------------------
_PROBLEM_RULES: List[Tuple[str, str]] = [
    (r"哈夫曼|huffman|WPL|带权路径", "huffman"),
    (r"迪杰斯特拉|dijkstra|最短路径", "dijkstra"),
    (r"AVL|平衡二叉|旋转", "avl"),
    (r"快速排序|快排.*(过程|步骤|划分)", "quicksort"),
    (r"归并排序", "mergesort"),
    (r"广度优先|BFS|深度优先|DFS", "bfs_dfs"),
]


def classify_problem(question: str) -> str:
    """识别计算/演示题类型；返回 simulator 的 kind，无法识别返回 ''。"""
    q = question or ""
    for pat, kind in _PROBLEM_RULES:
        # 必须忽略大小写：题干常被 lower 过或用户混写（AVL / avl）
        if re.search(pat, q, re.IGNORECASE):
            return kind
    return ""


def extract_numbers(question: str) -> List[float]:
    """从题干抽取数字（用于无大模型时构造演示输入）。"""
    nums = re.findall(r"-?\d+(?:\.\d+)?", question or "")
    out: List[float] = []
    for n in nums:
        try:
            out.append(float(n) if "." in n else int(n))
        except ValueError:
            pass
    return out


# ---------------------------------------------------------------------------
# 4. 代码生成（有大模型时）
# ---------------------------------------------------------------------------
CODEGEN_SYSTEM = (
    "你是算法求解助手。用户给出一道算法/计算题，请写一段**纯 Python**代码求解。\n"
    "严格要求：\n"
    "1. 只能使用内置语法与 math 中的纯函数，**不得 import 任何模块**；\n"
    "2. 不得读写文件、不得访问网络、不得使用 exec/eval；\n"
    "3. 代码中用 `print(...)` 输出关键中间步骤，便于展示解题过程；\n"
    "4. 最终结果赋给变量 `result`；\n"
    "5. 只输出代码本身，不要任何解释文字，不要用 markdown 代码块包裹。"
)


def generate_code(client, question: str, prev_error: str = "") -> str:
    """调用大模型生成求解代码；prev_error 非空时表示上一次执行失败，要求修正。"""
    user = question
    if prev_error:
        user = (f"上一版代码执行失败，错误如下：\n{prev_error}\n\n"
                f"请修正后重新给出完整代码。题目：\n{question}")
    try:
        raw = client.chat(
            [{"role": "system", "content": CODEGEN_SYSTEM},
             {"role": "user", "content": user}],
            stream=False,
        )
    except Exception as e:  # noqa: BLE001
        return ""
    raw = (raw or "").strip()
    raw = re.sub(r"^```(?:python)?\s*|\s*```$", "", raw, flags=re.M)
    return raw.strip()


# ---------------------------------------------------------------------------
# 5. 统一入口
# ---------------------------------------------------------------------------
def solve(question: str, client=None, max_retry: int = 2,
          timeout: float = DEFAULT_TIMEOUT, sandbox: str = "thread",
          docker_image: str = "python:3.11-slim", docker_memory: str = "128m",
          docker_cpus: str = "0.5") -> Dict[str, Any]:
    """计算题求解主流程。

    - 若题目属于内置模拟器覆盖的算法，直接用模拟器给出**确定性**步骤（无需大模型）；
    - 否则在有大模型时走「生成代码 → 沙箱执行 → 失败重试」；
    - 都没有则用题干数字尝试构造演示输入。

    sandbox: "thread" | "docker" | "auto"，决定代码在哪执行（见 rag_core/sandbox.py）。
    """
    kind = classify_problem(question)
    out: Dict[str, Any] = {"question": question, "kind": kind or "general",
                           "mode": "", "steps": [], "answer": None,
                           "code": "", "exec": None, "attempts": 0,
                           "sandbox": sandbox}

    # —— 路径 A：内置模拟器（确定性、离线可用、不会算错）——
    if kind:
        sim = _run_simulator(kind, question)
        if sim:
            out.update(mode="内置模拟器（确定性，不经大模型）", steps=sim.get("steps", []),
                       answer=sim.get("result"), extra_title=sim.get("algorithm", ""))
            return out

    # —— 路径 B：大模型生成代码 + 沙箱执行 + 重试 ——
    if client is None:
        out["mode"] = "未配置大模型，无法生成求解代码（可配置 Key 后启用）"
        return out

    err = ""
    for i in range(max_retry + 1):
        code = generate_code(client, question, err)
        out["attempts"] = i + 1
        if not code:
            out["mode"] = "代码生成失败"
            break
        out["code"] = code
        # 容器隔离下放宽规则（允许标准库），进程内执行必须严格（禁 import）
        ok, why = static_check(code, relaxed=sandbox in ("docker", "auto"))
        if not ok:
            err = "静态安全检查未通过：" + "；".join(why)
            continue
        r = run_sandboxed(code, timeout=timeout, backend=sandbox,
                          image=docker_image, memory=docker_memory, cpus=docker_cpus)
        out["exec"] = r
        if r["ok"]:
            out["mode"] = "大模型生成代码 + 沙箱执行"
            out["answer"] = r["result"]
            return out
        err = r["error"] or r["stdout"] or "执行失败"
    out["mode"] = f"已重试 {out['attempts']} 次仍失败：{err}"
    return out


def _run_simulator(kind: str, question: str) -> Dict[str, Any]:
    """用题干数字（或默认示例）驱动内置模拟器。"""
    nums = extract_numbers(question)
    try:
        if kind == "huffman":
            # 题干形如「权值 5,9,12,13,16,45」，用这些数构造字符集
            ws = [n for n in nums if n > 0][:8] or [5, 9, 12, 13, 16, 45]
            weights = {chr(ord('a') + i): w for i, w in enumerate(ws)}
            return simulator.huffman_steps(weights)
        if kind == "quicksort":
            arr = [int(n) for n in nums][:10] or [5, 3, 8, 4, 2]
            return simulator.quicksort_steps(arr)
        if kind == "mergesort":
            arr = [int(n) for n in nums][:10] or [5, 3, 8, 4, 2]
            return simulator.mergesort_steps(arr)
        if kind == "avl":
            keys = [int(n) for n in nums][:10] or [3, 2, 1, 4, 5]
            return simulator.avl_insert_steps(keys)
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)}
    # Dijkstra / BFS 需要图结构，题干数字不足以构造，用示例图演示（必须明确告知用户）
    if kind == "dijkstra":
        g = {"A": {"B": 4, "C": 2}, "B": {"C": 1, "D": 5},
             "C": {"D": 8, "E": 10}, "D": {"E": 2}, "E": {}}
        r = simulator.dijkstra_steps(g, "A")
        r["note"] = "题干未能解析出图结构，以下使用内置示例图演示；请提供具体的顶点与边权"
        return r
    if kind == "bfs_dfs":
        g = {"A": ["B", "C"], "B": ["D", "E"], "C": ["F"], "D": [], "E": [], "F": []}
        r = simulator.bfs_dfs_steps(g, "A")
        r["note"] = "题干未能解析出图结构，以下使用内置示例图演示"
        return r
    return {}
