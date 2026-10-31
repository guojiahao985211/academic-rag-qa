"""代码执行沙箱：进程内受限执行（thread）与容器强隔离（docker）两种后端。

设计要点（**务必阅读**）：

1. **thread 后端（默认，零依赖）**：静态检查 + 受限内置 + 线程超时 + 输出截断。
   它**不是强隔离**——同一个 Python 进程内执行，Windows 下线程无法被强杀。
   因此该后端必须"禁止 import"，静态检查是主要防线。
2. **docker 后端（强隔离）**：把代码送进一次性容器执行
   （`--network=none --read-only --cap-drop=ALL --pids-limit` 等），
   进程、文件系统、网络均与宿主机隔离，超时由容器外 `timeout` 命令兜底，
   超时可以直接 `docker rm -f` 杀掉容器，不存在"杀不掉"的问题。
   代价是依赖 Docker 守护进程与镜像（约 50MB）。
3. **auto 后端**：检测到可用 Docker 就用 docker，否则回退 thread，并把回退原因写进返回值，
   绝不因为后端不可用而整体失败。

两种后端都**先过静态检查**：thread 用严格规则（禁 import），
docker 用宽松规则（允许纯标准库，仍禁网络/子进程/文件破坏）。
"""
from __future__ import annotations

import io
import os
import re
import shutil
import subprocess
import threading
import time
from contextlib import redirect_stdout
from typing import Any, Dict, List, Optional, Tuple

MAX_OUTPUT = 4000
DEFAULT_TIMEOUT = 3.0

# ---------------------------------------------------------------------------
# 1. 静态检查
# ---------------------------------------------------------------------------
# 严格规则：进程内执行，任何 import / 文件 / 动态执行都必须拦在门外。
STRICT_PATTERNS: List[Tuple[str, str]] = [
    (r"\bimport\b", "不允许 import（沙箱未提供任何外部模块）"),
    (r"\bfrom\s+\w+\s+import\b", "不允许 import"),
    (r"__\w+__", "不允许访问双下属性"),
    (r"\bopen\s*\(", "不允许文件操作"),
    (r"\bexec\s*\(", "不允许动态执行"),
    (r"\beval\s*\(", "不允许动态求值"),
    (r"\bcompile\s*\(", "不允许动态编译"),
    (r"\binput\s*\(", "不允许交互式输入"),
    (r"\bexit\s*\(|\bquit\s*\(", "不允许退出进程"),
    (r"\bos\.|\bsys\.|\bsubprocess\b|\bsocket\b|\bshutil\b", "不允许系统/网络访问"),
    # 无限循环必须拦在静态层：Windows 下线程无法被强制杀死，
    # 一旦放进沙箱会持续占用 CPU 拖慢整个进程（超时只能放弃结果，杀不掉线程）。
    (r"while\s+(True|1)\s*:", "不允许无限循环（while True / while 1）"),
]

# 宽松规则：仅在容器隔离下使用——允许标准库（math/itertools/collections…），
# 但仍然禁止"能穿透或破坏宿主"的能力：网络、子进程、文件系统破坏、动态逃逸。
RELAXED_PATTERNS: List[Tuple[str, str]] = [
    (r"\bsubprocess\b|\bos\.system\b|\bos\.popen\b", "不允许启动子进程"),
    (r"\bsocket\b|\burllib\b|\brequests\b|\bhttp\b", "不允许网络访问"),
    (r"\bshutil\b|\bos\.remove\b|\bos\.rmdir\b|\bos\.unlink\b", "不允许删除文件"),
    (r"\b__import__\s*\(\s*[\"'](os|sys|subprocess|socket)", "不允许动态导入危险模块"),
    (r"__\w+__\s*=\s*", "不允许篡改双下属性"),
]

_SAFE_BUILTINS = {
    "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict,
    "enumerate": enumerate, "float": float, "int": int, "len": len,
    "list": list, "max": max, "min": min, "pow": pow, "range": range,
    "reversed": reversed, "round": round, "set": set, "sorted": sorted,
    "str": str, "sum": sum, "tuple": tuple, "zip": zip, "print": print,
    "True": True, "False": False, "None": None,
}

# 只暴露 math 中的纯函数（无副作用、无 IO）
_SAFE_MATH = {
    "sqrt": __import__("math").sqrt, "floor": __import__("math").floor,
    "ceil": __import__("math").ceil, "log": __import__("math").log,
    "log2": __import__("math").log2, "factorial": __import__("math").factorial,
    "gcd": __import__("math").gcd, "inf": float("inf"), "pi": __import__("math").pi,
}


def static_check(code: str, relaxed: bool = False) -> Tuple[bool, List[str]]:
    """执行前的静态安全检查。返回 (是否通过, 拒绝原因列表)。

    relaxed=True 用于容器隔离场景（允许标准库），False 用于进程内执行（禁 import）。
    """
    errs: List[str] = []
    if not (code or "").strip():
        return False, ["代码为空"]
    patterns = RELAXED_PATTERNS if relaxed else STRICT_PATTERNS
    for pat, why in patterns:
        if re.search(pat, code):
            errs.append(why)
    return (not errs), errs


# ---------------------------------------------------------------------------
# 2. thread 后端：进程内受限执行
# ---------------------------------------------------------------------------
def run_thread_sandbox(code: str, timeout: float = DEFAULT_TIMEOUT) -> Dict[str, Any]:
    """在受限命名空间中执行代码，捕获 stdout 与变量 `result`。"""
    ok, errs = static_check(code, relaxed=False)
    if not ok:
        return {"ok": False, "stdout": "", "result": None, "backend": "thread",
                "error": "静态安全检查未通过：" + "；".join(errs)}

    buf = io.StringIO()
    holder: Dict[str, Any] = {}

    def _target():
        try:
            env = dict(_SAFE_BUILTINS)
            env.update(_SAFE_MATH)
            env["__builtins__"] = {}          # 切断默认内置
            with redirect_stdout(buf):
                exec(compile(code, "<sandbox>", "exec"), env)  # noqa: S102
            holder["result"] = env.get("result", None)
            holder["ok"] = True
        except Exception as e:                # noqa: BLE001
            holder["ok"] = False
            holder["error"] = f"{type(e).__name__}: {e}"

    t = threading.Thread(target=_target, daemon=True)
    t.start()
    t.join(timeout)
    if t.is_alive():
        # 注意：此处只是"放弃等待"，线程仍在跑（Python 无法强杀线程）。
        # 这正是需要 docker 后端的原因——容器可以真正被杀掉。
        return {"ok": False, "stdout": buf.getvalue()[:MAX_OUTPUT], "result": None,
                "backend": "thread", "killed": False,
                "error": f"执行超时（>{timeout}s）；注意：进程内线程无法强制终止，"
                         f"建议启用 Docker 沙箱后端"}

    out = buf.getvalue()
    if len(out) > MAX_OUTPUT:
        out = out[:MAX_OUTPUT] + "\n…（输出已截断）"
    res = holder.get("result")
    if isinstance(res, str) and len(res) > MAX_OUTPUT:
        res = res[:MAX_OUTPUT] + "…（已截断）"
    return {"ok": bool(holder.get("ok")), "stdout": out, "result": res,
            "backend": "thread", "killed": True, "error": holder.get("error", "")}


# ---------------------------------------------------------------------------
# 3. docker 后端：容器强隔离
# ---------------------------------------------------------------------------
_DOCKER_CACHE: Dict[str, Any] = {"ts": 0.0, "ok": False, "why": ""}
_DOCKER_TTL = 60.0  # 秒；避免每次求解都 fork 一次 docker info


def docker_available(force: bool = False) -> Tuple[bool, str]:
    """检测 Docker 是否可用。结果缓存 60 秒（守护进程探测有开销）。"""
    now = time.time()
    if not force and now - _DOCKER_CACHE["ts"] < _DOCKER_TTL:
        return _DOCKER_CACHE["ok"], _DOCKER_CACHE["why"]
    ok, why = False, ""
    exe = shutil.which("docker")
    if not exe:
        why = "未找到 docker 命令"
    else:
        try:
            p = subprocess.run([exe, "info", "--format", "{{.ServerVersion}}"],
                               capture_output=True, text=True, timeout=10)
            if p.returncode == 0 and p.stdout.strip():
                ok = True
                why = f"Docker {p.stdout.strip()}"
            else:
                why = "Docker 守护进程未运行"
        except Exception as e:  # noqa: BLE001
            why = f"Docker 探测失败：{type(e).__name__}"
    _DOCKER_CACHE.update(ts=now, ok=ok, why=why)
    return ok, why


def docker_command(image: str, timeout: float, memory: str = "128m",
                   cpus: str = "0.5", user: str = "65534:65534",
                   network: str = "none") -> List[str]:
    """构造 `docker run` 命令（纯函数，便于单测）。

    隔离要点：
      --rm                        一次性容器，退出即销毁
      -i                          代码经 stdin 传入，不落盘、不挂载卷
      --network=none              无网络（外网与内网都不可达）
      --read-only                 根文件系统只读
      --cap-drop=ALL              去掉所有 Linux capabilities
      --security-opt no-new-privileges   禁止提权
      --pids-limit=64             防 fork 炸弹
      --memory / --cpus           资源上限，防 CPU/内存耗尽
      --user                      非 root 运行
      timeout <n> python -I -B -  双层超时：容器内 timeout + 容器外 subprocess timeout
    """
    secs = max(1, int(round(float(timeout))))
    cmd = ["docker", "run", "--rm", "-i",
           f"--network={network}", "--read-only",
           "--cap-drop=ALL", "--security-opt", "no-new-privileges",
           "--pids-limit=64",
           f"--memory={memory}", f"--memory-swap={memory}", f"--cpus={cpus}"]
    if user:
        cmd += ["--user", user]
    cmd += [image, "timeout", str(secs), "python", "-I", "-B", "-"]
    return cmd


# 用于从容器 stdout 中取回 `result` 变量的尾缀（容器退出后拿不到内存，只能靠打印）
_RESULT_TAIL = "\n\ntry:\n    __r__ = result\nexcept NameError:\n    __r__ = None\nprint('__RESULT__=' + repr(__r__))\n"
_RESULT_RE = re.compile(r"^__RESULT__=(.*)$", re.MULTILINE)


def _parse_result(stdout: str) -> Tuple[str, Any]:
    """拆分容器输出：剥离 __RESULT__ 行并解析 result 值。"""
    m = list(_RESULT_RE.finditer(stdout or ""))
    if not m:
        return stdout, None
    last = m[-1]
    body = (stdout[:last.start()] + stdout[last.end():]).rstrip()
    raw = last.group(1).strip()
    try:
        import ast
        return body, ast.literal_eval(raw)
    except Exception:  # noqa: BLE001
        return body, raw


def run_docker_sandbox(code: str, timeout: float = DEFAULT_TIMEOUT,
                       image: str = "python:3.11-slim", memory: str = "128m",
                       cpus: str = "0.5") -> Dict[str, Any]:
    """在一次性容器中执行代码。

    返回 {ok, stdout, result, error, backend:"docker", exit_code}。
    """
    ok, errs = static_check(code, relaxed=True)
    if not ok:
        return {"ok": False, "stdout": "", "result": None, "backend": "docker",
                "error": "静态安全检查未通过：" + "；".join(errs)}

    avail, why = docker_available()
    if not avail:
        return {"ok": False, "stdout": "", "result": None, "backend": "docker",
                "error": f"Docker 不可用（{why}）"}

    cmd = docker_command(image, timeout, memory=memory, cpus=cpus)
    payload = (code or "").rstrip() + _RESULT_TAIL
    # 容器外再包一层超时：比容器内 timeout 多 15 秒，覆盖镜像拉取/启动开销
    outer = float(timeout) + 15.0
    try:
        p = subprocess.run(cmd, input=payload, capture_output=True,
                           text=True, timeout=outer)
    except subprocess.TimeoutExpired:
        return {"ok": False, "stdout": "", "result": None, "backend": "docker",
                "error": f"容器执行超时（>{outer}s），已放弃"}
    except FileNotFoundError:
        return {"ok": False, "stdout": "", "result": None, "backend": "docker",
                "error": "未找到 docker 命令"}

    stdout, stderr = p.stdout or "", p.stderr or ""
    body, result = _parse_result(stdout)
    if len(body) > MAX_OUTPUT:
        body = body[:MAX_OUTPUT] + "\n…（输出已截断）"
    if p.returncode != 0:
        tail = (stderr.strip().splitlines() or [""])[-1][:300]
        return {"ok": False, "stdout": body, "result": result, "backend": "docker",
                "exit_code": p.returncode,
                "error": f"容器内执行失败（exit={p.returncode}）：{tail}"}
    return {"ok": True, "stdout": body, "result": result, "backend": "docker",
            "exit_code": 0, "error": stderr[:300]}


# ---------------------------------------------------------------------------
# 4. 统一入口
# ---------------------------------------------------------------------------
def run_code(code: str, backend: str = "auto", timeout: float = DEFAULT_TIMEOUT,
             image: str = "python:3.11-slim", memory: str = "128m",
             cpus: str = "0.5") -> Dict[str, Any]:
    """按后端执行代码。

    backend: "thread"（进程内受限）/ "docker"（容器隔离）/ "auto"（优先 docker，不可用回退 thread）。
    返回值中始终带 `backend` 字段；回退时额外带 `fallback_reason`。
    """
    backend = (backend or "auto").lower()
    if backend == "docker":
        return run_docker_sandbox(code, timeout=timeout, image=image,
                                  memory=memory, cpus=cpus)
    if backend == "thread":
        return run_thread_sandbox(code, timeout=timeout)
    # auto
    avail, why = docker_available()
    if avail:
        r = run_docker_sandbox(code, timeout=timeout, image=image,
                               memory=memory, cpus=cpus)
        if r.get("ok") or r.get("exit_code") is not None:
            return r  # 容器真的跑起来了（即便代码报错），不再回退
        r["fallback_reason"] = f"Docker 执行失败（{r.get('error','')}），已回退进程内沙箱"
        fallback = run_thread_sandbox(code, timeout=timeout)
        fallback["fallback_reason"] = r["fallback_reason"]
        return fallback
    r = run_thread_sandbox(code, timeout=timeout)
    r["fallback_reason"] = f"Docker 不可用（{why}），使用进程内受限沙箱"
    return r


def sandbox_info() -> Dict[str, Any]:
    """返回沙箱能力信息（供 /health 与前端展示）。"""
    avail, why = docker_available()
    return {
        "docker_available": avail,
        "docker_reason": why,
        "docker_cli": bool(shutil.which("docker")),
        "backends": ["thread", "docker", "auto"],
    }
