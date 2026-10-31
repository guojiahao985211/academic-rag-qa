"""沙箱后端测试：静态检查两档规则 + Docker 命令构造 + 优雅回退。

运行：PYTHONPATH=. .venv/Scripts/python.exe tests/test_sandbox.py
（Docker 守护进程未运行时也能全部通过——验证的正是"回退不崩"）
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag_core.sandbox import (  # noqa: E402
    RELAXED_PATTERNS, STRICT_PATTERNS, _parse_result, docker_available,
    docker_command, run_code, run_docker_sandbox, run_thread_sandbox,
    sandbox_info, static_check,
)


def ok(cond, msg):
    if not cond:
        raise AssertionError(msg)
    print(f"  ✅ {msg}")


def test_static_check():
    print("\n[1] 静态检查：严格档（进程内）")
    bad = "import os\nresult = os.getcwd()"
    passed, why = static_check(bad, relaxed=False)
    ok(not passed, "严格档拒绝 import（进程内必须禁 import）")

    for code, name in [
        ("while True:\n    pass", "无限循环 while True"),
        ("while 1:\n    pass", "无限循环 while 1"),
        ("result = eval('1+1')", "eval"),
        ("open('a.txt')", "文件操作"),
    ]:
        passed, _ = static_check(code, relaxed=False)
        ok(not passed, f"严格档拒绝：{name}")

    print("\n[2] 静态检查：宽松档（容器隔离）")
    passed, _ = static_check("import math\nprint(math.sqrt(2))", relaxed=True)
    ok(passed, "宽松档允许标准库（容器内 import math 可用）")
    for code, name in [
        ("import subprocess", "子进程"),
        ("import socket", "网络"),
        ("import shutil", "文件删除类模块"),
        ("import os\nos.system('ls')", "os.system"),
    ]:
        passed, _ = static_check(code, relaxed=True)
        ok(not passed, f"宽松档仍拒绝：{name}")
    ok(len(RELAXED_PATTERNS) < len(STRICT_PATTERNS),
       f"宽松规则数（{len(RELAXED_PATTERNS)}）< 严格规则数（{len(STRICT_PATTERNS)}）")


def test_thread_backend():
    print("\n[3] thread 后端")
    r = run_thread_sandbox("result = sum(range(1, 11))\nprint('sum done')")
    ok(r["ok"] is True and r["result"] == 55, "执行正确并取回 result=55")
    ok("sum done" in r["stdout"], "stdout 被捕获")
    ok(r["backend"] == "thread", "backend 字段为 thread")

    r = run_thread_sandbox("import os")
    ok(r["ok"] is False and "静态安全" in r["error"], "危险代码在执行前被拒")


def test_docker_command():
    print("\n[4] Docker 命令构造（纯函数，无需守护进程）")
    cmd = docker_command("python:3.11-slim", 3.0, memory="128m", cpus="0.5")
    ok(cmd[0] == "docker" and "run" in cmd, "docker run 开头")
    for flag in ("--rm", "-i", "--network=none", "--read-only", "--cap-drop=ALL",
                 "--security-opt", "no-new-privileges", "--pids-limit=64"):
        ok(flag in cmd, f"含隔离参数：{flag}")
    ok("--memory=128m" in cmd and "--cpus=0.5" in cmd, "资源上限已设置")
    ok("--user" in cmd, "以非 root 运行（--user）")
    ok(cmd[-4:] == ["python", "-I", "-B", "-"], "程序经 stdin 传入（python -I -B -），不落盘")
    ok("timeout" in cmd and "3" in cmd, "容器内 timeout 兜底")
    print("    " + " ".join(cmd))


def test_parse_result():
    print("\n[5] 容器输出解析")
    out, val = _parse_result("step1\nstep2\n__RESULT__=55")
    ok(val == 55 and out == "step1\nstep2", "解析出 result 并剥离标记行")
    out, val = _parse_result("a\n__RESULT__=[1, 2]\nb")
    ok(val == [1, 2], "列表型 result 也解析正确")
    out, val = _parse_result("no marker here")
    ok(val is None, "无标记时 result 为 None（不误报）")


def test_graceful_fallback():
    print("\n[6] Docker 不可用时的优雅回退")
    avail, why = docker_available()
    info = sandbox_info()
    ok(isinstance(avail, bool) and isinstance(why, str), "探测返回 (bool, str)，不抛异常")
    ok(set(info) >= {"docker_available", "docker_reason", "backends"}, "能力信息字段完整")
    print(f"    本机 Docker：available={avail}（{why}）")

    # 显式 docker 后端但 Docker 不可用 → 明确报错，不静默改行为
    r = run_code("result = 1+1", backend="docker")
    if not avail:
        ok(r["ok"] is False and "Docker 不可用" in (r.get("error") or ""),
           "docker 后端不可用时明确报错（不假装执行成功）")
    else:
        ok(True, f"本机 Docker 可用，实际执行结果 ok={r.get('ok')}")

    # auto 后端：无论 Docker 是否可用，都必须给出结果或明确错误，绝不抛异常
    r = run_code("result = 2*21", backend="auto")
    ok(r["backend"] in ("docker", "thread"), f"auto 后端选到了一个实现：{r['backend']}")
    if not avail:
        ok(r["backend"] == "thread" and "fallback_reason" in r,
           "不可用时回退 thread 并写明原因")
        ok(r["ok"] is True and r["result"] == 42, "回退后仍能正确执行（2*21=42）")


def main():
    print("=" * 70)
    print("沙箱后端测试（静态检查 / Docker 命令 / 回退）")
    print("=" * 70)
    test_static_check()
    test_thread_backend()
    test_docker_command()
    test_parse_result()
    test_graceful_fallback()
    print("\n" + "=" * 70)
    print("✅ 沙箱后端全部测试通过")
    print("=" * 70)


if __name__ == "__main__":
    main()
