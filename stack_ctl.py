#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""毕业设计 RAG 助手：一键启动 / 停止（宿主代理 + Docker 栈）。

背景：容器内 NAT 出口直连 DeepSeek 不稳，故让容器经宿主运行的 CONNECT 隧道代理
（host_proxy.py）借道宿主 WARP 出口访问大模型。本脚本把"启动代理 + docker compose up -d"
封装成一步，避免每次手动先起代理再起栈。

用法（在仓库根目录执行）：
    python stack_ctl.py up        # 若代理未运行则启动；随后拉起 rag-api / rag-web
    python stack_ctl.py down      # 停止容器，并关闭宿主代理
    python stack_ctl.py status    # 查看容器与代理状态
    python stack_ctl.py restart   # down 后 up
"""
from __future__ import annotations

import os
import socket
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
PROXY_PORT = 8899
PROXY_HOST = "0.0.0.0"
PROXY_PID_FILE = os.path.join(ROOT, ".proxy.pid")
PROXY_LOG = os.path.join(ROOT, "host_proxy.log")


def _docker_exe() -> str:
    # 优先用 PATH 里的 docker；否则回退到本机已知的 Docker Desktop 路径
    from shutil import which

    found = which("docker")
    if found:
        return found
    candidate = r"F:\Program Files\Docker\resources\bin\docker.exe"
    if os.path.exists(candidate):
        return candidate
    return "docker"


def _proxy_running() -> bool:
    try:
        with socket.create_connection(("127.0.0.1", PROXY_PORT), timeout=1):
            return True
    except OSError:
        return False


def _start_proxy() -> None:
    if _proxy_running():
        print(f"[stack_ctl] 代理已在 127.0.0.1:{PROXY_PORT} 运行，跳过启动。")
        return
    proxy_py = os.path.join(ROOT, "host_proxy.py")
    if not os.path.exists(proxy_py):
        print(f"[stack_ctl] 未找到 host_proxy.py（{proxy_py}），无法启动代理。", file=sys.stderr)
        return
    py = sys.executable
    log_f = open(PROXY_LOG, "ab", buffering=0)
    # Windows 下用 DETACHED_PROCESS 让代理脱离本脚本独立存活；
    # 其他平台用 start_new_session=True。
    kwargs = dict(stdout=log_f, stderr=log_f)
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(
            subprocess, "CREATE_NEW_PROCESS_GROUP", 0
        )
    else:
        kwargs["start_new_session"] = True
    proc = subprocess.Popen([py, proxy_py, "--port", str(PROXY_PORT)], **kwargs)
    # 记录 PID 以便 down 时精准关闭
    try:
        with open(PROXY_PID_FILE, "w", encoding="utf-8") as f:
            f.write(str(proc.pid))
    except Exception:
        pass
    # 等代理监听起来
    for _ in range(20):
        if _proxy_running():
            print(f"[stack_ctl] 宿主代理已启动（PID={proc.pid}，日志 {PROXY_LOG}）。")
            return
        time.sleep(0.5)
    print("[stack_ctl] 警告：代理进程已拉起，但 10s 内未检测到端口监听，请检查 host_proxy.log。")


def _stop_proxy() -> None:
    pid = None
    if os.path.exists(PROXY_PID_FILE):
        try:
            with open(PROXY_PID_FILE, encoding="utf-8") as f:
                pid = int(f.read().strip())
        except Exception:
            pid = None
    if pid:
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(pid), "/F"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            import signal
            try:
                os.kill(pid, signal.SIGTERM)
            except Exception:
                pass
        try:
            os.remove(PROXY_PID_FILE)
        except Exception:
            pass
        print(f"[stack_ctl] 已关闭宿主代理（PID={pid}）。")
    elif _proxy_running():
        print("[stack_ctl] 代理在运行但无 PID 记录，请手动结束 127.0.0.1:%d。" % PROXY_PORT)
    else:
        print("[stack_ctl] 代理未运行，无需关闭。")


def _compose(*args: str) -> int:
    docker = _docker_exe()
    cmd = [docker, "compose", "-f", os.path.join(ROOT, "docker-compose.yml"), *args]
    return subprocess.call(cmd, cwd=ROOT)


def cmd_up() -> int:
    _start_proxy()
    print("[stack_ctl] 拉起 Docker 栈（rag-api / rag-web）...")
    return _compose("up", "-d")


def cmd_down() -> int:
    rc = _compose("down")
    _stop_proxy()
    return rc


def cmd_status() -> int:
    _compose("ps")
    state = "运行中" if _proxy_running() else "未运行"
    print(f"[stack_ctl] 宿主代理（127.0.0.1:{PROXY_PORT}）：{state}")
    return 0


def main() -> int:
    if len(sys.argv) < 2 or sys.argv[1] not in ("up", "down", "status", "restart"):
        print(__doc__)
        return 2
    action = sys.argv[1]
    if action == "up":
        return cmd_up()
    if action == "down":
        return cmd_down()
    if action == "status":
        return cmd_status()
    if action == "restart":
        cmd_down()
        time.sleep(2)
        return cmd_up()


if __name__ == "__main__":
    raise SystemExit(main())
