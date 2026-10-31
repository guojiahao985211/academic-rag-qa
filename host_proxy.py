#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""极简 HTTP CONNECT 隧道代理（零第三方依赖）。

用途：让 Docker 容器借道宿主机的出网路径（含 Cloudflare WARP 隧道）访问外网大模型，
解决容器内直连 DeepSeek 偶发挂起 / 大响应超时的问题。

原理：容器内 requests 设置 HTTPS_PROXY=http://host.docker.internal:8899 后，
对 https 目标会先发 CONNECT 给本代理；本代理在**宿主机网络栈**（已走 WARP）上
建立到 api.deepseek.com:443 的真实连接并双向转发，从而复用宿主机的可靠出口。

用法：
    python host_proxy.py --port 8899
容器侧（docker-compose.yml 的 api/web 服务 environment 中）：
    HTTP_PROXY: http://host.docker.internal:8899
    HTTPS_PROXY: http://host.docker.internal:8899
    NO_PROXY: localhost,127.0.0.1
"""
from __future__ import annotations

import argparse
import socket
import threading


import os
_DEBUG = os.getenv("HP_DEBUG") == "1"


def _pipe(src: socket.socket, dst: socket.socket, label: str) -> None:
    """持续把 src 的数据转发到 dst，直到 src 关闭（EOF）。"""
    total = 0
    try:
        while True:
            data = src.recv(65536)
            if not data:
                break
            dst.sendall(data)
            total += len(data)
        if _DEBUG:
            print(f"[hp] {label} EOF after {total}B", flush=True)
    except Exception as e:
        if _DEBUG:
            print(f"[hp] {label} err after {total}B: {e}", flush=True)
    finally:
        if _DEBUG:
            print(f"[hp] {label} done total={total}B", flush=True)


def _handle(client: socket.socket) -> None:
    try:
        client.settimeout(120)
        head = b""
        while b"\r\n\r\n" not in head:
            chunk = client.recv(4096)
            if not chunk:
                return
            head += chunk
            if len(head) > 65536:
                return
        header = head.split(b"\r\n\r\n", 1)[0]
        first = header.split(b"\r\n", 1)[0].decode("latin1")
        parts = first.split()
        if len(parts) < 2 or parts[0].upper() != "CONNECT":
            client.sendall(b"HTTP/1.1 405 Method Not Allowed\r\n\r\n")
            return
        host, port = parts[1].rsplit(":", 1)
        port = int(port)
        try:
            upstream = socket.create_connection((host, port), timeout=120)
        except Exception:
            client.sendall(b"HTTP/1.1 502 Bad Gateway\r\n\r\n")
            return
        upstream.settimeout(120)
        client.sendall(b"HTTP/1.1 200 Connection Established\r\n\r\n")

        # t1: client→upstream（请求方向）；t2: upstream→client（响应方向）。
        # 请求/响应对是半双工的：客户端发完请求后会一直等待响应，不会主动关闭写端，
        # 故 t1 会阻塞在 client.recv 上。等 t2（响应方向）结束后，对 client 的读端
        # 做一次 SHUT_RD，即可让 t1 的 recv 立即返回 EOF 并退出，避免 join 死锁。
        t1 = threading.Thread(target=_pipe, args=(client, upstream, "client->up"), daemon=True)
        t2 = threading.Thread(target=_pipe, args=(upstream, client, "up->client"), daemon=True)
        t1.start()
        t2.start()
        t2.join()
        try:
            client.shutdown(socket.SHUT_RD)
        except Exception:
            pass
        t1.join()
    except Exception:
        pass
    finally:
        for sock in (client, upstream) if "upstream" in dir() else (client,):
            try:
                sock.close()
            except Exception:
                pass


def main() -> None:
    ap = argparse.ArgumentParser(description="Host CONNECT tunnel proxy for Docker containers")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8899)
    args = ap.parse_args()

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((args.host, args.port))
    srv.listen(128)
    print(f"[host_proxy] listening on {args.host}:{args.port} (CONNECT tunnel to host egress)",
          flush=True)
    while True:
        conn, _ = srv.accept()
        threading.Thread(target=_handle, args=(conn,), daemon=True).start()


if __name__ == "__main__":
    main()
