---
id: tcp-three-way-handshake
type: card
title: TCP 三次握手
subject: 计算机网络
difficulty: 基础
reviewed: true
version: 2026-10
complexity: 不适用
key_points:
  - 第一次：客户端发 SYN，携带初始序列号 ISN(c)
  - 第二次：服务端回 SYN+ACK，确认 ISN(c)+1 并给出 ISN(s)
  - 第三次：客户端回 ACK，确认 ISN(s)+1，连接建立
  - 握手目的是双方同步初始序列号，而非"保证不丢包"
common_mistakes:
  - 误以为三次握手的目的是防止丢包（防丢包靠超时重传与确认机制）
  - 误以为两次就够了（两次无法让服务端确认客户端已收到自己的序列号）
  - 认为握手会传输应用数据（第三次 ACK 可捎带数据，但前两次不携带）
sources:
  - type: RFC
    title: RFC 9293 Transmission Control Protocol
    url: https://www.rfc-editor.org/rfc/rfc9293
    license: IETF Trust
  - type: 开放教材
    title: Computer Networks: A Systems Approach
    url: https://book.systemsapproach.org/
    license: CC BY-NC-SA 4.0
---

# TCP 三次握手

## 定义
TCP 在传输数据前，通信双方通过交换三个报文完成连接建立，并**同步各自的初始序列号（ISN）**。

## 原理
1. 客户端发送 `SYN=1, seq=x`，进入 SYN-SENT。
2. 服务端回复 `SYN=1, ACK=1, seq=y, ack=x+1`，进入 SYN-RCVD。
3. 客户端回复 `ACK=1, seq=x+1, ack=y+1`，双方进入 ESTABLISHED。

之所以是"三次"而非两次：服务端的序列号也需要被客户端确认。两次握手只能让客户端确认服务端的存在，无法让服务端确认客户端已收到自己的 ISN，会导致历史重复连接请求被误建立。

## 代码/报文示意
```text
C -> S: SYN, seq=1000
S -> C: SYN+ACK, seq=5000, ack=1001
C -> S: ACK, seq=1001, ack=5001
```

## 常见误区
- **"三次握手防止丢包"**：错误。可靠性由序列号、确认、超时重传、滑动窗口共同保证。
- **"四次挥手是因为全双工"**：正确。每个方向需单独关闭，故需要四次。
