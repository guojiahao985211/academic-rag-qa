# TCP 传输控制协议（IETF RFC 793）

> **专业来源（务必备注）**
> - 来源机构：IETF / RFC Editor（互联网工程任务组 / RFC 官方发布机构）
> - 来源性质：国际官方标准文档（Request for Comments）
> - 原始链接：https://www.rfc-editor.org/info/rfc793/
> - 标准编号：RFC 793，1981 年 9 月，编辑 Jon Postel（为 DARPA 准备）
> - 获取日期：2026-10-14
> - 说明：依据 RFC 793 官方规范整理；TCP 后续更新见 RFC 1122、RFC 3168、RFC 6093、RFC 6528。正式引用请以 RFC 官方链接为准。

## TCP 是什么
根据 RFC 793，TCP 是一种"高度可靠的主机到主机协议"，用于分组交换计算机网络及其互联系统；它是面向连接、端到端可靠（connection-oriented, end-to-end reliable）的协议，为独立但互联的主机上的进程对之间提供可靠的进程间通信。

## 目的
RFC 793 明确指出：TCP 的主要目的，是在多网络环境下为成对的进程提供"可靠且可确保安全性的逻辑电路（连接）服务"，它建立在可能不可靠的底层互联网通信子系统之上，通过自身机制屏蔽底层错误。

## 关键特征（官方定义）
- 可靠性（Reliable）：能从损坏、丢失、重复或乱序交付中恢复；通过对每个发送的八位组分配序列号（Sequence Number）并要求接收方发送正向确认（ACK），超时未确认则重传。
- 错误检查（Error-checking）：每个段（segment）都带校验和（Checksum），覆盖伪头部（pseudo header）以防误路由，接收端校验后丢弃受损段。
- 面向连接（Connection-oriented）：通过初始化并维护状态信息（含 socket、序列号、窗口大小，即 TCB）建立连接；使用三次握手（three-way handshake）避免错误连接初始化，关闭时用 FIN 标志交换。
- 字节流（Byte-stream）：传输连续的八位组流，发送方打包成段，逻辑上不提供记录边界。
- 全双工（Full Duplex）：连接可双向同时传输数据。
- 流控制（Flow Control）：接收方通过每个 ACK 返回窗口（Window）指示当前可接受字节数，以制约发送方速率。
- 多路复用（Multiplexing）：通过端口（Ports）与套接字（Sockets）允许单一主机多进程同时通信。
- 健壮性原理（Robustness Principle）："对自己所做要保守，对接受他人的要宽容"。
