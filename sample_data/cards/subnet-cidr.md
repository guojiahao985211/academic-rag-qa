---
id: subnet-cidr
type: card
title: 子网划分与 CIDR
subject: 计算机网络
difficulty: 基础
reviewed: true
version: 2026-10
complexity: 不适用
key_points:
  - CIDR 用 a.b.c.d/n 表示，前 n 位为网络号
  - 子网掩码与 IP 按位与得到网络号
  - 主机位全 0 是网络地址，全 1 是广播地址，故可用主机数 = 2^h - 2
  - 私有地址段：10/8、172.16/12、192.168/16
common_mistakes:
  - 忘记减去网络地址与广播地址（可用主机数是 2^h-2，不是 2^h）
  - 把 /24 一律当成 254 台可用（/24 确实为 254，但 /30 只有 2 台）
  - 混淆子网掩码与通配符掩码
sources:
  - type: RFC
    title: RFC 4632 Classless Inter-domain Routing (CIDR)
    url: https://www.rfc-editor.org/rfc/rfc4632
    license: IETF Trust
  - type: RFC
    title: RFC 1918 Address Allocation for Private Internets
    url: https://www.rfc-editor.org/rfc/rfc1918
    license: IETF Trust
---

# 子网划分与 CIDR

## 定义
CIDR（无类域间路由）用 `IP/前缀长度` 表示网络，前缀长度 n 指明网络号位数，取代了早期的 A/B/C 分类地址。

## 原理
- 子网掩码：前 n 位为 1，其余为 0。例如 /24 → 255.255.255.0。
- 网络号 = IP 与掩码按位与。
- 主机位数 h = 32 - n，可用主机数 = 2^h - 2（去掉网络地址与广播地址）。

## 例子
```text
192.168.1.0/24  掩码 255.255.255.0  主机位 8  可用 254 台
192.168.1.0/26  掩码 255.255.255.192 主机位 6  可用 62 台
10.0.0.0/8      掩码 255.0.0.0      主机位 24 可用 16777214 台
```

## 常见误区
- 把 `2^h` 当成可用主机数，忽略网络地址与广播地址。
- 认为子网划分能"增加"地址总数——它只改变分配粒度，不增加总量。
