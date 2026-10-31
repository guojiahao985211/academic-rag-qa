---
id: bplus-tree
type: card
title: B+ 树索引
subject: 数据库
difficulty: 中级
reviewed: true
version: 2026-10
complexity: 查找/插入/删除均为 O(log_m N)，m 为阶数
key_points:
  - 内部节点只存键值不存数据，叶子节点存全部数据并用链表相连
  - 所有查询都落到叶子层，查询路径等长、性能稳定
  - 叶子链表天然支持范围扫描
  - 高扇出（m 大）使树高很低，通常 3~4 层即可容纳千万级记录
common_mistakes:
  - 认为 B+ 树叶子不相连（相连正是它适合范围查询的原因）
  - 认为 B 树与 B+ 树等价（B 树的数据分布在所有节点，B+ 树只在叶子）
  - 忽略"高扇出降低树高"才是数据库选 B+ 树的核心原因
sources:
  - type: 开放教材
    title: Open Data Structures（B-Tree 章节）
    url: https://opendatastructures.org/
    license: CC BY
  - type: 课件/课程资料
    title: MIT OCW 6.830 Database Systems
    url: https://ocw.mit.edu/courses/6-830-database-systems-fall-2010/
    license: CC BY-NC-SA 4.0
---

# B+ 树索引

## 定义
B+ 树是数据库中最常用的索引结构：一棵多路平衡搜索树，**内部节点仅存键值用于导航，全部数据记录存放在叶子节点，且叶子节点之间用链表串联**。

## 原理
- 阶数 m（一个节点最多 m 个孩子）很大，例如一个 16KB 页可存数百个键 → 树高极低。
- 树高 h ≈ log_m N。N = 1 千万、m = 500 时，h ≈ 3，即最多 3 次磁盘 IO。
- 插入导致节点溢出时分裂；删除导致低于半满时合并或与兄弟借键。

## 为什么数据库偏爱 B+ 树
1. **高扇出 → 树矮 → 磁盘 IO 次数少**（磁盘 IO 是主要代价）。
2. 查询路径等长，性能可预测。
3. 叶子链表使 `BETWEEN`、范围扫描只需顺序遍历，无需回溯树。

## 复杂度
查找、插入、删除均为 **O(log_m N)**，且因 m 很大，实际树高通常不超过 4。

## 常见误区
- 把 B+ 树与二叉搜索树类比复杂度：B+ 树的优势在"降低 IO 次数"而非比较次数。
- 认为索引越多越好：每个索引都是一棵树，会增加写放大与存储开销。
