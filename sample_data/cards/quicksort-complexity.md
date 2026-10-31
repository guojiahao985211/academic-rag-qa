---
id: quicksort-complexity
type: card
title: 快速排序的时间复杂度
subject: 算法
difficulty: 基础
reviewed: true
version: 2026-10
complexity: 平均 O(n log n)，最坏 O(n^2)，空间 O(log n)（递归栈）
key_points:
  - 分治：选基准 pivot，分区使左小右大，递归两侧
  - 平均 O(n log n)；基准总是取到最值时退化为 O(n^2)
  - 原地分区，额外空间为递归栈 O(log n)（最坏 O(n)）
  - 随机化基准或三数取中可把退化概率降到极低
common_mistakes:
  - 认为快排最坏也是 O(n log n)
  - 认为快排是稳定排序（它不是）
  - 忽略小数组时插入排序更快（工程实现常混合使用）
sources:
  - type: 课件/课程资料
    title: MIT OCW 6.006 Introduction to Algorithms
    url: https://ocw.mit.edu/courses/6-006-introduction-to-algorithms-spring-2020/
    license: CC BY-NC-SA 4.0
  - type: 开放教材
    title: Open Data Structures
    url: https://opendatastructures.org/
    license: CC BY
---

# 快速排序的时间复杂度

## 定义
快速排序是分治排序算法：选取基准 pivot，把数组分区为"小于 pivot"与"大于 pivot"两部分，再递归排序两侧。

## 复杂度推导
- 递归式：`T(n) = T(k) + T(n-k-1) + O(n)`，其中 O(n) 是分区代价。
- **最好/平均**：每次划分大致均衡 → 递归深度 O(log n)，每层 O(n) → **O(n log n)**。
- **最坏**：每次取到最大/最小值作基准 → 递归深度 O(n) → **O(n^2)**（如已排序数组取首元素为 pivot）。
- **空间**：原地分区，额外空间为递归栈，平均 O(log n)、最坏 O(n)。

## 代码
```python
import random

def quicksort(a):
    if len(a) <= 1:
        return a
    pivot = a[random.randrange(len(a))]      # 随机化基准，避免有序输入退化
    left  = [x for x in a if x < pivot]
    mid   = [x for x in a if x == pivot]
    right = [x for x in a if x > pivot]
    return quicksort(left) + mid + quicksort(right)
```

## 常见误区
- **"快排总是 O(n log n)"**：只有在基准选取合理时成立；已排序输入 + 首元素基准会退化到 O(n^2)。
- **"快排稳定"**：不是。相等元素的相对顺序可能改变；稳定排序应选归并排序。
- **"快排一定比归并快"**：快排常数小、原地，但归并稳定且最坏仍是 O(n log n)；工程上常按场景混合。
