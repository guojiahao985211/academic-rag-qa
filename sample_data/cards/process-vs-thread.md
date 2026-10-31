---
id: process-vs-thread
type: card
title: 进程与线程的区别
subject: 操作系统
difficulty: 基础
reviewed: true
version: 2026-10
complexity: 不适用
key_points:
  - 进程是资源分配的基本单位，线程是 CPU 调度的基本单位
  - 同一进程的线程共享地址空间与文件描述符，各自有独立栈与寄存器上下文
  - 线程切换开销小于进程（无需切换页表）
  - 一个线程崩溃通常导致整个进程退出
common_mistakes:
  - 认为线程不共享堆（线程共享堆与全局变量，独享栈与寄存器）
  - 认为多线程一定更快（GIL 下 Python 的 CPU 密集任务无法并行）
  - 把"协程"等同于线程（协程是用户态调度，切换更轻）
sources:
  - type: 开放教材
    title: Operating Systems: Three Easy Pieces (OSTEP)
    url: https://pages.cs.wisc.edu/~remzi/OSTEP/
    license: CC BY-NC-SA 4.0
  - type: 官方文档
    title: Python threading 文档
    url: https://docs.python.org/3/library/threading.html
    license: PSF
---

# 进程与线程的区别

## 定义
- **进程**：程序的一次执行过程，是操作系统进行资源分配和保护的独立单位，拥有独立虚拟地址空间。
- **线程**：进程内的一个执行流，是 CPU 调度的最小单位，多个线程共享所属进程的资源。

## 对比
| 维度 | 进程 | 线程 |
| --- | --- | --- |
| 地址空间 | 独立 | 共享所属进程的空间 |
| 切换开销 | 大（需切换页表、刷新 TLB） | 小（仅切换栈与寄存器） |
| 通信方式 | IPC（管道/共享内存/信号） | 共享内存 + 锁/条件变量 |
| 独立性 | 一个崩溃不影响其他进程 | 一个崩溃常导致整个进程退出 |

## 例子
```python
import threading

counter = 0
lock = threading.Lock()

def worker():
    global counter
    for _ in range(100000):
        with lock:          # 共享数据必须加锁
            counter += 1

ts = [threading.Thread(target=worker) for _ in range(4)]
[t.start() for t in ts]
[t.join() for t in ts]
print(counter)
```

## 常见误区
- **"线程独享堆"**：错误。线程共享堆、全局变量、打开的文件；独享的是栈、寄存器、程序计数器。
- **"多线程总能提速"**：Python 因 GIL，CPU 密集型多线程无法利用多核，应使用 `multiprocessing`；IO 密集型才适合多线程。
