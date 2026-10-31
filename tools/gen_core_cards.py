"""冷启动：生成核心层知识卡到 sample_data/cards/。

用法：
    PYTHONPATH=. .venv/Scripts/python.exe tools/gen_core_cards.py

说明：
- 本脚本内置的是**人工撰写并审核过**的示范卡（reviewed: true）。
- 每张卡含 定义/原理/例子/代码/复杂度/常见误区/来源(含许可证)，格式见 docs/知识卡模板.md。
- 需要扩充时：复制模板写卡 → 把 reviewed 置为 false → 人工抽检通过后再改 true。
  （检索会优先引用 reviewed=true 的卡片，未审核卡只作补充。）
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "sample_data" / "cards"

CARDS: dict[str, str] = {}

CARDS["tcp-three-way-handshake.md"] = """---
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
"""

CARDS["subnet-cidr.md"] = """---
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
"""

CARDS["deadlock-four-conditions.md"] = """---
id: deadlock-four-conditions
type: card
title: 死锁的四个必要条件
subject: 操作系统
difficulty: 基础
reviewed: true
version: 2026-10
complexity: 不适用
key_points:
  - 互斥：资源一次只能被一个进程占有
  - 占有且等待：已持有资源的进程又申请新资源
  - 不可抢占：资源不能被强行剥夺
  - 循环等待：存在进程—资源的环形等待链
common_mistakes:
  - 把四个条件当成"充分条件"（它们是必要非充分，四者同时成立才可能死锁）
  - 认为破坏任意一个条件即可完全避免死锁（破坏其一可预防该类死锁，但有副作用）
  - 混淆死锁预防、避免（银行家算法）、检测与恢复
sources:
  - type: 开放教材
    title: Operating Systems: Three Easy Pieces (OSTEP)
    url: https://pages.cs.wisc.edu/~remzi/OSTEP/
    license: CC BY-NC-SA 4.0
---

# 死锁的四个必要条件

## 定义
死锁指多个进程因竞争资源而相互等待，若无外力作用都无法推进。发生死锁必须**同时**满足四个条件。

## 四个条件
1. **互斥**：资源一次只能被一个进程使用。
2. **占有且等待**：进程已持有至少一个资源，又申请被其他进程占有的资源。
3. **不可抢占**：资源只能由持有者主动释放，不能被抢占。
4. **循环等待**：存在进程等待环，P1 等 P2 的资源，P2 等 P1 的。

## 应对策略
| 策略 | 做法 | 代价 |
| --- | --- | --- |
| 预防 | 破坏四个条件之一（如一次性申请全部资源） | 资源利用率低 |
| 避免 | 银行家算法，动态判断是否进入不安全状态 | 需预知最大需求 |
| 检测恢复 | 定期检测资源分配图是否有环，有则撤销/回滚 | 实现复杂 |
| 忽略 | 假定不会发生（多数通用 OS 的选择） | 可能发生死锁 |

## 代码示意（按序申请避免循环等待）
```python
# 所有线程统一按 lock 的 id 升序申请，破坏"循环等待"
def transfer(a, b):
    first, second = sorted([a, b], key=id)
    with first.lock:
        with second.lock:
            a.balance -= 1
            b.balance += 1
```

## 常见误区
- 认为"四个条件成立就一定死锁"——准确说是**可能**死锁。
- 认为银行家算法能"消除"死锁——它只是避免进入不安全状态，且要求已知最大需求。
"""

CARDS["process-vs-thread.md"] = """---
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
"""

CARDS["bplus-tree.md"] = """---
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
"""

CARDS["normalization-1nf-2nf-3nf.md"] = """---
id: normalization-1nf-2nf-3nf
type: card
title: 数据库范式（1NF/2NF/3NF）
subject: 数据库
difficulty: 基础
reviewed: true
version: 2026-10
complexity: 不适用
key_points:
  - 1NF：属性不可再分，消除重复组
  - 2NF：在 1NF 基础上消除非主属性对候选键的部分函数依赖
  - 3NF：在 2NF 基础上消除非主属性对候选键的传递函数依赖
  - 目标：减少冗余，避免插入/删除/更新异常
common_mistakes:
  - 认为范式越高越好（过高范式增加 join 开销，实践中常反范式化）
  - 混淆部分依赖与传递依赖
  - 认为 3NF 一定消除所有冗余（BCNF 处理主属性对候选键的依赖）
sources:
  - type: 自建
    title: 本项目自行撰写（非复制），以 Wikipedia 数据库规范化条目交叉验证
    url: https://en.wikipedia.org/wiki/Database_normalization
    license: CC BY-SA 4.0
---

# 数据库范式（1NF / 2NF / 3NF）

## 定义
范式是关系模式设计的规范化标准，逐级消除数据冗余与操作异常。

## 各级范式
- **1NF**：每个属性都是不可再分的原子值。反例：一个字段里存 `"张三,李四"`。
- **2NF**：满足 1NF，且每个非主属性**完全**依赖于候选键（消除部分依赖）。
  例：选课表 `(学号, 课程号) → 姓名, 学分`，姓名只依赖学号 → 部分依赖，应拆分为学生表与选课表。
- **3NF**：满足 2NF，且非主属性不**传递**依赖于候选键。
  例：`学号 → 系号 → 系主任`，系主任传递依赖学号 → 应拆出系表。

## 为什么要规范化
| 异常 | 表现 |
| --- | --- |
| 插入异常 | 还没有学生时无法插入一个新系的信息 |
| 删除异常 | 删除最后一个学生，连带把系信息也删掉了 |
| 更新异常 | 系主任改名需修改多行，易不一致 |

## 常见误区
- **范式越高越好**：错。高范式意味着更多表与 join，读性能下降；OLAP/报表场景常刻意反范式化。
- **3NF 没有冗余**：3NF 未处理主属性之间的依赖，BCNF 才进一步处理。
"""

CARDS["quicksort-complexity.md"] = """---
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
"""

CARDS["hash-table-collision.md"] = """---
id: hash-table-collision
type: card
title: 哈希表与冲突处理
subject: 数据结构
difficulty: 基础
reviewed: true
version: 2026-10
complexity: 平均 O(1) 查找/插入，最坏 O(n)
key_points:
  - 冲突指不同键映射到同一桶
  - 链地址法：冲突元素挂链表（Java 8+ 链表过长转红黑树）
  - 开放地址法：线性探测/二次探测/双散列
  - 负载因子 α = n/m，超过阈值需扩容再散列
common_mistakes:
  - 认为哈希表查找严格 O(1)（是均摊期望 O(1)，最坏 O(n)）
  - 忽略负载因子（α 过大冲突激增，性能急剧下降）
  - 认为开放地址法删除元素直接置空即可（需墓碑标记，否则探测链断裂）
sources:
  - type: 开放教材
    title: Open Data Structures
    url: https://opendatastructures.org/
    license: CC BY
  - type: 官方文档
    title: Python dict 实现说明（CPython 开发者指南）
    url: https://devguide.python.org/internals/garbage-collector/
    license: PSF
---

# 哈希表与冲突处理

## 定义
哈希表通过散列函数把键映射到数组下标，实现平均 O(1) 的查找。**冲突**指不同键被映射到同一个位置。

## 两种主流冲突处理
1. **链地址法（拉链）**：每个桶挂一个链表/红黑树，冲突元素追加其中。实现简单，删除方便。
2. **开放地址法**：冲突时按探测序列找下一个空位——线性探测（`h+i`）、二次探测（`h+i^2`）、双散列。
   删除时必须做**墓碑标记**，否则会把后续的探测链截断。

## 负载因子与扩容
负载因子 α = 元素数 / 桶数。α 越大冲突概率越高。
通常 α 超过 0.7~0.75 就扩容（一般翻倍）并**再散列**所有元素，这是一次 O(n) 操作，但均摊后仍是 O(1)。

## 复杂度
| 操作 | 平均 | 最坏 |
| --- | --- | --- |
| 查找 | O(1) | O(n)（全部冲突） |
| 插入 | O(1)（均摊，含扩容） | O(n) |

## 常见误区
- **"哈希表查找是 O(1)"**：准确说是**均摊期望** O(1)，前提是散列函数分布均匀、负载因子受控。
- **开放地址法直接删除**：错误，必须用墓碑标记，否则探测链断裂导致后续元素找不到。
"""


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, content in CARDS.items():
        (OUT / name).write_text(content.lstrip(), encoding="utf-8")
    print(f"已生成 {len(CARDS)} 张核心层知识卡 → {OUT}")
    for name in CARDS:
        print("  ·", name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
