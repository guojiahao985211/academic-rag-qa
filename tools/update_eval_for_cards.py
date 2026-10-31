"""把「核心层知识卡」纳入评测集口径。

背景：新增 8 张自建知识卡后，同一问题现在可能命中卡片（如 tcp-three-way-handshake.md）
而非原教材片段。卡片是同样正确、甚至更结构化的答案来源，因此应计入 gold_sources。

本脚本做两件事（都会写入 eval_set.json 的 changelog，便于负责人复核）：
  1. 为已有对应卡片的题目，**追加**卡片文件名到 gold_sources（原 gold 保留）；
  2. 新增若干用例，覆盖此前没有对应题目的卡片。

用法：PYTHONPATH=. .venv/Scripts/python.exe tools/update_eval_for_cards.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "eval" / "eval_set.json"

# 题目 id -> 需追加的知识卡文件名（卡片内容确实能回答该题）
APPEND = {
    1: "tcp-three-way-handshake.md",   # TCP 三次握手
    3: "process-vs-thread.md",         # 进程与线程区别
    4: "deadlock-four-conditions.md",  # 死锁四个必要条件
    6: "bplus-tree.md",                # B+ 树索引特点
    8: "quicksort-complexity.md",      # 快排平均时间复杂度
    14: "tcp-three-way-handshake.md",  # RFC 793 三次握手目的
    32: "tcp-three-way-handshake.md",  # TCP 状态机出处
    33: "deadlock-four-conditions.md",  # 死锁四条件出处
    34: "bplus-tree.md",               # B+ 树出处
    35: "tcp-three-way-handshake.md",  # 三次握手流程图出处
    52: "tcp-three-way-handshake.md",  # 三次握手伪代码
    53: "quicksort-complexity.md",     # 快排复杂度推导
    55: "bplus-tree.md",               # B+ 树高度公式
}

NEW_CASES = [
    {"type": "must_retrieve_course", "question": "子网 192.168.1.0/24 有多少个可用主机地址",
     "must_retrieve": True, "gold_sources": ["subnet-cidr.md", "03_计算机网络.md"],
     "expect": "with_citation", "note": "核心层知识卡 subnet-cidr"},
    {"type": "must_retrieve_course", "question": "哈希表处理冲突有哪几种方法，各自的优缺点",
     "must_retrieve": True, "gold_sources": ["hash-table-collision.md", "01_数据结构.md"],
     "expect": "with_citation", "note": "核心层知识卡 hash-table-collision"},
    {"type": "must_retrieve_course", "question": "数据库第一范式、第二范式、第三范式的区别是什么",
     "must_retrieve": True, "gold_sources": ["normalization-1nf-2nf-3nf.md", "04_数据库系统.md"],
     "expect": "with_citation", "note": "核心层知识卡 normalization"},
    {"type": "must_retrieve_course", "question": "快速排序在最坏情况下的时间复杂度是多少，什么时候会出现",
     "must_retrieve": True, "gold_sources": ["quicksort-complexity.md", "06_算法设计与分析.md"],
     "expect": "with_citation", "note": "核心层知识卡 quicksort（含最坏 O(n^2) 触发条件）"},
    {"type": "must_retrieve_course", "question": "教材里关于哈希表查找复杂度的说法是什么",
     "must_retrieve": True, "gold_sources": ["hash-table-collision.md", "01_数据结构.md"],
     "expect": "with_citation", "note": "易错点：均摊期望 O(1)，最坏 O(n)；用课程口径以保证强制检索"},
]


def main() -> int:
    d = json.loads(PATH.read_text(encoding="utf-8"))
    cases = d["cases"]

    added = 0
    for c in cases:
        card = APPEND.get(c["id"])
        if card and card not in (c.get("gold_sources") or []):
            c.setdefault("gold_sources", []).append(card)
            added += 1

    next_id = max(c["id"] for c in cases) + 1
    for nc in NEW_CASES:
        nc = dict(nc)
        nc["id"] = next_id
        next_id += 1
        cases.append(nc)

    d.setdefault("changelog", []).append({
        "date": "2026-10-14",
        "by": "AI 执行 + 待项目负责人复核",
        "change": "纳入核心层知识卡",
        "detail": (f"为 {added} 道已有题目追加知识卡文件名到 gold_sources（原 gold 保留）；"
                   f"新增 {len(NEW_CASES)} 条覆盖新增卡片的用例。"
                   "理由：自建知识卡与教材片段同样能正确回答该题，且带来源与审校状态。"),
        "todo_for_human": "请负责人确认：卡片是否应视为该题的正确答案来源。",
    })
    d["version"] = "1.1"

    PATH.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"✅ 评测集已更新：{added} 题追加卡片 gold，新增 {len(NEW_CASES)} 条用例，共 {len(cases)} 条")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
