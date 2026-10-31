"""LangGraph Agent 演示脚本。

用法：
  python agent_demo.py                 # 跑内置示例（检索 / 调算法工具 / 直答 三类）
  python agent_demo.py "你的问题"      # 针对单个问题运行 Agent

前置：
  - 已安装 langgraph / langchain / langchain-openai（pip install langgraph langchain-openai）
  - config.json 里有可用的 api_key（知识库检索在 tfidf 模式下离线即可，模型调用需联网）
"""
from __future__ import annotations

import os
import sys
import textwrap

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rag_core.config import load_settings
from rag_core.kb import KnowledgeBase
from rag_core.agent import build_agent, run_query


SAMPLES = [
    ("检索知识库", "什么是死锁？产生死锁的四个必要条件是什么？"),
    ("调用算法工具", "用序列 [5, 3, 8, 4, 2] 演示快速排序的每一步划分过程。"),
    ("混合 / 直答", "二叉树和哈希表分别适合什么场景？各举一个例子。"),
]


def main() -> int:
    settings = load_settings()
    if not (settings.api_key and settings.base_url and settings.model):
        print("⚠️  config.json 缺少可用的 api_key / base_url / model，无法调用大模型。")
        print("   请先把（新的）DeepSeek Key 填入 config.json，再运行本脚本。")
        return 2

    print(f"== 加载知识库（{settings.embedding_mode} 模式）==")
    kb = KnowledgeBase(settings)
    if not kb.load_index():
        print("   未找到索引，正在基于 sample_data 构建（tfidf 离线）…")
        n = kb.build_from_all(include_sample=True)
        print(f"   构建完成，共 {n} 个片段。")
    else:
        print(f"   已加载索引，{kb.chunk_count} 个片段。")

    app = build_agent(kb, client=None, settings=settings)

    if len(sys.argv) > 1:
        queries = [("命令行问题", " ".join(sys.argv[1:]))]
    else:
        queries = SAMPLES

    for label, q in queries:
        print("\n" + "=" * 64)
        print(f"【{label}】{q}")
        print("-" * 64)
        try:
            out = run_query(app, q, thread_id="demo")
        except Exception as e:  # noqa: BLE001
            print(f"   运行出错：{e}")
            continue
        for step in out["steps"]:
            print(f"   {step}")
        print("   答：")
        for line in textwrap.wrap(out["answer"], 70):
            print("     " + line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
