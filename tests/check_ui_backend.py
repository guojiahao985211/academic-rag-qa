"""前端 UI 与后端程序的匹配度交叉检查。

检查三类错配：
  A. 死控件 —— 前端引用了后端不存在的字段/方法（改了没用 or 直接报错）
  B. 未暴露 —— 后端有开关/字段，前端看不到（功能存在但用户够不着）
  C. 未展示 —— 后端算了结果，前端不显示（白算）
"""
from __future__ import annotations

import inspect
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rag_core.config import Settings          # noqa: E402
from rag_core.qa_chain import Answer, Citation, RAGPipeline  # noqa: E402
from rag_core.kb import KnowledgeBase          # noqa: E402

app_src = (ROOT / "app.py").read_text(encoding="utf-8")


def dataclass_fields(cls):
    return {f for f in cls.__dataclass_fields__}


def instance_attrs(obj):
    return set(vars(obj).keys())


report = []


def check(title, fatal, missing, extra):
    report.append((title, fatal, missing, extra))


# ---------------------------------------------------------------- A. Settings
s_fields = dataclass_fields(Settings)
# 前端写/读的 s.xxx
used_settings = set(re.findall(r"\bs\.([a-z_][a-z0-9_]*)", app_src))
# 剔除 streamlit 自身方法误伤
used_settings -= {"sidebar", "success", "warning", "error", "info", "caption",
                  "markdown", "text", "title", "button", "slider", "checkbox",
                  "radio", "selectbox", "write", "expander", "columns"}
fatal_missing = used_settings - s_fields
not_exposed = s_fields - used_settings
check("Settings（配置项）", fatal_missing, not_exposed, None)

# ---------------------------------------------------------------- B. Answer
a_fields = dataclass_fields(Answer)
used_answer = set(re.findall(r"\banswer\.([a-z_][a-z0-9_]*)", app_src))
used_answer |= set(re.findall(r"getattr\(answer, \"([a-z_]+)\"", app_src))
fatal_a = used_answer - a_fields
not_shown_a = a_fields - used_answer
check("Answer（回答结果）", fatal_a, not_shown_a, None)

# ---------------------------------------------------------------- C. Citation
c_fields = dataclass_fields(Citation)
# c 在历史消息循环里是 dict（来自 session_state），需排除 dict 方法造成的误报
_DICT_METHODS = {"get", "keys", "items", "values", "copy", "pop", "update", "setdefault"}
used_c = set(re.findall(r"\bc\.([a-z_][a-z0-9_]*)", app_src)) - _DICT_METHODS
used_c |= set(re.findall(r"getattr\(c, \"([a-z_]+)\"", app_src))
fatal_c = used_c - c_fields
not_shown_c = c_fields - used_c
check("Citation（引用条目）", fatal_c, not_shown_c, None)

# ---------------------------------------------------------------- D. 方法存在性
kb = KnowledgeBase(Settings())
used_kb = sorted(set(re.findall(r"\bkb\.([a-z_][a-z0-9_]*)", app_src)))
kb_missing = [m for m in used_kb if not hasattr(kb, m)]
used_pl = sorted(set(re.findall(r"\bkb\.pipeline\.([a-z_][a-z0-9_]*)", app_src)))

print("=" * 70)
print("前端 UI ↔ 后端程序 匹配度检查")
print("=" * 70)

ok = True
for title, fatal, gap, _ in report:
    status = "❌ 致命错配" if fatal else "✅ 无致命错配"
    if fatal:
        ok = False
    print(f"\n【{title}】{status}")
    if fatal:
        print(f"   ⛔ 前端引用但后端不存在（死控件/会报错）：{sorted(fatal)}")
    if gap:
        print(f"   ⚠️  后端有但前端未覆盖：{sorted(gap)}")
    else:
        print("   ✅ 完全覆盖")

print("\n【KnowledgeBase 方法】")
print(f"   前端调用：{used_kb}")
print(f"   {'❌ 缺失：' + str(kb_missing) if kb_missing else '✅ 全部存在'}")
if kb_missing:
    ok = False
print(f"   前端经 pipeline 调用：{used_pl}")

# ---------------------------------------------------------------- E. 运行时一致性
print("\n【运行时一致性】")
cfg_fields = set()
try:
    import json
    cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    stale = [k for k in cfg if k not in s_fields]
    print(f"   config.json 键 {len(cfg)} 个；{'✅ 无失效键' if not stale else '⚠️ 失效键：' + str(stale)}")
except Exception as e:  # noqa: BLE001
    print(f"   config.json 读取失败：{e}")

# 自适应 + 流式 互斥
if "use_stream = has_llm and not kb.settings.adaptive_enabled" in app_src:
    print("   ✅ 流式与自适应路由互斥已处理（自适应走状态机，不能逐字流式）")
else:
    print("   ⚠️ 未检测到流互斥处理，自适应模式下流式分支可能异常")
    ok = False

# 检索模式三态是否都在后端支持
src = inspect.getsource(RAGPipeline)
for m in ("tfidf", "api", "hybrid"):
    print(f"   检索模式 {m:<7} 后端支持：{'✅' if m in src else '❌'}")
    if m not in src:
        ok = False

# ---------------------------------------------------------------- F. 僵尸配置
# Settings 里定义了但全项目（除 config.py 自身）从未被引用的字段 = 改了没效果
print("\n【僵尸配置检查（定义了但代码从未使用）】")
# 扫描范围 = 核心包 + 前端界面 + REST 服务层 + 工具脚本
# （服务层也会消费配置，不能只扫 rag_core，否则会把服务端专用配置误判为僵尸）
scan_files = [p for p in (ROOT / "rag_core").rglob("*.py") if p.name != "config.py"]
scan_files += [ROOT / "serve.py"] + sorted((ROOT / "tools").rglob("*.py"))
zombies = []
for f in sorted(s_fields):
    hits = len(re.findall(r"\b" + f + r"\b", app_src))
    for p in scan_files:
        hits += len(re.findall(r"\b" + f + r"\b", p.read_text(encoding="utf-8")))
    if hits == 0:
        zombies.append(f)
if zombies:
    print(f"   ⚠️ 僵尸字段：{zombies}（界面对其无入口，改了也不生效）")
    ok = False
else:
    print("   ✅ 无僵尸字段，每个配置项都能实际影响行为")

print("\n" + "=" * 70)
print("结论：" + ("✅ 前后端无致命错配" if ok else "❌ 存在致命错配，需修复"))
print("=" * 70)
sys.exit(0 if ok else 1)
