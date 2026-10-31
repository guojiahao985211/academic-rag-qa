# 上线检查清单与运维手册（上线关产出）

> 原则：**AI 可做部署与日志分析；合规确认、权限设置、回滚决策必须你做。**

## 1. 上线检查清单（Go / No-Go）

### 安全与合规
- [ ] 合规清单（`compliance.md` 第 7 节）全部勾选
- [ ] 输入侧护栏启用（`guardrail_enabled=True`），红队拦截率 100%
- [ ] API Key 不硬编码、不入库、不进日志（当前存 `config.json`，**待办**：改为环境变量/密钥管理）
- [ ] 涉密资料已排除或启用权限过滤（`enable_permission_filter=True`）

### 功能与质量
- [ ] 评测集回归通过：`tests/run_eval.py`（触发准确率 ≥95%、召回 ≥85%）
- [ ] 冒烟测试通过：`tests/smoke_test.py`、`tests/test_hybrid.py`、`tests/test_router.py`
- [ ] 空结果必须回答"未找到"+ 转人工建议（`escalate_on_low_confidence=True`）
- [ ] 阈值已按场景确定（当前 `retrieval_min_score=0.12`，见权衡曲线）

### 性能与成本
- [ ] 单次响应时延已测（离线毫秒级；含 LLM 需实测 <15s）
- [ ] 大模型/Embedding 调用成本已估算（Top-K=4、max_tokens=1024）
- [ ] 并发策略明确（Streamlit 单进程，正式部署建议改 FastAPI + 队列）

### 可回滚
- [ ] 索引（`data/kb_index.pkl`）、提示词（`prompt_version`）、模型名**三者已版本化并备份**
- [ ] 回滚方案已演练：切换模型 / 回滚索引 / 回滚提示词

### 监控
- [ ] 检索日志落盘（`data/retrieval_log.jsonl`）
- [ ] 关键指标可观测（见第 2 节）

> **任一未勾选 → No-Go。**

## 2. 监控指标与告警

| 类别 | 指标 | 来源 | 告警建议 |
| --- | --- | --- | --- |
| 质量 | 无结果率（"未找到"占比） | `retrieval_log.jsonl` | >30% 持续 1h → 检查知识库/阈值 |
| 质量 | 平均命中得分 | 日志 `hits[].score` | 均值骤降 → 索引或资料异常 |
| 质量 | 重试率（`attempts>1` 占比） | 日志 | >40% → 查询改写/阈值需调 |
| 性能 | 响应时延 P95 | 服务端计时（**待加**） | >15s |
| 成本 | 每日 API 调用次数/费用 | 供应商控制台 | 超预算 |
| 稳定性 | 错误率（异常/超时） | 服务端日志 | >1% |
| 安全 | 护栏拦截次数 | 日志 `branch=blocked` | 突增 → 可能被攻击 |

## 3. 日志字段（`data/retrieval_log.jsonl`，每行一条 JSON）

```
ts, question, intent, intent_label, require_retrieval, route_reason,
branch(direct/blocked/retrieve/retrieve_answer), queries[], attempts,
sufficient, hits[{source,score,subject,source_type,chapter}], citations[], answer(摘要)
```

用途：评估指标计算、规则迭代、事故追溯。**注意日志脱敏与留存期限**（见 `compliance.md`）。

## 4. 回归测试（知识库/模型/提示词任一变更后必跑）

```bash
cd F:/WorkBuddy/work/毕业设计
PYTHONPATH=. .venv/Scripts/python.exe tests/smoke_test.py     # 管线冒烟
PYTHONPATH=. .venv/Scripts/python.exe tests/test_router.py    # 路由与状态机
PYTHONPATH=. .venv/Scripts/python.exe tests/test_hybrid.py    # 混合检索
PYTHONPATH=. .venv/Scripts/python.exe tests/run_eval.py       # 评测集 → eval/report.md
```

判定：指标不得较基线下降（基线见 `PRD.md` 第 6 节）；下降则回滚。

## 5. 回滚方案

| 变更 | 回滚动作 |
| --- | --- |
| 模型切换 | 改回 `config.json` 的 `llm_provider`/`model`，重启 |
| 提示词变更 | 回退 `prompt_version` 对应版本，重启 |
| 知识库更新 | 用备份覆盖 `data/kb_index.pkl`，或删除后重建 |
| 阈值/参数 | 恢复 `config.json` 中 `retrieval_min_score` 等 |
| 代码发布 | 回退到上一个可运行提交（建议接 Git 管理，**待办**） |

## 6. 事故处理（人负责）

1. 发现：告警或用户反馈 → 定位（日志 `retrieval_log.jsonl` + 服务端日志）
2. 止血：必要时**下线服务**或切回只读/离线模式
3. 定位：判断是否资料问题 / 检索问题 / 模型问题 / 护栏漏放行
4. 修复 + **补一条评测用例**（防止回归）
5. 复盘：更新 `compliance.md` 或路由规则，重跑全量评测

---

**AI 可做**：部署、日志分析、跑回归、写报告。
**你必须做**：Go/No-Go 决策、权限与密钥管理、回滚与事故处理。
