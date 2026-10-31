"""系统配置：大模型供应商预设、可持久化的设置。

所有可在界面/配置文件中调整的超参数都集中在这里，便于论文中说明"系统可配置性"。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

# ---------------------------------------------------------------------------
# 大模型供应商预设（均兼容 OpenAI Chat Completions 协议，便于统一调用）
# ---------------------------------------------------------------------------
LLM_PRESETS: dict[str, dict] = {
    "deepseek": {
        "label": "DeepSeek（深度求索，推荐：便宜、中文好）",
        "base_url": "https://api.deepseek.com/v1",
        "default_model": "deepseek-chat",
        "has_embedding": False,
    },
    "dashscope": {
        "label": "通义千问（阿里云 DashScope，含向量接口）",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "default_model": "qwen-plus",
        "embedding_model": "text-embedding-v3",
        "has_embedding": True,
    },
    "zhipu": {
        "label": "智谱清言 GLM（清华系，中文强）",
        "base_url": "https://open.bigmodel.cn/api/paas/v4",
        "default_model": "glm-4-flash",
        "embedding_model": "embedding-3",
        "has_embedding": True,
    },
    "openai": {
        "label": "OpenAI（GPT 系列）",
        "base_url": "https://api.openai.com/v1",
        "default_model": "gpt-4o-mini",
        "embedding_model": "text-embedding-3-small",
        "has_embedding": True,
    },
    "custom": {
        "label": "自定义（自行填写 Base URL / 模型）",
        "base_url": "",
        "default_model": "",
        "has_embedding": False,
    },
}


@dataclass
class Settings:
    """系统运行配置，可序列化到 config.json。"""

    # —— 大模型 ——
    llm_provider: str = "deepseek"
    api_key: str = ""
    base_url: str = LLM_PRESETS["deepseek"]["base_url"]
    model: str = LLM_PRESETS["deepseek"]["default_model"]
    temperature: float = 0.3
    max_tokens: int = 1024

    # —— 向量化 / 检索模式 ——
    # tfidf : 本地离线词法检索（零下载，开箱即用）
    # api   : 仅用 API 语义向量做稠密检索（质量最高，需 Key）
    # hybrid: 词法(TF-IDF) + 语义(API) 双路召回，RRF 融合 + 二阶段重排（推荐）
    embedding_mode: str = "tfidf"  # "tfidf" | "api" | "hybrid"
    embedding_api_model: str = "text-embedding-v3"
    embedding_dim: int = 0  # 0 表示未知/由实现决定

    # —— 混合检索参数 ——
    fusion_alpha: float = 0.7   # 二阶段重排中语义(稠密)分数权重，1-alpha 为词法权重
    candidate_k: int = 10       # 融合前的每路召回候选数（重排前的候选池大小）

    # —— 意图路由 / 自适应检索 ——
    adaptive_enabled: bool = True      # 开启后按意图决定"是否检索"；关闭则总是检索
    router_mode: str = "rule"          # "rule" 规则分类（离线可跑）| "llm" 用模型分类
    # 判定"资料充分"的最低分。0.12 为离线词法的平衡点（召回≈82%/无编造≈65%）；
    # 取 0.15~0.20 更保守（宁可不答也不编造），取 0.05~0.10 更宽松。详见 eval/report.md 权衡曲线。
    retrieval_min_score: float = 0.12
    max_query_rewrites: int = 2        # 资料不足时最多改写再检索的次数
    retrieval_log: str = "data/retrieval_log.jsonl"  # 检索决策日志（便于评估与迭代）
    # 多轮对话：把最近 N 轮对话带入**生成阶段**用于消解指代（"那它的复杂度呢？"）。
    # 检索仍按当前问题独立进行——历史噪声会污染检索（实测并集策略已证明），故不带入检索。
    history_turns: int = 3             # 0 表示不使用历史（等价于单轮问答）

    # —— 工程化 / 合规（上线关 + 合规关）——
    answer_disclaimer: bool = True      # 答案末尾追加"AI 生成，仅供参考"标注
    academic_integrity: bool = True     # 考试/作业"直接要答案"时改为引导式作答
    enable_permission_filter: bool = False  # 按片段 permission 字段做权限过滤

    # —— 知识卡与来源合规（核心层优先 + 许可证白名单）——
    # 实测（tools/ablation.py）：按学科硬过滤使召回 100%→93.8%，而引用准确率毫无提升
    # ——元数据存在缺口（14/38 片段 subject=None），硬过滤只会误伤金标文档。默认关闭。
    subject_filter: bool = False       # 检索时是否按学科过滤（默认关，数据支持）
    prefer_reviewed: bool = True       # 已人工审核的知识卡在重排时加权优先
    reviewed_boost: float = 0.15       # 加权幅度：得分 × (1 + boost)
    license_strict: bool = False       # 严格模式：只引用许可证合规的来源（默认关，由负责人决定）
    search_external: bool = False      # 本地不足时调用外部官方检索（RFC/官方文档）

    # —— 工具层（计算题求解 / 作图 / 算法演示）——
    enable_tools: bool = True          # 命中算法题时先走确定性模拟器，再让大模型解释
    sandbox_timeout: float = 3.0       # 沙箱执行超时（秒）
    sandbox_max_retry: int = 2         # 代码执行失败后的重试次数
    # 代码执行后端：thread（进程内受限，零依赖但非强隔离）/ docker（容器强隔离）/ auto（优先 docker）
    sandbox_backend: str = "thread"
    docker_image: str = "python:3.11-slim"  # docker 后端使用的一次性执行镜像
    docker_memory: str = "128m"        # 容器内存上限
    docker_cpus: str = "0.5"           # 容器 CPU 上限

    # —— 服务化（FastAPI）——
    api_token: str = ""                # 留空表示不鉴权；设置后需在请求头带 Bearer <token>
    api_cors_origins: str = "*"        # 允许的前端来源，逗号分隔；* 表示全部
    official_docs_endpoint: str = ""   # 官方文档站内搜索服务地址（留空则该适配器不启用）
    escalate_on_low_confidence: bool = True  # 低置信/未找到时给出转人工（教师/助教）建议
    guardrail_enabled: bool = True      # 输入侧护栏（提示注入/越权/诱导编造检测）
    prompt_version: str = "v1.1"        # 提示词版本（与索引、模型一并用于回滚）

    # —— 检索与切分 ——
    chunk_size: int = 500
    chunk_overlap: int = 80
    top_k: int = 4
    score_threshold: float = 0.0  # 相似度下限，0 表示不过滤

    # —— 知识库 ——
    data_dir: str = "data"  # 索引持久化目录

    def sync_from_preset(self) -> None:
        """根据所选供应商，自动补全 base_url / model / embedding 默认值。"""
        preset = LLM_PRESETS.get(self.llm_provider)
        if not preset:
            return
        if not self.base_url:
            self.base_url = preset["base_url"]
        if not self.model:
            self.model = preset["default_model"]
        if self.embedding_mode == "api" and preset.get("has_embedding"):
            self.embedding_api_model = preset.get("embedding_model", self.embedding_api_model)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Settings":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in known})


def provider_has_embedding(provider: str) -> bool:
    """该供应商是否提供可用的 embedding 接口（DeepSeek/custom 无，通义/智谱/OpenAI 有）。"""
    return bool(LLM_PRESETS.get(provider, {}).get("has_embedding", False))


def dense_embedding_ready(settings: "Settings") -> bool:
    """是否已具备调用 API 语义向量的条件：供应商支持 + 已填 Key/Base/Embedding 模型。"""
    return (
        provider_has_embedding(settings.llm_provider)
        and bool(settings.api_key)
        and bool(settings.base_url)
        and bool(settings.embedding_api_model)
    )


def default_config_path() -> Path:
    return Path(__file__).resolve().parent.parent / "config.json"


def load_settings(path: Optional[str | Path] = None) -> Settings:
    p = Path(path) if path else default_config_path()
    if p.exists():
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            s = Settings.from_dict(data)
            s.sync_from_preset()
            return s
        except Exception:
            pass
    s = Settings()
    s.sync_from_preset()
    return s


def save_settings(s: Settings, path: Optional[str | Path] = None) -> Path:
    """持久化配置到 config.json。

    密钥保护：若磁盘上已有非空 api_key，而待保存的值为空，则保留磁盘上的 Key。
    背景：知识库重建（kb.build_from_all）等路径会用"进程启动时加载的 settings"
    静默回写配置——若用户是在进程启动**之后**手写进文件的 Key，会被空值覆盖，
    表现为"配好的 Key 自己丢了"。UI 里正常设置/更换 Key（非空）不受影响；
    如需清空 Key，请直接编辑 config.json 或先用 UI 设为空并在弹窗中确认。
    """
    p = Path(path) if path else default_config_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    s.sync_from_preset()
    data = s.to_dict()
    if not data.get("api_key") and p.exists():
        try:
            old = json.loads(p.read_text(encoding="utf-8"))
            if old.get("api_key"):
                data["api_key"] = old["api_key"]
        except Exception:
            pass
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return p
