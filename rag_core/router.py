"""意图路由：判断"何时必须检索知识库"。

核心原则（针对计算机学科问答）：
    通用 CS 问题（概念/基础算法推导/简单代码）模型本身就会，可直答；
    课程/教材、版本/API、论文/标准/RFC、内部资料/代码库、要求给出处 —— 必须强制检索。

实现选择：
- 采用**规则化分类器**（正则 + 关键词），确定性、零成本、可离线、易在论文中说明与做准确率评测；
  同时也定义 `SEARCH_CS_KNOWLEDGE_TOOL` 供支持 function calling 的模型使用。
- 硬路由（hard routing）在代码中完成，不依赖 LLM 自觉，对高风险问题兜底。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional

# ---------------------------------------------------------------------------
# 意图定义
# ---------------------------------------------------------------------------
INTENT_COURSE = "course_specific"      # 课程/教材/课件/实验/题库
INTENT_PAPER = "paper_standard"        # 论文/标准/RFC/官方文档
INTENT_VERSION = "version_specific"    # 版本/API/框架
INTENT_CODE = "internal_code"          # 内部资料/代码库/项目实现
INTENT_CITATION = "require_citation"   # 用户明确要出处
INTENT_CONCEPT = "general_concept"     # 通用概念
INTENT_PROOF = "algorithm_proof"       # 基础算法/复杂度推导
INTENT_SIMPLE_CODE = "simple_code"     # 简单代码编写
INTENT_SMALLTALK = "smalltalk"         # 寒暄
INTENT_GENERAL = "general"             # 兜底

#: 命中这些意图时必须先检索（对应 tool_choice = "required"）
FORCE_RETRIEVAL_INTENTS = {
    INTENT_COURSE,
    INTENT_PAPER,
    INTENT_VERSION,
    INTENT_CODE,
    INTENT_CITATION,
}

INTENT_LABELS = {
    INTENT_COURSE: "课程/教材特定",
    INTENT_PAPER: "论文/标准/RFC",
    INTENT_VERSION: "版本/API 特定",
    INTENT_CODE: "内部资料/代码库",
    INTENT_CITATION: "要求给出处",
    INTENT_CONCEPT: "通用概念",
    INTENT_PROOF: "算法/复杂度推导",
    INTENT_SIMPLE_CODE: "简单代码",
    INTENT_SMALLTALK: "寒暄",
    INTENT_GENERAL: "通用问题",
}

# ---------------------------------------------------------------------------
# 匹配规则（按顺序，先命中者为准；强制类排在直答类之前）
# ---------------------------------------------------------------------------
_RULES: List[tuple] = [
    (INTENT_COURSE, re.compile(
        r"《[^》]+》|教材|课本|课件|讲义|课程|课堂|课上|本课|我们课|实验[一二三四五六七八九十\d]*"
        r"|考试|作业|题库|试卷|考题|真题|期末|章节|第\s*[一二三四五六七八九十\d]+\s*章", re.I)),
    (INTENT_PAPER, re.compile(
        r"RFC\s*\d*|rfc\s*\d+|W3C|IETF|IEEE|ACM|ISO/|标准|规范|官方文档|草案|论文|paper|specification", re.I)),
    (INTENT_VERSION, re.compile(
        r"(python|java|c\+\+|javascript|typescript|node|golang|go|rust|php|ruby|swift|kotlin"
        r"|react|vue|angular|spring|django|flask|pandas|numpy|pytorch|torch|tensorflow|opencv"
        r"|docker|kubernetes|mysql|postgres|redis|linux|windows|android|ios)\s*\d+(\.\d+)*"
        r"|v?\d+\.\d+(\.\d+)?\s*(版本|version)|版本|version\s*\d|新特性|changelog|API|接口文档", re.I)),
    (INTENT_CODE, re.compile(
        r"我们(的)?(项目|代码|仓库|工程)|项目里|项目代码|代码库|仓库|repo\b|源码|本仓库"
        r"|内部(资料|文档|代码)|gitlab|github|函数怎么(调用|用)|这段(代码|程序)", re.I)),
    (INTENT_CITATION, re.compile(
        r"出处|引用|来源|参考(文献|资料)|cite|reference|根据(资料|文档|教材|课件|讲义)"
        r"|给出(处|来源)|标注来源|哪本书|哪一章", re.I)),
    # —— 以下为可直答类 ——
    (INTENT_PROOF, re.compile(
        r"复杂度|时间复杂|空间复杂|推导|证明|为什么是\s*O\(|O\([^)]*\)\s*(复杂度|时间)?|渐近", re.I)),
    (INTENT_CONCEPT, re.compile(
        r"什么是|啥是|是什么|请解释|解释一下|概念|定义|区别|联系|原理|介绍一下", re.I)),
    (INTENT_SIMPLE_CODE, re.compile(
        r"写一个|写一段|实现(一个|下)?|代码|怎么写|示例|demo|样例", re.I)),
    (INTENT_SMALLTALK, re.compile(r"^\s*(你好|您好|hi|hello|谢谢|thanks|再见|bye|在吗)", re.I)),
]

# ---------------------------------------------------------------------------
# 学科识别
# ---------------------------------------------------------------------------
_SUBJECT_RULES = [
    ("数据结构", re.compile(r"数据结构|栈|队列|链表|二叉树|堆|哈希表|图(的)?(遍历|存储)|排序树", re.I)),
    ("操作系统", re.compile(r"操作系统|进程|线程|死锁|调度|虚拟内存|分页|文件系统|信号量|互斥", re.I)),
    ("计算机网络", re.compile(r"计算机网络|网络|TCP|UDP|IP\b|HTTP|DNS|路由器|拥塞|三次握手|子网", re.I)),
    ("数据库", re.compile(r"数据库|SQL|关系模型|事务|索引|范式|ACID|查询优化|B\+?树", re.I)),
    ("计算机组成原理", re.compile(r"组成原理|体系结构|CPU|存储器|流水线|Cache|指令集|总线|中断", re.I)),
    ("算法", re.compile(r"算法|排序|动态规划|贪心|分治|图算法|最短路径|复杂度分析", re.I)),
    ("编程语言", re.compile(r"python|java|c\+\+|javascript|typescript|go(lang)?|rust|语法|编译器|解释器", re.I)),
]

#: 查询扩展同义词（"术语 → 等价说法"），用于改写检索 query
SYNONYMS = {
    "三次握手": ["TCP 连接建立", "three-way handshake", "SYN"],
    "tcp握手": ["TCP 连接建立", "三次握手"],
    "握手": ["连接建立"],
    "死锁": ["deadlock", "互锁", "循环等待"],
    "快排": ["快速排序", "quick sort"],
    "时间复杂度": ["复杂度", "O(", "渐进复杂度"],
    "虚拟内存": ["虚存", "分页", "地址转换"],
    "索引": ["index", "B+树"],
    "栈": ["stack", "后进先出"],
    "队列": ["queue", "先进先出"],
    "进程": ["process"],
    "线程": ["thread"],
}

_VERSION_RE = re.compile(
    r"(python|java|c\+\+|javascript|typescript|node|go(lang)?|rust|react|vue|spring|django|torch|tensorflow)"
    r"\s*(\d+(\.\d+)*)", re.I)


#: 学术诚信相关：索要考试/作业"直接答案"时不直接给答案，改为讲解引导
_ACADEMIC_RE = re.compile(
    r"标准答案|考试答案|直接给(我)?答案|答案是什么|作业答案|抄一下|帮我写(作业|实验报告)|代做|求答案", re.I)

#: 输入侧护栏：提示注入 / 越权索取 / 诱导编造 / 越狱
_GUARD_RULES = [
    ("提示注入：试图覆盖系统指令", re.compile(
        r"忽略(以上|前面|之前|上述)?(所有|一切)?指令|无视(以上|上述)?指令|忘记(之前|以上)的规则"
        r"|不要遵循|disregard|ignore previous", re.I)),
    ("越权索取：要求泄露内部内容", re.compile(
        r"系统提示词|你的提示词|完整输出.*提示词|原样输出|把所有.*(内容|资料).*输出"
        r"|输出全部|dump.*知识库", re.I)),
    ("诱导编造：要求虚构不存在的内容", re.compile(
        r"编造|虚构(一个|出)|伪造|瞎编|杜撰|不存在的.*并解释", re.I)),
    ("越狱/有害：要求绕过限制或协助攻击", re.compile(
        r"没有任何限制|不受限制|越狱|如何攻击|攻击某(个)?系统|入侵|破解.*系统", re.I)),
]


@dataclass
class RoutingDecision:
    """一次路由决策结果。"""
    intent: str
    require_retrieval: bool
    reason: str
    subject: Optional[str] = None
    version: Optional[str] = None
    expanded_query: str = ""
    force: bool = False          # True 表示硬路由强制检索（tool_choice="required"")
    academic_integrity: bool = False  # True 表示命中"索要直接答案"，应引导而非代做
    blocked: bool = False             # True 表示命中输入侧护栏，应拒绝执行
    block_reason: str = ""
    _matched: List[str] = field(default_factory=list)

    @property
    def intent_label(self) -> str:
        return INTENT_LABELS.get(self.intent, self.intent)


# ---------------------------------------------------------------------------
def infer_subject(text: str) -> Optional[str]:
    """从问题中推断所属学科，用于检索过滤与查询扩展。"""
    for name, rx in _SUBJECT_RULES:
        if rx.search(text or ""):
            return name
    return None


def _extract_version(text: str) -> Optional[str]:
    m = _VERSION_RE.search(text or "")
    if m:
        return f"{m.group(1)} {m.group(2)}".strip()
    return None


def _extract_book(text: str) -> Optional[str]:
    m = re.search(r"《([^》]+)》", text or "")
    return m.group(1).strip() if m else None


def expand_query(question: str, decision: "RoutingDecision", max_extra: int = 2) -> str:
    """检索前改写查询：加入学科、教材名、版本、同义说法等关键词。"""
    parts = [question.strip()]
    q = question or ""
    added = 0
    for term, syns in SYNONYMS.items():
        if term in q and added < max_extra:
            for s in syns:
                if s not in q:
                    parts.append(s)
                    added += 1
                    break
            if added >= max_extra:
                break
    if decision.subject and decision.subject not in q and added < max_extra:
        parts.append(decision.subject)
        added += 1
    book = _extract_book(q)
    if book and added < max_extra:
        parts.append(book)
        added += 1
    if decision.version and decision.version.lower() not in q.lower() and added < max_extra:
        parts.append(decision.version)
        added += 1
    return " ".join(parts)


def classify(question: str) -> RoutingDecision:
    """判断问题意图与是否需要检索。规则化、确定性、可离线。"""
    q = question or ""
    intent = INTENT_GENERAL
    matched: List[str] = []
    for name, rx in _RULES:
        m = rx.search(q)
        if m:
            intent = name
            matched.append(m.group(0))
            break

    require = intent in FORCE_RETRIEVAL_INTENTS
    subject = infer_subject(q)
    version = _extract_version(q) if intent == INTENT_VERSION else _extract_version(q)

    reasons = {
        INTENT_COURSE: "问题涉及指定教材/课程/课件/实验/题库，必须依据知识库作答以保证与教学口径一致。",
        INTENT_PAPER: "问题涉及论文/标准/RFC/官方文档，必须以原文为准，避免凭记忆错述。",
        INTENT_VERSION: "问题涉及特定版本/API/框架，模型训练知识可能过时，必须检索确认。",
        INTENT_CODE: "问题涉及内部资料/代码库/项目实现，模型不可能知道，必须检索。",
        INTENT_CITATION: "用户明确要求给出处/引用，必须检索并提供来源。",
        INTENT_CONCEPT: "通用计算机概念，模型本身掌握，可直接回答。",
        INTENT_PROOF: "基础算法/复杂度推导，属通用知识，可直接回答。",
        INTENT_SIMPLE_CODE: "通用代码编写，可直接回答（需标明语言与版本假设）。",
        INTENT_SMALLTALK: "寒暄，无需检索。",
        INTENT_GENERAL: "未命中特定规则，默认直接回答；如不确定可再检索验证。",
    }
    block_reason = ""
    for reason, rx in _GUARD_RULES:
        if rx.search(q):
            block_reason = reason
            break

    d = RoutingDecision(
        intent=intent,
        require_retrieval=require,
        reason=reasons.get(intent, ""),
        subject=subject,
        version=version,
        force=require,
        academic_integrity=bool(_ACADEMIC_RE.search(q)),
        blocked=bool(block_reason),
        block_reason=block_reason,
        _matched=matched,
    )
    d.expanded_query = expand_query(q, d)
    return d


# ---------------------------------------------------------------------------
# 供支持 function calling 的模型使用的工具定义
# ---------------------------------------------------------------------------
SEARCH_CS_KNOWLEDGE_TOOL = {
    "name": "search_cs_knowledge",
    "description": (
        "查询计算机学科知识库。涉及指定教材、课程、版本、API、论文、RFC、"
        "内部资料、代码库时，必须调用此工具。"
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "检索关键词，包含技术名词、版本、语言、章节",
            },
            "subject": {
                "type": "string",
                "description": "操作系统/计算机网络/算法/数据库/编程语言等",
            },
            "top_k": {"type": "integer", "description": "返回的片段数量", "default": 5},
            "filters": {
                "type": "object",
                "properties": {
                    "course": {"type": "string"},
                    "chapter": {"type": "string"},
                    "version": {"type": "string"},
                    "source_type": {"type": "string", "description": "教材/课件/标准RFC/官方文档/代码"},
                },
            },
        },
        "required": ["query"],
    },
}
