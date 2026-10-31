"""LLM 健壮性测试：瞬时故障重试 + 生成失败降级（无需网络、无需真实 Key）。

背景：DeepSeek 容量波动会实时返回 503 "Service is too busy"（2 秒内明确返回）。
若客户端不重试、问答链不降级，用户侧表现为 /ask 500 或无限转圈。
本测试用假响应验证两条防线：

1) 客户端层：429/500/502/503/504 与超时自动重试（退避），其余 4xx 立即失败；
2) 问答链层：重试后仍失败时，三处生成调用（直答/检索/旧版 answer/流式）
   全部降级为"⚠️ 提示 + 检索片段 + 引用"，不再向上抛异常。

运行：PYTHONPATH=. .venv/Scripts/python.exe tests/test_llm_resilience.py
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import rag_core.llm_client as llm_mod
from rag_core.config import Settings
from rag_core.loader import load_directory
from rag_core.qa_chain import RAGPipeline

SAMPLE_DIR = "sample_data"


class _FakeResp:
    """最小假响应：只提供 chat() 用到的 status_code/json/text。"""

    def __init__(self, status: int, payload: dict | None = None, text: str = ""):
        self.status_code = status
        self._payload = payload or {}
        self.text = text

    def json(self):
        return self._payload


def _ok_payload(content: str = "这是模型生成的答案") -> dict:
    return {"choices": [{"message": {"content": content}}]}


class _FakeClient:
    """chat() 恒抛错的假客户端，用于验证问答链降级。"""

    def __init__(self, *a, **k):
        pass

    def chat(self, *a, **k):
        raise RuntimeError("LLM 接口错误 503: Service is too busy")


# ----------------------------------------------------------------------
# 1) 客户端重试
# ----------------------------------------------------------------------
def test_retry_then_success(monkeypatch=None):
    print("== 1. 503 两次后成功：应重试到第 3 次并返回内容 ==")
    calls = {"n": 0}

    def fake_post(url, **kw):
        calls["n"] += 1
        if calls["n"] < 3:
            return _FakeResp(503, text="Service is too busy")
        return _FakeResp(200, _ok_payload())

    orig_post, orig_sleep = llm_mod_time_patch(fake_post)
    try:
        c = llm_mod.OpenAICompatClient("http://x/v1", "sk-test", "m", max_retries=2)
        out = c.chat([{"role": "user", "content": "hi"}], stream=False)
        assert out == "这是模型生成的答案", f"重试后应拿到内容，实际：{out!r}"
        assert calls["n"] == 3, f"应共调用 3 次（1+2 重试），实际 {calls['n']}"
        print(f"  调用次数={calls['n']}（符合预期）｜返回：{out}")
        print("  ✅ 瞬时故障重试通过")
    finally:
        restore(orig_post, orig_sleep)


def test_retry_exhausted(monkeypatch=None):
    print("\n== 2. 持续 503：重试耗尽后抛出明确错误（由上层降级） ==")
    calls = {"n": 0}

    def fake_post(url, **kw):
        calls["n"] += 1
        return _FakeResp(503, text="Service is too busy")

    orig_post, orig_sleep = llm_mod_time_patch(fake_post)
    try:
        c = llm_mod.OpenAICompatClient("http://x/v1", "sk-test", "m", max_retries=2)
        try:
            c.chat([{"role": "user", "content": "hi"}], stream=False)
            raise AssertionError("持续 503 应抛出 RuntimeError")
        except RuntimeError as e:
            assert "503" in str(e), f"错误信息应带状态码，实际：{e}"
        assert calls["n"] == 3, f"应共调用 3 次（1+2 重试），实际 {calls['n']}"
        print(f"  调用次数={calls['n']}｜错误信息包含 503")
        print("  ✅ 重试耗尽路径通过（错误可见，不静默）")
    finally:
        restore(orig_post, orig_sleep)


def test_no_retry_on_401(monkeypatch=None):
    print("\n== 3. 401（Key 无效）不重试：立即失败，浪费重试无意义 ==")
    calls = {"n": 0}

    def fake_post(url, **kw):
        calls["n"] += 1
        return _FakeResp(401, text="invalid key")

    orig_post, orig_sleep = llm_mod_time_patch(fake_post)
    try:
        c = llm_mod.OpenAICompatClient("http://x/v1", "sk-bad", "m", max_retries=2)
        try:
            c.chat([{"role": "user", "content": "hi"}], stream=False)
            raise AssertionError("401 应抛出 RuntimeError")
        except RuntimeError as e:
            assert "401" in str(e)
        assert calls["n"] == 1, f"401 不应重试，实际调用 {calls['n']} 次"
        print(f"  调用次数={calls['n']}（未重试）")
        print("  ✅ 4xx 不重试通过")
    finally:
        restore(orig_post, orig_sleep)


# ----------------------------------------------------------------------
# 2) 问答链降级
# ----------------------------------------------------------------------
def test_degrade_retrieve_branch():
    print("\n== 4. 检索分支生成失败 → 降级为片段+引用（不抛异常） ==")
    import rag_core.qa_chain as qa_mod

    with tempfile.TemporaryDirectory() as td:
        s = Settings(embedding_mode="tfidf", adaptive_enabled=True,
                     api_key="sk-test", base_url="http://127.0.0.1:9/v1",
                     model="test-model", retrieval_log=str(Path(td) / "log.jsonl"))
        pipe = RAGPipeline(s)
        pipe.build(load_directory(SAMPLE_DIR))

        orig = qa_mod.OpenAICompatClient
        qa_mod.OpenAICompatClient = _FakeClient
        try:
            ans = pipe.answer_adaptive("根据《计算机网络》解释 TCP 三次握手")
        finally:
            qa_mod.OpenAICompatClient = orig

        assert "⚠️ 大模型暂时不可用" in ans.text, f"应给出降级提示，实际：{ans.text[:80]}"
        assert "503" in ans.text, "应说明具体原因（服务商繁忙 503）"
        assert ans.citations, "降级答案必须保留引用"
        assert ans.context_used is True
        assert ans.branch == "retrieve_llm_down", f"日志分支应标记 retrieve_llm_down，实际 {ans.branch}"
        print(f"  分支={ans.branch}｜引用 {len(ans.citations)} 条｜Top1={ans.citations[0].source}")
        print(f"  答案前 60 字：{ans.text[:60]}...")
        print("  ✅ 检索分支降级通过")


def test_degrade_direct_branch():
    print("\n== 5. 直答分支生成失败 → 先检索再降级（不抛异常） ==")
    import rag_core.qa_chain as qa_mod

    with tempfile.TemporaryDirectory() as td:
        s = Settings(embedding_mode="tfidf", adaptive_enabled=True,
                     api_key="sk-test", base_url="http://127.0.0.1:9/v1",
                     model="test-model", retrieval_log=str(Path(td) / "log.jsonl"))
        pipe = RAGPipeline(s)
        pipe.build(load_directory(SAMPLE_DIR))

        orig = qa_mod.OpenAICompatClient
        qa_mod.OpenAICompatClient = _FakeClient
        try:
            ans = pipe.answer_adaptive("什么是栈")  # 通用概念 → 直答分支
        finally:
            qa_mod.OpenAICompatClient = orig

        assert ans.require_retrieval is False, "该问题应走直答分支"
        assert "⚠️ 大模型暂时不可用" in ans.text
        assert ans.branch == "direct_llm_down", f"分支应标记 direct_llm_down，实际 {ans.branch}"
        print(f"  分支={ans.branch}｜引用 {len(ans.citations)} 条")
        print("  ✅ 直答分支降级通过（失败时仍给出最相关片段）")


def test_degrade_legacy_answer():
    print("\n== 6. 旧版 answer() 生成失败 → 同样降级（不抛异常） ==")
    import rag_core.qa_chain as qa_mod

    with tempfile.TemporaryDirectory() as td:
        s = Settings(embedding_mode="tfidf", api_key="sk-test",
                     base_url="http://127.0.0.1:9/v1", model="test-model")
        pipe = RAGPipeline(s)
        pipe.build(load_directory(SAMPLE_DIR))

        orig = qa_mod.OpenAICompatClient
        qa_mod.OpenAICompatClient = _FakeClient
        try:
            ans = pipe.answer("TCP 三次握手")
        finally:
            qa_mod.OpenAICompatClient = orig

        assert "⚠️ 大模型暂时不可用" in ans.text
        assert ans.citations, "旧版降级也应保留引用"
        print(f"  引用 {len(ans.citations)} 条｜Top1={ans.citations[0].source}")
        print("  ✅ 旧版 answer() 降级通过")


# ----------------------------------------------------------------------
# 工具函数：在模块内临时替换 requests.post 与 time.sleep
# ----------------------------------------------------------------------
def llm_mod_time_patch(fake_post):
    """把 requests.post 换成 fake_post，并加速退避 sleep。返回原引用供恢复。"""
    import requests
    import time

    orig_post = requests.post
    orig_sleep = time.sleep
    requests.post = fake_post
    time.sleep = lambda *a, **k: None
    return (orig_post, orig_sleep)


def restore(orig_post, orig_sleep):
    import requests
    import time

    requests.post, time.sleep = orig_post, orig_sleep


def main():
    print("== LLM 健壮性测试（重试 + 降级，全离线）==\n")
    test_retry_then_success()
    test_retry_exhausted()
    test_no_retry_on_401()
    test_degrade_retrieve_branch()
    test_degrade_direct_branch()
    test_degrade_legacy_answer()
    print("\n✅ 全部通过：瞬时故障有重试、持续故障有降级，用户侧不再看到 500/挂起。")


if __name__ == "__main__":
    main()
