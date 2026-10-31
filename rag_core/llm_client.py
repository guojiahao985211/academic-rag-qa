"""大模型客户端：统一调用任意兼容 OpenAI Chat Completions 协议的供应商。

支持 DeepSeek / 通义千问 / 智谱 / OpenAI 以及自定义端点；
支持流式（stream）与非流式两种模式，便于前端逐字输出。
"""
from __future__ import annotations

import json
import time
from typing import Iterator, List, Dict, Optional

# 服务商瞬时故障（容量波动/网关错误）值得重试；其余 4xx 多为请求本身问题（Key 无效、
# 参数错误），重试无意义，直接失败让上层看到明确原因。
TRANSIENT_STATUS = {429, 500, 502, 503, 504}


class OpenAICompatClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        temperature: float = 0.3,
        max_tokens: int = 1024,
        timeout: int = 35,
        connect_timeout: int = 10,
        max_retries: int = 2,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        # timeout = 读超时（单次请求最多等这么久拿到响应）；connect_timeout = 建连超时。
        # 35s 读超时给 DeepSeek 慢速生成（实测宿主可达 25s）留余量；若真挂起，最多 2 次×35s 即降级，
        # 避免旧版 3×60s=180s 的长挂起把 /ask 拖死。
        self.timeout = timeout
        self.connect_timeout = connect_timeout
        self.max_retries = max(0, int(max_retries))

    def _headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def chat(self, messages: List[Dict[str, str]], stream: bool = False) -> str | Iterator[str]:
        """非流式返回完整文本；流式返回按增量片段迭代的生成器。

        非流式调用对**瞬时故障**自动重试：
        - HTTP 429/500/502/503/504（服务商容量波动）→ 按 max_retries 重试，退避 0.8s/1.6s；
        - 读超时 / 连接中断（网络层）→ **最多只补一次机会**，避免长时间挂起拖垮 /ask。
        流式只建立一次连接（重试会导致重复输出），失败由上层处理。
        """
        import requests

        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": stream,
        }
        req_timeout = (self.connect_timeout, self.timeout)
        if not stream:
            last_err: Optional[Exception] = None
            for attempt in range(self.max_retries + 1):
                try:
                    resp = requests.post(url, headers=self._headers(), json=payload, timeout=req_timeout)
                    if resp.status_code == 200:
                        return resp.json()["choices"][0]["message"]["content"]
                    if resp.status_code in TRANSIENT_STATUS and attempt < self.max_retries:
                        time.sleep(0.8 * (attempt + 1))
                        continue
                    raise RuntimeError(f"LLM 接口错误 {resp.status_code}: {resp.text[:400]}")
                except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as e:
                    last_err = e
                    # 网络层错误（读超时 / 连接中断）：直接抛出交由上层降级，
                    # 不再重试——重试几乎必然再次挂起，只会把用户等待翻倍。
                    # 只有 HTTP 5xx/429（服务商瞬时容量波动、响应极快）才值得重试。
                    raise
            raise last_err if last_err else RuntimeError("LLM 调用失败")

        # 流式：解析 SSE
        resp = requests.post(
            url, headers=self._headers(), json=payload, stream=True, timeout=req_timeout
        )
        if resp.status_code != 200:
            raise RuntimeError(f"LLM 接口错误 {resp.status_code}: {resp.text[:400]}")

        def _gen() -> Iterator[str]:
            for line in resp.iter_lines(decode_unicode=True):
                if not line or not line.startswith("data:"):
                    continue
                data = line[len("data:") :].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                    delta = obj["choices"][0]["delta"].get("content")
                    if delta:
                        yield delta
                except Exception:
                    continue

        return _gen()

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key) and bool(self.base_url) and bool(self.model)
