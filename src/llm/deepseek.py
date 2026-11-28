"""DeepSeek V3 适配器 —— 通过 OpenAI 兼容 API 调用并统一错误码与指标采集"""

from __future__ import annotations

import datetime
import json
import logging
from pathlib import Path
import random
import re
import threading
import time
from typing import Dict, List
from urllib.parse import urlparse
import uuid
import warnings

import requests

from src.errors import ErrorCode, LLMError
from src.llm.base import BaseLLM

logger = logging.getLogger(__name__)


class DeepSeekAdapter(BaseLLM):
    """DeepSeek / OpenAI 兼容 API 适配器（线程隔离指标 + 限流信号量 + 抖动退避 + 熔断保护）"""

    def __init__(
        self,
        api_key: str,
        base_url: str | None = None,
        default_model: str | None = None,
        timeout: float = 120,
        max_retries: int = 2,
        log_prompts: bool = False,
        connect_timeout: float | None = None,
        *,
        temperature: float = 0.3,
        max_tokens: int = 32768,
        max_inflight: int | None = None,
        circuit_breaker_threshold: int = 5,
        circuit_breaker_cooldown_sec: float = 30.0,
        backup_base_url: str | None = None,
        backup_model: str | None = None,
    ):
        if base_url is None or default_model is None:
            warnings.warn(
                "Implicit default base_url/default_model on DeepSeekAdapter is deprecated; pass Settings values explicitly.",
                DeprecationWarning,
                stacklevel=2,
            )
            base_url = base_url or "https://api.siliconflow.cn/v1"
            default_model = default_model or "Pro/deepseek-ai/DeepSeek-V3"

        self.api_key = api_key
        self.base_url = base_url
        self.default_model = default_model
        self.timeout = timeout
        self.connect_timeout = connect_timeout
        self.max_retries = max(0, max_retries)
        self.log_prompts = log_prompts
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.backup_base_url = backup_base_url
        self.backup_model = backup_model
        self._deepseek_official = urlparse(base_url).hostname == "api.deepseek.com"
        self.headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        self._local = threading.local()
        self._semaphore = threading.BoundedSemaphore(int(max_inflight)) if max_inflight and int(max_inflight) > 0 else None
        self._cb_lock = threading.Lock()
        self._cb_threshold = max(1, int(circuit_breaker_threshold))
        self._cb_cooldown = max(0.0, float(circuit_breaker_cooldown_sec))
        self._consecutive_failures = 0
        self._circuit_open_until = 0.0

    @property
    def last_request_id(self) -> str:
        return getattr(self._local, "request_id", "")

    @last_request_id.setter
    def last_request_id(self, value: str) -> None:
        self._local.request_id = value

    @property
    def last_latency_ms(self) -> float:
        return getattr(self._local, "latency_ms", 0.0)

    @last_latency_ms.setter
    def last_latency_ms(self, value: float) -> None:
        self._local.latency_ms = float(value)

    @property
    def last_usage(self) -> dict:
        usage = getattr(self._local, "usage", None)
        return usage if isinstance(usage, dict) else {}

    @last_usage.setter
    def last_usage(self, value: dict) -> None:
        self._local.usage = dict(value) if isinstance(value, dict) else {}

    def is_circuit_open(self) -> bool:
        with self._cb_lock:
            return self._circuit_open_until > time.monotonic()

    def _record_success(self) -> None:
        with self._cb_lock:
            self._consecutive_failures = 0
            self._circuit_open_until = 0.0

    def _record_failure(self) -> None:
        with self._cb_lock:
            self._consecutive_failures += 1
            if self._consecutive_failures >= self._cb_threshold:
                self._circuit_open_until = time.monotonic() + self._cb_cooldown

    def _request_timeout(self) -> float | tuple[float, float]:
        if self.connect_timeout is not None:
            return (self.connect_timeout, self.timeout)
        return self.timeout

    def _post(self, payload: dict, *, stream: bool = False):
        """执行有限、可审计的重试（含 Jitter 退避、信号量限流与连续失败熔断）。"""
        request_id = uuid.uuid4().hex
        self.last_request_id = request_id
        self.last_usage = {}
        started = time.perf_counter()

        use_backup = False
        if self.is_circuit_open():
            if self.backup_base_url:
                use_backup = True
            else:
                raise LLMError(
                    f"LLM circuit breaker is open request_id={request_id}",
                    error_code=ErrorCode.LLM_TIMEOUT,
                    retryable=True,
                    request_id=request_id,
                )

        target_base = self.backup_base_url if use_backup else self.base_url
        req_payload = dict(payload)
        if use_backup and self.backup_model:
            req_payload["model"] = self.backup_model

        last_error: LLMError | None = None
        for attempt in range(self.max_retries + 1):
            try:
                if self._semaphore is not None:
                    with self._semaphore:
                        response = requests.post(
                            f"{target_base.rstrip('/')}/chat/completions",
                            headers={**self.headers, "X-Request-ID": request_id},
                            json=req_payload,
                            timeout=self._request_timeout(),
                            stream=stream,
                        )
                else:
                    response = requests.post(
                        f"{target_base.rstrip('/')}/chat/completions",
                        headers={**self.headers, "X-Request-ID": request_id},
                        json=req_payload,
                        timeout=self._request_timeout(),
                        stream=stream,
                    )
                if response.status_code == 200:
                    self._record_success()
                    self.last_latency_ms = round((time.perf_counter() - started) * 1000, 2)
                    return response, request_id

                if response.status_code == 429:
                    last_error = LLMError(
                        f"LLM rate limited [429] request_id={request_id}",
                        error_code=ErrorCode.LLM_RATE_LIMIT,
                        retryable=True,
                        request_id=request_id,
                        detail={"status_code": 429},
                    )
                elif response.status_code in (500, 502, 503, 504):
                    last_error = LLMError(
                        f"LLM transient error [{response.status_code}] request_id={request_id}",
                        error_code=ErrorCode.LLM_TIMEOUT,
                        retryable=True,
                        request_id=request_id,
                        detail={"status_code": response.status_code},
                    )
                elif response.status_code in (401, 403):
                    self.last_latency_ms = round((time.perf_counter() - started) * 1000, 2)
                    raise LLMError(
                        f"LLM authentication failed [{response.status_code}] request_id={request_id}",
                        error_code=ErrorCode.AUTH_FORBIDDEN,
                        retryable=False,
                        request_id=request_id,
                        detail={"status_code": response.status_code},
                    )
                else:
                    self.last_latency_ms = round((time.perf_counter() - started) * 1000, 2)
                    raise LLMError(
                        f"LLM API error [{response.status_code}] request_id={request_id}",
                        error_code=ErrorCode.INTERNAL_ERROR,
                        retryable=False,
                        request_id=request_id,
                        detail={"status_code": response.status_code},
                    )
            except requests.RequestException as exc:
                last_error = LLMError(
                    f"LLM network error request_id={request_id}: {type(exc).__name__}",
                    error_code=ErrorCode.LLM_TIMEOUT,
                    retryable=True,
                    request_id=request_id,
                    detail={"exception": type(exc).__name__},
                )

            if attempt < self.max_retries:
                backoff = min(0.25 * (2 ** attempt), 1.0)
                jitter = random.uniform(0.0, min(0.25, backoff * 0.5))
                time.sleep(backoff + jitter)

        self._record_failure()
        self.last_latency_ms = round((time.perf_counter() - started) * 1000, 2)
        raise last_error or LLMError(
            f"LLM request failed request_id={request_id}",
            error_code=ErrorCode.LLM_TIMEOUT,
            request_id=request_id,
        )

    def _extract_choice_content(self, response, request_id: str) -> str:
        try:
            data = response.json()
        except Exception as exc:
            raise LLMError(
                f"LLM response is not valid JSON request_id={request_id}",
                error_code=ErrorCode.LLM_SCHEMA_ERROR,
                retryable=False,
                request_id=request_id,
            ) from exc

        usage = data.get("usage")
        if isinstance(usage, dict):
            self.last_usage = usage

        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise LLMError(
                f"LLM response missing choices request_id={request_id}",
                error_code=ErrorCode.LLM_SCHEMA_ERROR,
                retryable=False,
                request_id=request_id,
            )

        choice = choices[0]
        msg = choice.get("message", {})
        if self._deepseek_official and msg.get("reasoning_content"):
            raise LLMError(
                "模型返回了不应出现的思维链，请检查服务配置",
                error_code=ErrorCode.LLM_SCHEMA_ERROR,
                retryable=False,
                request_id=request_id,
            )

        content = msg.get("content", "")
        if not content:
            raise LLMError(
                f"LLM 返回空 content。finish_reason={choice.get('finish_reason')}, "
                f"message keys={list(msg.keys())}",
                error_code=ErrorCode.LLM_SCHEMA_ERROR,
                retryable=False,
                request_id=request_id,
            )
        return content

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.3,
        max_tokens: int = 32768,
        response_format: dict = None,
    ) -> str:
        payload = {
            "model": self.default_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if self._deepseek_official:
            payload["thinking"] = {"type": "disabled"}
        if response_format:
            payload["response_format"] = response_format

        response, request_id = self._post(payload)
        return self._extract_choice_content(response, request_id)

    def extract_entities(self, text: str, chunk_id: str = "", chunk_preview: str = "") -> Dict:
        """从已格式化好的提示词文本中提取实体关系 —— text 已是完整的用户提示词"""
        messages = [
            {
                "role": "system",
                "content": "你是信息提取专家。只输出JSON，不要思考过程，不要解释，不要Markdown。",
            },
            {
                "role": "user",
                "content": text,
            },
        ]

        payload = {
            "model": self.default_model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": False,
            "response_format": {"type": "json_object"},
        }
        if self._deepseek_official:
            payload["thinking"] = {"type": "disabled"}

        content = ""
        request_id = ""
        try:
            response, request_id = self._post(payload)
            content = self._extract_choice_content(response, request_id)
            result = self._parse_json_response(content, request_id=request_id)
            self._save_response_log(text, content, chunk_id, chunk_preview, success=True, request_id=request_id)
            return result
        except LLMError:
            self._save_response_log(text, content, chunk_id, chunk_preview, success=False, request_id=request_id or self.last_request_id)
            raise
        except Exception as e:
            self._save_response_log(text, content, chunk_id, chunk_preview, success=False, request_id=request_id or self.last_request_id)
            raise LLMError(
                f"实体提取请求失败: {e}",
                error_code=ErrorCode.INTERNAL_ERROR,
                request_id=request_id or self.last_request_id,
            ) from e

    def _save_response_log(self, prompt: str, response: str, chunk_id: str,
                           chunk_preview: str, *, success: bool, request_id: str = ""):
        """保存不含原始 prompt 的 LLM 审计日志，避免文档内容泄漏。"""
        subdir = "runtime" if success else "error"
        log_dir = Path("log") / subdir
        log_dir.mkdir(parents=True, exist_ok=True)

        # 移除 Windows 文件名非法字符：< > : " / \ | ? *
        preview = re.sub(r'[<>:"/\\|?*]', '_', chunk_preview[:10])
        preview = preview.replace("\n", " ").strip() or "unknown"
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"chunk_{preview}_{chunk_id}_{ts}.log"
        filepath = log_dir / filename

        with open(filepath, "w", encoding="utf-8") as f:
            f.write("=" * 60 + "\n")
            f.write(f"CHUNK_ID: {chunk_id}\n")
            f.write(f"TIMESTAMP: {ts}\nREQUEST_ID: {request_id}\n")
            f.write(f"LATENCY_MS: {self.last_latency_ms}\n")
            if self.last_usage:
                f.write(f"USAGE: {json.dumps(self.last_usage, ensure_ascii=False)}\n")
            f.write("=" * 60 + "\n\n")
            f.write(f"PROMPT_CHARS: {len(prompt)}\nRESPONSE_CHARS: {len(response)}\n")
            if self.log_prompts:
                f.write("\n>>> INPUT (PROMPT):\n\n")
                f.write(prompt[:2000])
                f.write("\n\n>>> OUTPUT (RESPONSE):\n\n")
                f.write(response[:2000] if response else "(empty)")

    @staticmethod
    def _parse_json_response(response: str, *, request_id: str = "") -> dict:
        """鲁棒 JSON 解析：处理 LLM 常见的格式问题"""
        text = response.strip()

        # 去除 markdown 代码块
        for fence in ("```json", "```"):
            text = text.replace(fence, "")

        # 尝试1：直接解析
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

        # 尝试2：修复尾逗号（LLM 常见错误： ] 前的逗号，} 前的逗号）
        text = re.sub(r",\s*\]", "]", text)
        text = re.sub(r",\s*\}", "}", text)

        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

        # 尝试3：如果 JSON 被截断（缺 }），尝试补全
        if text.count("{") > text.count("}"):
            text += "}" * (text.count("{") - text.count("}"))
        if text.count("[") > text.count("]"):
            text += "]" * (text.count("[") - text.count("]"))
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

        raise LLMError(
            f"JSON 解析失败。响应长度={len(response)}, "
            f"尾部200字符: ...{response[-200:] if response else '(empty)'}",
            error_code=ErrorCode.LLM_SCHEMA_ERROR,
            retryable=False,
            request_id=request_id or None,
        )

    def summarize(self, texts: List[str], query: str = None) -> str:
        combined = "\n---\n".join(texts[:5])

        messages = [
            {
                "role": "user",
                "content": (
                    f"总结以下内容，提取关键信息和要点：\n\n{combined[:3000]}\n\n"
                    f"{'针对问题：' + query if query else '请简明扼要总结：'}"
                ),
            }
        ]

        return self.chat(messages, temperature=0.3)

    def answer(self, context: str, query: str) -> str:
        messages = self._build_answer_messages(context, query)
        return self.chat(messages, temperature=0.4)

    @staticmethod
    def _build_answer_messages(context: str, query: str) -> List[Dict[str, str]]:
        return [
            {
                "role": "system",
                "content": "你是专业领域知识助手。只能依据提供的原文回答，事实后必须引用原文的完整块ID，格式为[块ID]；不要引用图谱路径编号，不要编造引用。证据不足时明确说明，禁止编造事实。原文没有提到某种关系，不代表该关系不存在；不能将未说明的内容断言为否定事实。",
            },
            {
                "role": "user",
                "content": (
                    f"根据以下知识内容回答问题：\n\n知识内容：\n{context[:48000]}\n\n"
                    f"用户问题：{query}\n\n要求：直接回答问题并引用原文块ID。只陈述原文明示或能可靠推得的内容；如果原文没有说明，明确指出而不要推测。\n\n回答："
                ),
            },
        ]

    def stream_answer(self, context: str, query: str):
        """真实 SSE token 级流式问答：开启 stream=True 逐行解析 OpenAI delta 增量片段。"""
        payload = {
            "model": self.default_model,
            "messages": self._build_answer_messages(context, query),
            "temperature": 0.4,
            "max_tokens": self.max_tokens,
            "stream": True,
        }
        if self._deepseek_official:
            payload["thinking"] = {"type": "disabled"}

        response, request_id = self._post(payload, stream=True)
        try:
            for raw_line in response.iter_lines(decode_unicode=True):
                if not raw_line:
                    continue
                line = raw_line.decode("utf-8", errors="ignore") if isinstance(raw_line, bytes) else str(raw_line)
                line = line.strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    event = json.loads(data_str)
                except ValueError:
                    continue
                usage = event.get("usage")
                if isinstance(usage, dict):
                    self.last_usage = usage
                choices = event.get("choices") or []
                if not choices:
                    continue
                delta = (choices[0].get("delta") or {})
                if self._deepseek_official and delta.get("reasoning_content"):
                    raise LLMError(
                        "流式响应返回了不应出现的思维链",
                        error_code=ErrorCode.LLM_SCHEMA_ERROR,
                        retryable=False,
                        request_id=request_id,
                    )
                piece = delta.get("content")
                if piece:
                    yield piece
        finally:
            if hasattr(response, "close"):
                response.close()
