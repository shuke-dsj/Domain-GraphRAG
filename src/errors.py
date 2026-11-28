"""统一错误码与结构化领域异常体系"""

from __future__ import annotations

from enum import StrEnum
from typing import Any


class ErrorCode(StrEnum):
    CONFIG_ERROR = "CONFIG_ERROR"
    INPUT_ERROR = "INPUT_ERROR"
    AUTH_FORBIDDEN = "AUTH_FORBIDDEN"
    CONFLICT_VERSION_MISMATCH = "CONFLICT_VERSION_MISMATCH"
    OCR_FAILED = "OCR_FAILED"
    LLM_TIMEOUT = "LLM_TIMEOUT"
    LLM_RATE_LIMIT = "LLM_RATE_LIMIT"
    LLM_SCHEMA_ERROR = "LLM_SCHEMA_ERROR"
    NEO4J_UNAVAILABLE = "NEO4J_UNAVAILABLE"
    INDEX_DIMENSION_MISMATCH = "INDEX_DIMENSION_MISMATCH"
    INDEX_NOT_READY = "INDEX_NOT_READY"
    RETRIEVAL_EMPTY = "RETRIEVAL_EMPTY"
    RETRIEVAL_FILTERED = "RETRIEVAL_FILTERED"
    CITATION_MISSING = "CITATION_MISSING"
    RECOVERY_FAILED = "RECOVERY_FAILED"
    INTERNAL_ERROR = "INTERNAL_ERROR"


ERROR_META: dict[ErrorCode, dict[str, Any]] = {
    ErrorCode.CONFIG_ERROR: {"http_status": 400, "exit_code": 2, "retryable": False},
    ErrorCode.INPUT_ERROR: {"http_status": 400, "exit_code": 2, "retryable": False},
    ErrorCode.AUTH_FORBIDDEN: {"http_status": 403, "exit_code": 3, "retryable": False},
    ErrorCode.CONFLICT_VERSION_MISMATCH: {"http_status": 409, "exit_code": 4, "retryable": False},
    ErrorCode.OCR_FAILED: {"http_status": 422, "exit_code": 5, "retryable": False},
    ErrorCode.LLM_TIMEOUT: {"http_status": 503, "exit_code": 6, "retryable": True},
    ErrorCode.LLM_RATE_LIMIT: {"http_status": 429, "exit_code": 6, "retryable": True},
    ErrorCode.LLM_SCHEMA_ERROR: {"http_status": 502, "exit_code": 6, "retryable": False},
    ErrorCode.NEO4J_UNAVAILABLE: {"http_status": 503, "exit_code": 7, "retryable": True},
    ErrorCode.INDEX_DIMENSION_MISMATCH: {"http_status": 503, "exit_code": 8, "retryable": False},
    ErrorCode.INDEX_NOT_READY: {"http_status": 503, "exit_code": 8, "retryable": False},
    ErrorCode.RETRIEVAL_EMPTY: {"http_status": 200, "exit_code": 0, "retryable": False},
    ErrorCode.RETRIEVAL_FILTERED: {"http_status": 200, "exit_code": 0, "retryable": False},
    ErrorCode.CITATION_MISSING: {"http_status": 200, "exit_code": 0, "retryable": False},
    ErrorCode.RECOVERY_FAILED: {"http_status": 500, "exit_code": 9, "retryable": False},
    ErrorCode.INTERNAL_ERROR: {"http_status": 500, "exit_code": 1, "retryable": False},
}


class GraphRAGError(RuntimeError):
    """系统统一异常基类，携带标准错误码、重试标志和退出码映射。"""

    default_code: ErrorCode = ErrorCode.INTERNAL_ERROR

    def __init__(
        self,
        message: str,
        *,
        error_code: ErrorCode | None = None,
        retryable: bool | None = None,
        request_id: str | None = None,
        detail: dict[str, Any] | None = None,
    ):
        super().__init__(message)
        self.error_code = error_code or self.default_code
        meta = ERROR_META.get(self.error_code, ERROR_META[ErrorCode.INTERNAL_ERROR])
        self.retryable = meta["retryable"] if retryable is None else retryable
        self.http_status: int = meta["http_status"]
        self.exit_code: int = meta["exit_code"]
        self.request_id = request_id
        self.detail: dict[str, Any] = dict(detail or {})

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "error_code": self.error_code.value,
            "message": str(self),
            "retryable": self.retryable,
            "http_status": self.http_status,
        }
        if self.request_id:
            payload["request_id"] = self.request_id
        if self.detail:
            payload["detail"] = self.detail
        return payload


class ConfigError(GraphRAGError, ValueError):
    """配置校验或启动期环境检查错误（同时兼容 ValueError）。"""

    default_code = ErrorCode.CONFIG_ERROR


class InputError(GraphRAGError, ValueError):
    """用户输入、文件或格式校验错误（同时兼容 ValueError）。"""

    default_code = ErrorCode.INPUT_ERROR


class ConflictVersionError(GraphRAGError, ValueError):
    """文档版本或 Manifest 指纹冲突错误（同时兼容 ValueError）。"""

    default_code = ErrorCode.CONFLICT_VERSION_MISMATCH


class LLMError(GraphRAGError):
    """LLM 调用、限流、超时或结构化输出错误。"""

    default_code = ErrorCode.INTERNAL_ERROR


class StorageError(GraphRAGError):
    """图数据库或持久化存储错误。"""

    default_code = ErrorCode.NEO4J_UNAVAILABLE


class VectorIndexError(GraphRAGError, ValueError):
    """向量索引就绪状态或维度不匹配错误（同时兼容 ValueError）。"""

    default_code = ErrorCode.INDEX_NOT_READY


class OCRError(GraphRAGError):
    """PDF 解析与 OCR 子进程错误。"""

    default_code = ErrorCode.OCR_FAILED
