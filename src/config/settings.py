"""配置加载器 —— 读取 YAML 配置文件 + .env + 环境变量覆盖敏感信息"""

from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
from typing import Any
import warnings

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, ValidationError
import yaml

from src.errors import ConfigError


class _SettingsSchema(BaseModel):
    """核心配置段落类型约束模型（与白名单键校验协同生效）。"""

    model_config = ConfigDict(extra="allow")
    llm: dict[str, Any] = Field(default_factory=dict)
    neo4j: dict[str, Any] = Field(default_factory=dict)
    paths: dict[str, Any] = Field(default_factory=dict)
    domain: str = "general.yaml"
    embedding: dict[str, Any] = Field(default_factory=dict)
    extraction: dict[str, Any] = Field(default_factory=dict)
    retrieval: dict[str, Any] = Field(default_factory=dict)
    reranker: dict[str, Any] = Field(default_factory=dict)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# 自动加载项目根目录的 .env 文件
_dotenv_path = PROJECT_ROOT / ".env"
if _dotenv_path.exists():
    load_dotenv(_dotenv_path)
else:
    warnings.warn(
        f".env file not found at {_dotenv_path}. "
        f"Copy .env.example to .env and fill in your credentials."
    )

_ALLOWED_TOP_KEYS = frozenset({
    "llm",
    "neo4j",
    "paths",
    "domain",
    "embedding",
    "extraction",
    "retrieval",
    "reranker",
})

_ALLOWED_SECTION_KEYS: dict[str, frozenset[str]] = {
    "llm": frozenset({
        "provider",
        "base_url",
        "default_model",
        "api_key",
        "backup_base_url",
        "backup_model",
        "max_inflight",
        "temperature",
        "max_tokens",
        "timeout",
        "connect_timeout",
        "max_retries",
        "log_prompts",
    }),
    "neo4j": frozenset({
        "uri",
        "user",
        "password",
        "database",
        "graph",
        "max_connection_pool_size",
        "connection_acquisition_timeout",
    }),
    "paths": frozenset({
        "data_dir",
        "output_dir",
        "extracted_dir",
        "domain_config_dir",
    }),
    "embedding": frozenset({
        "model_name",
        "device",
        "offline_mode",
        "hf_endpoint",
        "versioned_index",
    }),
    "extraction": frozenset({
        "chunk_target_tokens",
        "chunk_min_tokens",
        "child_target_tokens",
        "child_overlap_tokens",
        "similarity_threshold",
        "max_concurrent",
    }),
    "retrieval": frozenset({
        "top_n_paths",
        "top_k_entities",
        "reranker_threshold",
        "default_hop_depth",
        "enable_query_rewrite",
        "faithfulness_check",
    }),
    "reranker": frozenset({
        "model_name",
        "device",
        "max_candidates",
    }),
}

_SENSITIVE_KEY_PATHS = (
    ("llm", "api_key"),
    ("neo4j", "password"),
)


def _check_cuda_available() -> bool:
    """检查当前 PyTorch 运行环境是否具备可用的 CUDA 设备。"""
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _is_positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _is_positive_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0


class Settings:
    """配置管理，按配置文件路径缓存，环境变量优先覆盖。"""

    _instances: dict[str, "Settings"] = {}

    def __init__(self, config_path: str | Path = "config.yaml"):
        path = Path(config_path).expanduser()
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        self.config_path = path.resolve()
        if not self.config_path.exists():
            raise ConfigError(f"配置文件不存在: {self.config_path}")
        with self.config_path.open("r", encoding="utf-8") as f:
            self._data = yaml.safe_load(f)
        if not isinstance(self._data, dict):
            raise ConfigError(f"配置文件必须是 YAML 对象: {self.config_path}")

        # 环境变量覆盖敏感配置
        self._apply_env_overrides()
        self._validate()
        self._resolve_paths()

    @classmethod
    def load(cls, config_path: str | Path = "config.yaml") -> "Settings":
        path = Path(config_path).expanduser()
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        key = str(path.resolve())
        if key not in cls._instances:
            cls._instances[key] = cls(path)
        return cls._instances[key]

    @classmethod
    def reset_cache(cls):
        """测试或配置热切换时清除已缓存的配置实例。"""
        cls._instances.clear()

    def _validate(self):
        """在加载期拒绝未知键、非法类型、越界阈值及不匹配的设备配置。"""
        unknown_top = sorted(set(self._data.keys()) - _ALLOWED_TOP_KEYS)
        if unknown_top:
            raise ConfigError(f"存在未知配置顶层键: {unknown_top}")

        try:
            _SettingsSchema(**self._data)
        except ValidationError as exc:
            raise ConfigError(f"配置结构校验失败: {exc}") from exc

        llm = self._data.get("llm", {})
        neo4j = self._data.get("neo4j", {})
        paths = self._data.get("paths", {})
        extraction = self._data.get("extraction", {})
        retrieval = self._data.get("retrieval", {})
        embedding = self._data.get("embedding", {})
        reranker = self._data.get("reranker", {})

        sections = {
            "llm": llm,
            "neo4j": neo4j,
            "paths": paths,
            "extraction": extraction,
            "retrieval": retrieval,
            "embedding": embedding,
            "reranker": reranker,
        }
        for section_name, section in sections.items():
            if not isinstance(section, dict):
                raise ConfigError(f"{section_name} 必须是 YAML 对象")
            allowed = _ALLOWED_SECTION_KEYS[section_name]
            unknown_keys = sorted(set(section.keys()) - allowed)
            if unknown_keys:
                raise ConfigError(f"{section_name} 存在未知配置键: {unknown_keys}")

        if not llm.get("base_url") or not llm.get("default_model"):
            raise ConfigError("llm.base_url 和 llm.default_model 必须配置")
        if not neo4j.get("uri"):
            raise ConfigError("neo4j.uri 必须配置")
        if "domain" in self._data and (not isinstance(self._data["domain"], str) or not self._data["domain"].strip()):
            raise ConfigError("domain 必须是非空字符串")

        positive_ints = {
            "extraction.chunk_target_tokens": extraction.get("chunk_target_tokens"),
            "extraction.chunk_min_tokens": extraction.get("chunk_min_tokens"),
            "retrieval.top_n_paths": retrieval.get("top_n_paths"),
            "retrieval.default_hop_depth": retrieval.get("default_hop_depth"),
        }
        for key, value in positive_ints.items():
            if not _is_positive_int(value):
                raise ConfigError(f"{key} 必须是正整数")

        if extraction["chunk_min_tokens"] > extraction["chunk_target_tokens"]:
            raise ConfigError("extraction.chunk_min_tokens 不能大于 chunk_target_tokens")

        optional_positive_ints = {
            "extraction.child_target_tokens": extraction.get("child_target_tokens"),
            "extraction.max_concurrent": extraction.get("max_concurrent"),
            "retrieval.top_k_entities": retrieval.get("top_k_entities"),
            "reranker.max_candidates": reranker.get("max_candidates"),
            "neo4j.max_connection_pool_size": neo4j.get("max_connection_pool_size"),
            "llm.max_inflight": llm.get("max_inflight"),
        }
        for key, value in optional_positive_ints.items():
            if value is not None and not _is_positive_int(value):
                raise ConfigError(f"{key} 必须是正整数")

        child_overlap = extraction.get("child_overlap_tokens")
        if child_overlap is not None and (
            not isinstance(child_overlap, int) or isinstance(child_overlap, bool) or child_overlap < 0
        ):
            raise ConfigError("extraction.child_overlap_tokens 必须是非负整数")

        if "versioned_index" in embedding and not isinstance(embedding.get("versioned_index"), bool):
            raise ConfigError("embedding.versioned_index 必须是布尔值")

        if "similarity_threshold" in extraction and extraction["similarity_threshold"] is not None:
            warnings.warn(
                "extraction.similarity_threshold is deprecated (module 5 uses domain_config.disambiguation thresholds)",
                DeprecationWarning,
                stacklevel=2,
            )
            threshold = extraction["similarity_threshold"]
            if (
                not isinstance(threshold, (int, float))
                or isinstance(threshold, bool)
                or not 0.0 <= float(threshold) <= 1.0
            ):
                raise ConfigError("extraction.similarity_threshold 必须在 [0.0, 1.0] 范围内")

        if not _is_positive_number(llm.get("timeout", 120)):
            raise ConfigError("llm.timeout 必须是正数")
        if llm.get("connect_timeout") is not None and not _is_positive_number(llm.get("connect_timeout")):
            raise ConfigError("llm.connect_timeout 必须是正数")
        if neo4j.get("connection_acquisition_timeout") is not None and not _is_positive_number(
            neo4j.get("connection_acquisition_timeout")
        ):
            raise ConfigError("neo4j.connection_acquisition_timeout 必须是正数")

        max_retries = llm.get("max_retries", 2)
        if not isinstance(max_retries, int) or isinstance(max_retries, bool) or not 0 <= max_retries <= 5:
            raise ConfigError("llm.max_retries 必须是 0 到 5 的整数")

        cuda_needed_by: list[str] = []
        for section_name, values in (("embedding", embedding), ("reranker", reranker)):
            device = values.get("device")
            if device not in (None, "cpu", "cuda"):
                raise ConfigError(f"{section_name}.device 只支持 cpu 或 cuda")
            if device == "cuda":
                cuda_needed_by.append(f"{section_name}.device")

        if cuda_needed_by and not _check_cuda_available():
            raise ConfigError(f"{', '.join(cuda_needed_by)} 配置为 cuda，但当前环境 CUDA 不可用")

    def _apply_env_overrides(self):
        # ── HuggingFace 配置（必须在任何模型加载前设置）──
        emb = self._data.get("embedding")
        if isinstance(emb, dict):
            if emb.get("offline_mode"):
                os.environ["TRANSFORMERS_OFFLINE"] = "1"
                os.environ["HF_DATASETS_OFFLINE"] = "1"
            if emb.get("hf_endpoint"):
                os.environ["HF_ENDPOINT"] = emb["hf_endpoint"]

        # ── LLM ──
        llm = self._data.setdefault("llm", {})
        if isinstance(llm, dict):
            if os.getenv("LLM_API_KEY"):
                llm["api_key"] = os.getenv("LLM_API_KEY")
            if os.getenv("LLM_BASE_URL"):
                llm["base_url"] = os.getenv("LLM_BASE_URL")
            if os.getenv("LLM_DEFAULT_MODEL"):
                llm["default_model"] = os.getenv("LLM_DEFAULT_MODEL")

        # ── Neo4j ──
        neo4j = self._data.setdefault("neo4j", {})
        if isinstance(neo4j, dict):
            if os.getenv("NEO4J_URI"):
                neo4j["uri"] = os.getenv("NEO4J_URI")
            if os.getenv("NEO4J_USER"):
                neo4j["user"] = os.getenv("NEO4J_USER")
            if os.getenv("NEO4J_PASSWORD"):
                neo4j["password"] = os.getenv("NEO4J_PASSWORD")
            if os.getenv("NEO4J_DATABASE"):
                neo4j["database"] = os.getenv("NEO4J_DATABASE")
            if os.getenv("GRAPHRAG_GRAPH"):
                neo4j["graph"] = os.getenv("GRAPHRAG_GRAPH")

        if os.getenv("GRAPHRAG_EXTRACTED_DIR"):
            paths = self._data.setdefault("paths", {})
            if isinstance(paths, dict):
                paths["extracted_dir"] = os.getenv("GRAPHRAG_EXTRACTED_DIR")

    def _resolve_paths(self):
        """将相对 paths.* 与本地存在的模型路径统一锚定至 PROJECT_ROOT，屏蔽进程 cwd 差异。"""
        base_dir = self.config_path.parent if self.config_path.exists() else PROJECT_ROOT
        paths = self._data.get("paths")
        if isinstance(paths, dict):
            for key, raw_val in list(paths.items()):
                if isinstance(raw_val, str) and raw_val.strip():
                    p = Path(raw_val).expanduser()
                    if not p.is_absolute():
                        # 优先按 config_path 同级（兼顾测试临时目录），否则锚定 PROJECT_ROOT
                        cand = (base_dir / p) if (base_dir != PROJECT_ROOT and (base_dir / p).exists()) else (PROJECT_ROOT / p)
                        paths[key] = str(cand.resolve())
        for sec_name in ("embedding", "reranker"):
            sec = self._data.get(sec_name)
            if isinstance(sec, dict) and isinstance(sec.get("model_name"), str):
                raw_m = sec["model_name"].strip()
                p = Path(raw_m).expanduser()
                if raw_m and not p.is_absolute():
                    root_cand = PROJECT_ROOT / p
                    if root_cand.exists():
                        sec["model_name"] = str(root_cand.resolve())

    @staticmethod
    def resolve_path(path_value: str | Path) -> Path:
        """将相对路径统一相对于项目根目录解析为绝对路径。"""
        path = Path(path_value).expanduser()
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        return path.resolve()

    def effective_config(self, *, redact: bool = True) -> dict[str, Any]:
        """返回生效配置的副本；默认屏蔽敏感凭证字段。"""
        data = copy.deepcopy(self._data)
        if redact:
            for section, key in _SENSITIVE_KEY_PATHS:
                sec = data.get(section)
                if isinstance(sec, dict) and sec.get(key):
                    sec[key] = "***"
        return data

    def config_hash(self) -> str:
        """计算不含敏感明文的稳定配置指纹，用于 Manifest 一致性校验。"""
        canonical = json.dumps(
            self.effective_config(redact=True),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def get(self, key: str, default: Any = None) -> Any:
        keys = key.split(".")
        val = self._data
        for k in keys:
            if isinstance(val, dict):
                val = val.get(k)
            else:
                return default
            if val is None:
                return default
        return val

    @property
    def llm(self) -> dict:
        return self._data.get("llm", {})

    @property
    def neo4j(self) -> dict:
        return self._data.get("neo4j", {})

    @property
    def paths(self) -> dict:
        return self._data.get("paths", {})

    @property
    def domain(self) -> str:
        return self._data.get("domain", "general.yaml")

    @property
    def embedding(self) -> dict:
        return self._data.get("embedding", {})

    @property
    def extraction(self) -> dict:
        return self._data.get("extraction", {})

    @property
    def retrieval(self) -> dict:
        return self._data.get("retrieval", {})

    @property
    def reranker(self) -> dict:
        return self._data.get("reranker", {})
