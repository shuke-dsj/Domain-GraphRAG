"""Load configured sentence embedding models with thread-safe process caching."""

from __future__ import annotations

from pathlib import Path
import threading

from sentence_transformers import SentenceTransformer

_MODEL_CACHE_LOCK = threading.Lock()
_MODEL_CACHE: dict[tuple[str, str, bool], SentenceTransformer] = {}


def _normalize_model_key(model_name: str, device: str, offline_mode: bool) -> tuple[tuple[int, str, str, bool], str, bool]:
    model_path = Path(model_name).expanduser()
    is_local = model_path.is_dir()
    resolved = str(model_path.resolve()) if is_local else model_name
    local_only = bool(is_local or offline_mode)
    return (id(SentenceTransformer), resolved, device, local_only), resolved, local_only


def load_embedding_model(model_name: str, device: str, *, offline_mode: bool = False):
    """Use only local files for model directories and offline configurations, reusing cached instances."""
    key, resolved, local_only = _normalize_model_key(model_name, device, offline_mode)
    with _MODEL_CACHE_LOCK:
        cached = _MODEL_CACHE.get(key)
        if cached is not None:
            return cached
        model = SentenceTransformer(resolved, device=device, local_files_only=local_only)
        _MODEL_CACHE[key] = model
        return model


def clear_embedding_model_cache() -> None:
    """Clear process-level cached SentenceTransformer instances (primarily for tests)."""
    with _MODEL_CACHE_LOCK:
        _MODEL_CACHE.clear()
