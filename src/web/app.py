"""部门级知识图谱与 GraphRAG API —— 单例资源池、分片会话锁、分级探针、SSE 流式问答与文档 GC"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, contextmanager
import hashlib
import inspect
import json
import logging
import os
from pathlib import Path
import shutil
import sqlite3
import threading
import time
from typing import Literal
import uuid

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from main import create_llm
from src.config.settings import Settings
from src.errors import ErrorCode, GraphRAGError
from src.pipeline.conversation import ConversationManager
from src.pipeline.ingestion import IngestionPipeline
from src.pipeline.query import QueryPipeline
from src.retrieval.atomic_tools import AtomicTools
from src.storage.lifecycle import DocumentLifecycleManager
from src.storage.neo4j_client import Neo4jClient
from src.storage.vector_index import VectorIndexManager

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
settings = Settings.load(str(ROOT / "config.yaml"))
DATA = ROOT / settings.paths.get("extracted_dir", "extracted") / "web"
DB = DATA / "jobs.sqlite3"
INGEST_WORKERS = max(1, int(os.getenv("INGEST_WORKERS", "2")))
executor = ThreadPoolExecutor(max_workers=INGEST_WORKERS)

# 按会话 ID 分片加锁，彻底解除全局串行阻塞
_session_locks: dict[str, threading.Lock] = {}
_session_locks_guard = threading.Lock()

# 进程级单例缓存（以工厂函数身份与配置路径为签名，兼顾生产复用与测试 Mock 隔离）
_pool_lock = threading.Lock()
_cached_pipeline = None
_cached_pipeline_sig = None
_cached_client = None
_cached_client_sig = None


def _get_session_lock(session_id: str) -> threading.Lock:
    with _session_locks_guard:
        lock = _session_locks.get(session_id)
        if lock is None:
            lock = threading.Lock()
            _session_locks[session_id] = lock
        return lock


def reset_runtime_caches():
    """关闭并清空单例资源缓存（用于 lifespan 退出或配置热切换）。"""
    global _cached_pipeline, _cached_pipeline_sig, _cached_client, _cached_client_sig
    with _pool_lock:
        if _cached_pipeline is not None and hasattr(_cached_pipeline, "close"):
            try:
                _cached_pipeline.close()
            except Exception:
                pass
        if _cached_client is not None and hasattr(_cached_client, "close"):
            try:
                _cached_client.close()
            except Exception:
                pass
        _cached_pipeline = None
        _cached_pipeline_sig = None
        _cached_client = None
        _cached_client_sig = None


def _settings_signature() -> str:
    if hasattr(settings, "config_hash") and callable(settings.config_hash):
        return settings.config_hash()
    payload = {
        "config_path": str(getattr(settings, "config_path", "")),
        "domain": getattr(settings, "domain", ""),
        "neo4j": {k: v for k, v in (getattr(settings, "neo4j", {}) or {}).items() if k != "password"},
        "embedding": getattr(settings, "embedding", {}),
        "extraction": getattr(settings, "extraction", {}),
        "retrieval": getattr(settings, "retrieval", {}),
        "reranker": getattr(settings, "reranker", {}),
        "llm": {k: v for k, v in (getattr(settings, "llm", {}) or {}).items() if k != "api_key"},
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def get_query_pipeline():
    """获取进程级复用的 QueryPipeline 单例，签名覆盖完整配置指纹，变更时自动安全重建。"""
    global _cached_pipeline, _cached_pipeline_sig
    sig = (id(QueryPipeline), id(create_llm), str(getattr(settings, "config_path", "")), _settings_signature())
    with _pool_lock:
        if _cached_pipeline is not None and _cached_pipeline_sig == sig:
            return _cached_pipeline
        if _cached_pipeline is not None and hasattr(_cached_pipeline, "close"):
            try:
                _cached_pipeline.close()
            except Exception:
                pass
            _cached_pipeline = None
        llm = create_llm(settings)
        pipeline = QueryPipeline(settings, llm)
        _cached_pipeline = pipeline
        _cached_pipeline_sig = sig
        return _cached_pipeline


def _build_neo4j_client():
    c = settings.neo4j
    return Neo4jClient(
        uri=c.get("uri", "bolt://localhost:7687"),
        user=c.get("user", "neo4j"),
        password=c.get("password", ""),
        database=c.get("database", "neo4j"),
        graph_name=c.get("graph", "default"),
        max_connection_pool_size=int(c.get("max_connection_pool_size") or 50),
        connection_acquisition_timeout=float(c.get("connection_acquisition_timeout") or 60.0),
    )


# 保留旧别名以兼容外部测试导入/patch
client = _build_neo4j_client


def get_neo4j_client():
    """获取进程级复用的 Neo4jClient 连接池单例（配置/图名/凭证变更自动重建）。"""
    global _cached_client, _cached_client_sig
    neo = settings.neo4j or {}
    sig = (
        id(client),
        id(Neo4jClient),
        neo.get("uri"),
        neo.get("user"),
        neo.get("database"),
        neo.get("graph"),
        neo.get("password"),
        _settings_signature(),
    )
    with _pool_lock:
        if _cached_client is not None and _cached_client_sig == sig:
            return _cached_client
        if _cached_client is not None and hasattr(_cached_client, "close"):
            try:
                _cached_client.close()
            except Exception:
                pass
            _cached_client = None
        c = client()
        _cached_client = c
        _cached_client_sig = sig
        return _cached_client


@contextmanager
def connect():
    DATA.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(DB, timeout=30, check_same_thread=False)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA busy_timeout=30000;")
    try:
        with db:
            yield db
    finally:
        db.close()


def init_db():
    with connect() as db:
        db.execute("PRAGMA journal_mode=WAL;")
        db.execute("PRAGMA synchronous=NORMAL;")
        db.execute(
            "CREATE TABLE IF NOT EXISTS jobs ("
            "id TEXT PRIMARY KEY, name TEXT NOT NULL, text TEXT NOT NULL, "
            "status TEXT NOT NULL, stage TEXT NOT NULL, done INTEGER DEFAULT 0, "
            "total INTEGER DEFAULT 0, error TEXT DEFAULT '', updated TEXT DEFAULT CURRENT_TIMESTAMP)"
        )
        db.execute(
            "CREATE TABLE IF NOT EXISTS chat_sessions ("
            "id TEXT PRIMARY KEY, title TEXT NOT NULL, "
            "created TEXT DEFAULT CURRENT_TIMESTAMP, updated TEXT DEFAULT CURRENT_TIMESTAMP)"
        )
        db.execute(
            "CREATE TABLE IF NOT EXISTS chat_turns ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL, "
            "question TEXT NOT NULL, result TEXT NOT NULL, entities TEXT NOT NULL, "
            "created TEXT DEFAULT CURRENT_TIMESTAMP, FOREIGN KEY(session_id) REFERENCES chat_sessions(id))"
        )
        db.execute(
            "UPDATE jobs SET status='interrupted', error='服务中断，请重试', updated=CURRENT_TIMESTAMP "
            "WHERE status IN ('queued','running')"
        )


def _upload_file_path(job_id: str) -> Path:
    return DATA / "uploads" / f"{job_id}.txt"


def _write_upload_text(job_id: str, text: str) -> Path:
    path = _upload_file_path(job_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".txt.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return path


def _turn_file_path(session_id: str, turn_key: str) -> Path:
    return DATA / "turns" / session_id / f"{turn_key}.json"


def _write_turn_result(session_id: str, result: dict) -> str:
    """将完整问答载荷（含 answer 与 sources 原文）外置至文件仓，SQLite 仅留摘要引用。"""
    turn_key = uuid.uuid4().hex
    path = _turn_file_path(session_id, turn_key)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    stub = {
        "_external_ref": f"turns/{session_id}/{turn_key}.json",
        "answer_preview": str(result.get("answer", ""))[:120],
        "retrieval_status": result.get("retrieval_status", "ok"),
    }
    return json.dumps(stub, ensure_ascii=False)


def _load_turn_result(raw: str) -> dict:
    """加载外置或兼容旧版内联 JSON 的问答结果。"""
    data = json.loads(raw)
    if isinstance(data, dict) and data.get("_external_ref"):
        ext_path = DATA / str(data["_external_ref"])
        if ext_path.is_file():
            try:
                return json.loads(ext_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                pass
    return data if isinstance(data, dict) else {}


def _release_session_lock(session_id: str) -> None:
    with _session_locks_guard:
        _session_locks.pop(session_id, None)


def _read_job_text(row) -> str:
    upload_path = _upload_file_path(row["id"])
    if upload_path.is_file():
        return upload_path.read_text(encoding="utf-8")
    return row["text"] or ""


def change(job_id, **values):
    allowed = {"status", "stage", "done", "total", "error"}
    assert set(values) <= allowed
    with connect() as db:
        db.execute(
            "UPDATE jobs SET " + ", ".join(f"{key}=?" for key in values) + ", updated=CURRENT_TIMESTAMP WHERE id=?",
            [*values.values(), job_id],
        )


def _pdf_upload_path(job_id: str) -> Path:
    return DATA / "uploads" / f"{job_id}.pdf"


def _extract_pdf_text(pdf_path: Path, job_id: str) -> str:
    """优先提取数字 PDF 文本；若文本稀疏（扫描件）则调用 OCR 表格重建管线。"""
    import fitz  # type: ignore

    pages_text: list[str] = []
    doc = fitz.open(pdf_path)
    try:
        if getattr(doc, "is_encrypted", False):
            raise GraphRAGError("PDF 已加密，无法解析", error_code=ErrorCode.INPUT_ERROR)
        for idx in range(len(doc)):
            txt = (doc[idx].get_text("text") or "").strip()
            if txt:
                pages_text.append(txt)
    finally:
        if hasattr(doc, "close"):
            doc.close()

    joined = "\n\n".join(pages_text).strip()
    if len(joined) >= 20:
        return joined

    from src.utils.pdf_ocr_extract import extract_pdf

    ocr_out = DATA / "uploads" / f"{job_id}_ocr"
    extract_pdf(pdf_path, ocr_out, dpi=220, lang="chi_sim+eng", extract_embedded=False)
    text_files = sorted((ocr_out / "text").glob("page_*.txt"))
    ocr_joined = "\n\n".join(p.read_text(encoding="utf-8") for p in text_files).strip()
    if not ocr_joined:
        raise GraphRAGError("PDF 未提取出有效文本内容", error_code=ErrorCode.OCR_FAILED)
    return ocr_joined


def work(job_id):
    try:
        with connect() as db:
            row = db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        if row is None:
            return
        doc_text = _read_job_text(row)
        pdf_path = _pdf_upload_path(job_id)
        if not doc_text.strip() and pdf_path.is_file():
            change(job_id, status="running", stage="ocr_extracting", error="")
            doc_text = _extract_pdf_text(pdf_path, job_id)
            _write_upload_text(job_id, doc_text)
        change(job_id, status="running", stage="starting", error="")

        def progress(stage, done, total):
            change(job_id, stage=stage, done=done, total=total)

        IngestionPipeline(settings, create_llm(settings)).run_from_texts(
            [doc_text],
            source_doc=row["name"],
            document_id=job_id,
            progress=progress,
            skip_resolution=False,
        )
        change(job_id, status="completed", stage="completed")
    except Exception as exc:
        logger.exception("Ingestion task failed")
        err_code = exc.error_code.value if isinstance(exc, GraphRAGError) else ErrorCode.INTERNAL_ERROR.value
        change(job_id, status="failed", error=f"{err_code}: 入库失败，请检查服务端日志和配置")


@asynccontextmanager
async def lifespan(app_instance: FastAPI):
    init_db()
    if hasattr(settings, "effective_config"):
        logger.info("Web startup effective config: %s", json.dumps(settings.effective_config(redact=True), ensure_ascii=False))
    yield
    reset_runtime_caches()
    executor.shutdown(wait=False, cancel_futures=True)


app = FastAPI(title="领域GraphRAG Local API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
    allow_headers=["Content-Type", "X-Trace-ID"],
    expose_headers=["X-Trace-ID"],
)


@app.middleware("http")
async def trace_middleware(request: Request, call_next):
    trace_id = request.headers.get("X-Trace-ID") or uuid.uuid4().hex[:16]
    request.state.trace_id = trace_id
    started = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
    response.headers["X-Trace-ID"] = trace_id
    logger.info(
        "http_request method=%s path=%s status=%s duration_ms=%s trace_id=%s",
        request.method,
        request.url.path,
        response.status_code,
        elapsed_ms,
        trace_id,
    )
    return response


@app.exception_handler(GraphRAGError)
async def graphrag_error_handler(request: Request, exc: GraphRAGError):
    trace_id = getattr(request.state, "trace_id", None) or request.headers.get("X-Trace-ID") or uuid.uuid4().hex[:16]
    payload = exc.to_dict()
    payload["detail"] = str(exc)
    payload["trace_id"] = trace_id
    return JSONResponse(status_code=exc.http_status, content=payload, headers={"X-Trace-ID": trace_id})


class DocumentInput(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    text: str = Field(min_length=1, max_length=2_000_000)


class SessionRenameInput(BaseModel):
    title: str = Field(min_length=1, max_length=60)


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    session_id: str | None = None


@app.get("/healthz")
def healthz():
    """Liveness 探针：零外部依赖，确认进程事件循环响应正常。"""
    return {"status": "alive", "service": "graphrag-api"}


@app.get("/readyz")
def readyz():
    """Readiness 探针：零模型冷加载复用单例，检查 Neo4j、三类版本化向量索引、模型设备与 LLM 熔断器。"""
    checks: dict[str, dict] = {}
    emb_cfg = getattr(settings, "embedding", {}) or {}
    rerank_cfg = getattr(settings, "reranker", {}) or {}
    llm_cfg = getattr(settings, "llm", {}) or {}

    emb_model_name = emb_cfg.get("model_name", "paraphrase-multilingual-MiniLM-L12-v2")
    emb_device = emb_cfg.get("device", "cpu")
    rerank_model_name = rerank_cfg.get("model_name", "BAAI/bge-reranker-base")
    rerank_device = rerank_cfg.get("device", "cpu")
    offline_mode = bool(emb_cfg.get("offline_mode", False))

    if not llm_cfg.get("base_url") or not llm_cfg.get("default_model"):
        checks["config"] = {"status": "invalid", "detail": "llm.base_url or default_model missing"}
        return JSONResponse(
            status_code=503,
            content={"status": "not_ready", "error_code": ErrorCode.CONFIG_ERROR.value, "checks": checks},
        )
    if emb_device not in ("cpu", "cuda") or rerank_device not in ("cpu", "cuda"):
        checks["config"] = {"status": "invalid", "detail": "unsupported device"}
        return JSONResponse(
            status_code=503,
            content={"status": "not_ready", "error_code": ErrorCode.CONFIG_ERROR.value, "checks": checks},
        )
    checks["config"] = {"status": "ok"}

    try:
        c = get_neo4j_client()
        c.run("RETURN 1")
        checks["neo4j"] = {"status": "ok", "graph": c.graph_name}
    except Exception as exc:
        return JSONResponse(
            status_code=503,
            content={
                "status": "not_ready",
                "error_code": ErrorCode.NEO4J_UNAVAILABLE.value,
                "checks": {"neo4j": {"status": "unavailable", "detail": type(exc).__name__}},
            },
        )

    from src.embedding import load_embedding_model
    from src.retrieval.reranker import load_reranker_model

    emb_loaded = False
    try:
        emb_model = load_embedding_model(emb_model_name, emb_device, offline_mode=offline_mode)
        emb_loaded = emb_model is not None
    except Exception as exc:
        checks["models"] = {"status": "error", "embedding_loaded": False, "detail": type(exc).__name__}
        return JSONResponse(
            status_code=503,
            content={"status": "not_ready", "error_code": ErrorCode.CONFIG_ERROR.value, "checks": checks},
        )

    rerank_loaded = False
    rerank_detail = ""
    try:
        rm = load_reranker_model(rerank_model_name, rerank_device, offline_mode=offline_mode)
        rerank_loaded = rm is not None
    except Exception as exc:
        rerank_detail = type(exc).__name__

    llm_circuit_open = bool(_cached_pipeline is not None and getattr(getattr(_cached_pipeline, "llm", None), "is_circuit_open", lambda: False)())
    checks["models"] = {
        "embedding_model": emb_model_name,
        "embedding_local_exists": Path(emb_model_name).exists(),
        "embedding_loaded": emb_loaded,
        "reranker_model": rerank_model_name,
        "reranker_local_exists": Path(rerank_model_name).exists(),
        "reranker_loaded": rerank_loaded,
        "reranker_detail": rerank_detail,
        "llm_configured": bool(llm_cfg.get("api_key") or os.getenv("LLM_API_KEY")),
        "llm_circuit_open": llm_circuit_open,
    }

    try:
        vm = VectorIndexManager(
            c,
            model_name=emb_model_name,
            device=emb_device,
            offline_mode=offline_mode,
            versioned_index=bool(emb_cfg.get("versioned_index", True)),
        )
        expected_dim = vm.dim
        infos = (
            vm.get_all_index_infos()
            if hasattr(vm, "get_all_index_infos")
            else {"entity": vm.get_index_info()}
        )
        index_summary: dict[str, dict] = {}
        for role in ("entity", "chunk", "fact"):
            if role not in infos and role != "entity":
                continue
            info = infos.get(role)
            if not info or str(info.get("state", "")).upper() != "ONLINE":
                checks["vector_index"] = {
                    "status": "not_online",
                    "failed_role": role,
                    "state": (info or {}).get("state", "MISSING"),
                }
                return JSONResponse(
                    status_code=503,
                    content={"status": "not_ready", "error_code": ErrorCode.INDEX_NOT_READY.value, "checks": checks},
                )
            idx_dim = vm._index_dimension(info.get("options"))
            if idx_dim is not None and expected_dim is not None and int(idx_dim) != int(expected_dim):
                checks["vector_index"] = {
                    "status": "dimension_mismatch",
                    "failed_role": role,
                    "index_dimension": int(idx_dim),
                    "model_dimension": int(expected_dim),
                }
                return JSONResponse(
                    status_code=503,
                    content={"status": "not_ready", "error_code": ErrorCode.INDEX_DIMENSION_MISMATCH.value, "checks": checks},
                )
            index_summary[role] = {"name": info.get("name"), "dimension": idx_dim or expected_dim}
        checks["vector_index"] = {"status": "online", "dimension": expected_dim, "indexes": index_summary}
    except Exception as exc:
        checks["vector_index"] = {"status": "error", "detail": type(exc).__name__}
        return JSONResponse(
            status_code=503,
            content={"status": "not_ready", "error_code": ErrorCode.INDEX_NOT_READY.value, "checks": checks},
        )

    return {"status": "ready", "checks": checks}


@app.get("/api/sessions")
def list_sessions():
    with connect() as db:
        return [
            dict(row)
            for row in db.execute("SELECT id,title,created,updated FROM chat_sessions ORDER BY updated DESC, rowid DESC")
        ]


@app.post("/api/sessions")
def create_session():
    session_id = uuid.uuid4().hex
    with connect() as db:
        db.execute("INSERT INTO chat_sessions(id,title) VALUES (?,?)", (session_id, "新会话"))
    return {"id": session_id, "title": "新会话"}


@app.get("/api/sessions/{session_id}")
def session_detail(session_id: str):
    with connect() as db:
        session = db.execute("SELECT id,title,created,updated FROM chat_sessions WHERE id=?", (session_id,)).fetchone()
        if not session:
            raise HTTPException(404, "会话不存在")
        turns = db.execute("SELECT question,result FROM chat_turns WHERE session_id=? ORDER BY id", (session_id,)).fetchall()
    return {**dict(session), "turns": [{"question": t["question"], "result": _load_turn_result(t["result"])} for t in turns]}


@app.patch("/api/sessions/{session_id}")
def rename_session(session_id: str, body: SessionRenameInput):
    title = body.title.strip()
    if not title:
        raise HTTPException(422, "会话标题不能为空")
    with _get_session_lock(session_id), connect() as db:
        res = db.execute(
            "UPDATE chat_sessions SET title=?, updated=CURRENT_TIMESTAMP WHERE id=?",
            (title, session_id),
        )
        if res.rowcount == 0:
            raise HTTPException(404, "会话不存在")
    return {"id": session_id, "title": title}


@app.delete("/api/sessions/{session_id}")
def delete_session(session_id: str):
    with _get_session_lock(session_id), connect() as db:
        if not db.execute("SELECT 1 FROM chat_sessions WHERE id=?", (session_id,)).fetchone():
            raise HTTPException(404, "会话不存在")
        db.execute("DELETE FROM chat_turns WHERE session_id=?", (session_id,))
        db.execute("DELETE FROM chat_sessions WHERE id=?", (session_id,))
    turns_dir = DATA / "turns" / session_id
    if turns_dir.exists():
        shutil.rmtree(turns_dir, ignore_errors=True)
    _release_session_lock(session_id)
    return {"deleted": True}


@app.get("/api/documents")
def documents():
    with connect() as db:
        return [
            dict(row)
            for row in db.execute("SELECT id,name,status,stage,done,total,error,updated FROM jobs ORDER BY updated DESC")
        ]


@app.post("/api/documents")
def upload(doc: DocumentInput):
    name = Path(doc.name.replace("\\", "/")).name
    if not name.lower().endswith((".txt", ".md")) or not doc.text.strip():
        raise HTTPException(400, "仅支持非空 TXT 或 Markdown 文件")
    job_id = hashlib.sha256((name + "\0" + doc.text).encode()).hexdigest()[:24]
    with connect() as db:
        existing = db.execute("SELECT status FROM jobs WHERE id=?", (job_id,)).fetchone()
        if existing:
            return {"id": job_id, "status": existing["status"], "existing": True}
        _write_upload_text(job_id, doc.text)
        # SQLite 仅保存任务元数据，大文本正文外置到文件仓
        db.execute("INSERT INTO jobs(id,name,text,status,stage) VALUES(?,?,?,?,?)", (job_id, name, "", "queued", "queued"))
    executor.submit(work, job_id)
    return {"id": job_id, "status": "queued", "existing": False}


@app.post("/api/documents/upload")
async def upload_multipart(file: UploadFile = File(...)):
    """多格式文件上传接口：支持 .pdf（OCR/文本提取）及 .txt/.md 拖拽上传。"""
    raw_name = (file.filename or "").replace("\\", "/")
    name = Path(raw_name).name
    ext = Path(name).suffix.lower()
    if ext not in (".pdf", ".txt", ".md"):
        raise HTTPException(400, "仅支持 .pdf、.txt 或 .md 文件")

    content = await file.read()
    if not content:
        raise HTTPException(400, "上传文件不能为空")

    if ext in (".txt", ".md"):
        if len(content) > 2_000_000:
            raise HTTPException(400, "TXT/Markdown 文件大小不能超过 2MB")
        if b"\x00" in content:
            raise HTTPException(400, "检测到二进制空字节，请上传合法 UTF-8 文本")
        try:
            text = content.decode("utf-8")
        except UnicodeDecodeError:
            raise HTTPException(400, "文本文件需为 UTF-8 编码")
        if not text.strip():
            raise HTTPException(400, "文本内容不能为空")
        job_id = hashlib.sha256((name + "\0" + text).encode("utf-8")).hexdigest()[:24]
        with connect() as db:
            existing = db.execute("SELECT status, stage FROM jobs WHERE id=?", (job_id,)).fetchone()
            if existing:
                return {"id": job_id, "name": name, "status": existing["status"], "stage": existing["stage"], "existing": True}
            _write_upload_text(job_id, text)
            db.execute("INSERT INTO jobs(id,name,text,status,stage) VALUES(?,?,?,?,?)", (job_id, name, "", "queued", "queued"))
        executor.submit(work, job_id)
        return {"id": job_id, "name": name, "status": "queued", "stage": "queued", "existing": False}

    # PDF 上传与异步提取
    if len(content) > 25_000_000:
        raise HTTPException(400, "PDF 文件大小不能超过 25MB")
    job_id = hashlib.sha256((name.encode("utf-8") + b"\0" + content)).hexdigest()[:24]
    with connect() as db:
        existing = db.execute("SELECT status, stage FROM jobs WHERE id=?", (job_id,)).fetchone()
        if existing:
            return {"id": job_id, "name": name, "status": existing["status"], "stage": existing["stage"], "existing": True}
        pdf_path = _pdf_upload_path(job_id)
        pdf_path.parent.mkdir(parents=True, exist_ok=True)
        pdf_path.write_bytes(content)
        db.execute("INSERT INTO jobs(id,name,text,status,stage) VALUES(?,?,?,?,?)", (job_id, name, "", "queued", "ocr_extracting"))
    executor.submit(work, job_id)
    return {"id": job_id, "name": name, "status": "queued", "stage": "ocr_extracting", "existing": False}


@app.post("/api/documents/{job_id}/retry")
def retry(job_id: str):
    with connect() as db:
        result = db.execute(
            "UPDATE jobs SET status='queued', stage='queued', error='', updated=CURRENT_TIMESTAMP "
            "WHERE id=? AND status IN ('failed','interrupted')",
            (job_id,),
        )
        if result.rowcount == 0:
            raise HTTPException(409, "任务不存在或当前不能重试")
    executor.submit(work, job_id)
    return {"status": "queued"}


@app.delete("/api/documents/{job_id}")
def delete_document(job_id: str):
    """原子删除指定文档：触发 Neo4j 图谱 GC + 清理文件仓上传文本/断点目录 + 移除任务记录。"""
    with connect() as db:
        job_row = db.execute("SELECT id FROM jobs WHERE id=?", (job_id,)).fetchone()

    gc_report = {
        "deleted_chunks": 0,
        "deleted_facts": 0,
        "deleted_relations": 0,
        "updated_relations": 0,
        "deleted_orphan_entities": 0,
    }
    try:
        c = get_neo4j_client()
        gc_report = DocumentLifecycleManager(c).delete_document(job_id)
    except Exception:
        logger.exception("Document GC failed")
        raise HTTPException(503, "图谱不可用，无法执行文档清理")

    upload_path = _upload_file_path(job_id)
    had_upload = upload_path.is_file()
    if had_upload:
        upload_path.unlink(missing_ok=True)

    doc_dir = ROOT / settings.paths.get("extracted_dir", "extracted") / "documents" / job_id
    had_dir = doc_dir.exists()
    if had_dir:
        shutil.rmtree(doc_dir, ignore_errors=True)

    if job_row is not None:
        with connect() as db:
            db.execute("DELETE FROM jobs WHERE id=?", (job_id,))

    if job_row is None and not had_upload and not had_dir and gc_report["deleted_chunks"] == 0 and gc_report["deleted_facts"] == 0:
        raise HTTPException(404, "文档不存在")

    return {"deleted": True, "document_id": job_id, "gc_report": gc_report}


@app.get("/api/documents/{job_id}/manifest")
def document_manifest(job_id: str):
    """读取文档 Manifest 2.0 断点状态与活跃图谱分块抽检预览。"""
    with connect() as db:
        job_row = db.execute(
            "SELECT id,name,status,stage,done,total,error,updated FROM jobs WHERE id=?",
            (job_id,),
        ).fetchone()

    manifest_path = ROOT / settings.paths.get("extracted_dir", "extracted") / "documents" / job_id / "manifest.json"
    manifest_data = {}
    if manifest_path.is_file():
        try:
            manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            manifest_data = {}

    if job_row is None and not manifest_data:
        raise HTTPException(404, "文档或 Manifest 不存在")

    graph_stats = {"chunks": 0, "facts": 0, "graph_stats_available": False}
    chunk_previews: list[dict] = []
    try:
        c = get_neo4j_client()
        cnt_rows = c.run(
            "OPTIONAL MATCH (ch:Chunk {graph: $graph}) WHERE ch.document_id = $doc_id AND coalesce(ch.is_active, true) = true "
            "WITH count(DISTINCT ch) AS chunks "
            "OPTIONAL MATCH (f:Fact {graph: $graph}) WHERE f.document_id = $doc_id AND coalesce(f.is_active, true) = true "
            "RETURN chunks, count(DISTINCT f) AS facts",
            {"graph": c.graph_name, "doc_id": job_id},
        )
        if cnt_rows:
            graph_stats["chunks"] = int(cnt_rows[0].get("chunks") or 0)
            graph_stats["facts"] = int(cnt_rows[0].get("facts") or 0)
        graph_stats["graph_stats_available"] = True
        previews = c.run(
            "MATCH (ch:Chunk {graph: $graph}) WHERE ch.document_id = $doc_id AND coalesce(ch.is_active, true) = true "
            "RETURN ch.chunk_id AS chunk_id, ch.position AS position, "
            "coalesce(properties(ch)['section_path'], '') AS section_path, "
            "coalesce(properties(ch)['contains_table'], false) AS contains_table, "
            "substring(coalesce(ch.text, ''), 0, 300) AS preview "
            "ORDER BY coalesce(ch.position, 0), ch.chunk_id LIMIT 5",
            {"graph": c.graph_name, "doc_id": job_id},
        )
        chunk_previews = [dict(r) for r in previews]
    except Exception:
        pass

    return {
        "document_id": job_id,
        "job": dict(job_row) if job_row else None,
        "manifest": manifest_data,
        "graph_stats": graph_stats,
        "chunk_previews": chunk_previews,
    }


class RollbackRequest(BaseModel):
    run_id: str = Field(min_length=1, max_length=128)


def _perform_replace(job_id: str, new_job_id: str, name: str, doc_text: str) -> dict:
    pipeline = IngestionPipeline(settings, create_llm(settings))
    lifecycle = DocumentLifecycleManager(get_neo4j_client())
    report = lifecycle.replace_document(
        pipeline,
        job_id,
        doc_text,
        name,
        extracted_dir=ROOT / settings.paths.get("extracted_dir", "extracted"),
        new_document_id=new_job_id,
    )
    if new_job_id != job_id:
        old_up = _upload_file_path(job_id)
        if old_up.is_file():
            old_up.unlink(missing_ok=True)
        with connect() as db:
            db.execute("DELETE FROM jobs WHERE id=?", (job_id,))
            db.execute(
                "INSERT OR REPLACE INTO jobs(id,name,text,status,stage,done,total,error) VALUES (?,?,?,?,?,?,?,?)",
                (new_job_id, name, "", "completed", "completed", report["v2_result"].get("chunks", 0), report["v2_result"].get("chunks", 0), ""),
            )
    else:
        change(job_id, status="completed", stage="completed", error="")
    return report


def _replace_work(job_id: str, new_job_id: str, name: str, doc_text: str) -> None:
    try:
        change(job_id, status="running", stage="replacing", error="")
        _perform_replace(job_id, new_job_id, name, doc_text)
    except Exception as exc:
        logger.exception("Async document replacement failed")
        err_code = exc.error_code.value if isinstance(exc, GraphRAGError) else ErrorCode.INTERNAL_ERROR.value
        change(job_id, status="failed", error=f"{err_code}: 文档替换失败，请检查服务端日志")


@app.put("/api/documents/{job_id}")
def replace_document_api(job_id: str, doc: DocumentInput, async_mode: bool = False):
    """原子 V1->V2 文档替换接口：支持同步执行或 async_mode=true 后台异步切换。"""
    name = Path(doc.name.replace("\\", "/")).name
    if not name.lower().endswith((".txt", ".md")) or not doc.text.strip():
        raise HTTPException(400, "仅支持非空 TXT 或 Markdown 文件")
    with connect() as db:
        job_row = db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
    if job_row is None:
        raise HTTPException(404, "待替换文档任务不存在")

    new_job_id = hashlib.sha256((name + "\0" + doc.text).encode()).hexdigest()[:24]
    _write_upload_text(new_job_id, doc.text)
    if async_mode:
        change(job_id, status="running", stage="replacing", error="")
        executor.submit(_replace_work, job_id, new_job_id, name, doc.text)
        return JSONResponse(
            status_code=202,
            content={
                "accepted": True,
                "replaced": False,
                "old_document_id": job_id,
                "new_document_id": new_job_id,
                "status": "running",
                "stage": "replacing",
            },
        )
    report = _perform_replace(job_id, new_job_id, name, doc.text)
    return {"replaced": True, "old_document_id": job_id, "new_document_id": new_job_id, **report}


@app.post("/api/synonyms/rollback")
def rollback_synonyms_api(body: RollbackRequest):
    """按 run_id 精确撤回同义边/上下位边并递增图版本号即时生效。"""
    from src.resolution.synonym_engine import SynonymEdgeEngine

    deleted = SynonymEdgeEngine.rollback_run(get_neo4j_client(), body.run_id)
    return {"rolled_back": True, "run_id": body.run_id, "deleted_edges": deleted}


def _load_conv_for_session(session_id: str) -> ConversationManager:
    with _get_session_lock(session_id), connect() as db:
        exists = db.execute("SELECT title FROM chat_sessions WHERE id=?", (session_id,)).fetchone()
        if not exists:
            raise HTTPException(404, "会话不存在，请新建会话")
        history = db.execute(
            "SELECT question,result,entities FROM chat_turns WHERE session_id=? ORDER BY id DESC LIMIT 10",
            (session_id,),
        ).fetchall()
    conv = ConversationManager()
    for turn in reversed(history):
        loaded = _load_turn_result(turn["result"])
        conv.add_turn(turn["question"], loaded.get("answer", ""), json.loads(turn["entities"]))
    return conv


def _resolve_with_conv(conv: ConversationManager, question: str, pipeline) -> tuple[str, str]:
    enable_rewrite = bool((getattr(settings, "retrieval", {}) or {}).get("enable_query_rewrite", True))
    if enable_rewrite and conv.history and hasattr(conv, "rewrite_query"):
        rewritten = conv.rewrite_query(question, llm=getattr(pipeline, "llm", None))
        return rewritten.get("rewritten_query", question), rewritten.get("intent", "local")
    resolved = conv.resolve_pronouns(question)
    return resolved, conv.detect_intent(resolved)


def _save_turn(session_id: str, question: str, result: dict) -> None:
    entities = [p["entry_entity"] for p in result.get("paths", []) if p.get("entry_entity")]
    with _get_session_lock(session_id), connect() as db:
        db.execute(
            "INSERT INTO chat_turns(session_id,question,result,entities) VALUES (?,?,?,?)",
            (session_id, question, _write_turn_result(session_id, result), json.dumps(entities, ensure_ascii=False)),
        )
        db.execute(
            "UPDATE chat_sessions SET title=CASE WHEN title='新会话' THEN ? ELSE title END, updated=CURRENT_TIMESTAMP WHERE id=?",
            (question[:30], session_id),
        )


def _call_pipeline_ask(pipeline, resolved: str, conv: ConversationManager, intent: str) -> dict:
    ask_params = inspect.signature(pipeline.ask).parameters
    kwargs = {}
    if "conversation_context" in ask_params:
        kwargs["conversation_context"] = conv.recent_context
    if "intent" in ask_params:
        kwargs["intent"] = intent
    return dict(pipeline.ask(resolved, **kwargs))


def _execute_ask(body: Question) -> dict:
    session_id = body.session_id or create_session()["id"]
    conv = _load_conv_for_session(session_id)

    try:
        pipeline = get_query_pipeline()
        resolved, intent = _resolve_with_conv(conv, body.question, pipeline)
        result = _call_pipeline_ask(pipeline, resolved, conv, intent)
    except Exception:
        logger.exception("Query failed")
        raise HTTPException(503, "问答服务不可用，请检查 Neo4j、模型和 LLM 配置")

    result["session_id"] = session_id
    result["resolved_query"] = resolved
    result["intent"] = intent
    _save_turn(session_id, body.question, result)
    return result


@app.post("/api/ask")
def ask(body: Question):
    return _execute_ask(body)


def _format_sse(event: str, payload: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


@app.post("/api/ask/stream")
def ask_stream(body: Question, request: Request):
    """真 token 级 SSE 流式问答：先推 meta/sources，再逐分片透传 stream_answer，流尾校验后推 done。"""
    session_id = body.session_id or create_session()["id"]
    conv = _load_conv_for_session(session_id)
    trace_id = request.headers.get("X-Trace-ID") or uuid.uuid4().hex[:16]

    try:
        pipeline = get_query_pipeline()
        resolved, intent = _resolve_with_conv(conv, body.question, pipeline)
    except Exception:
        logger.exception("Stream query initialization failed")
        raise HTTPException(503, "问答服务不可用，请检查 Neo4j、模型和 LLM 配置")

    def event_iter():
        yield _format_sse(
            "meta",
            {
                "session_id": session_id,
                "resolved_query": resolved,
                "intent": intent,
                "trace_id": trace_id,
            },
        )
        try:
            if hasattr(pipeline, "stream_ask"):
                stream_params = inspect.signature(pipeline.stream_ask).parameters
                s_kwargs = {}
                if "conversation_context" in stream_params:
                    s_kwargs["conversation_context"] = conv.recent_context
                if "intent" in stream_params:
                    s_kwargs["intent"] = intent
                for ev_type, payload in pipeline.stream_ask(resolved, **s_kwargs):
                    if ev_type == "done":
                        final_result = dict(payload)
                        final_result["session_id"] = session_id
                        final_result["resolved_query"] = resolved
                        final_result["intent"] = intent
                        _save_turn(session_id, body.question, final_result)
                        yield _format_sse(
                            "done",
                            {
                                "answer": final_result.get("answer", ""),
                                "raw_answer": final_result.get("raw_answer"),
                                "retrieval_status": final_result.get("retrieval_status", "ok"),
                                "error_code": final_result.get("error_code"),
                                "reranker_error": final_result.get("reranker_error"),
                                "claims": final_result.get("claims", []),
                                "metrics": final_result.get("metrics", {}),
                                "trace_id": trace_id,
                            },
                        )
                    else:
                        yield _format_sse(ev_type, payload)
                return

            # 兼容未实现 stream_ask 的旧替身对象
            result = _call_pipeline_ask(pipeline, resolved, conv, intent)
            result["session_id"] = session_id
            result["resolved_query"] = resolved
            result["intent"] = intent
            _save_turn(session_id, body.question, result)
            yield _format_sse(
                "sources",
                {
                    "paths": result.get("paths", []),
                    "sources": result.get("sources", []),
                    "retrieval_mode": result.get("retrieval_mode", ""),
                    "reranker_mode": result.get("reranker_mode", ""),
                    "reranker_degraded": result.get("reranker_degraded", False),
                },
            )
            if result.get("answer"):
                yield _format_sse("delta", {"text": result["answer"]})
            yield _format_sse(
                "done",
                {
                    "answer": result.get("answer", ""),
                    "raw_answer": result.get("raw_answer"),
                    "retrieval_status": result.get("retrieval_status", "ok"),
                    "error_code": result.get("error_code"),
                    "reranker_error": result.get("reranker_error"),
                    "claims": result.get("claims", []),
                    "metrics": result.get("metrics", {}),
                    "trace_id": trace_id,
                },
            )
        except GraphRAGError as exc:
            logger.exception("Stream query failed with GraphRAGError")
            yield _format_sse(
                "error",
                {
                    "error_code": exc.error_code.value,
                    "message": str(exc),
                    "retryable": exc.retryable,
                    "trace_id": trace_id,
                },
            )
        except Exception as exc:
            logger.exception("Stream query failed unexpectedly")
            yield _format_sse(
                "error",
                {
                    "error_code": ErrorCode.INTERNAL_ERROR.value,
                    "message": "流式生成过程中发生异常，请查看服务端日志或稍后重试",
                    "retryable": True,
                    "detail": type(exc).__name__,
                    "trace_id": trace_id,
                },
            )

    return StreamingResponse(
        event_iter(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


class GovernanceReviewRequest(BaseModel):
    source_entity_id: str = Field(min_length=1, max_length=128)
    target_entity_id: str = Field(min_length=1, max_length=128)
    action: Literal["approve", "reject"]
    relation_kind: Literal["SYNONYM_OF", "IS_A"] = "SYNONYM_OF"
    confidence: float = Field(default=0.95, ge=0.0, le=1.0)


@app.get("/api/graph/overview")
def graph_overview():
    try:
        c = get_neo4j_client()
        nodes = c.run(
            "MATCH (e:Entity {graph: $graph}) "
            "RETURN coalesce(e.entity_id, e.name) AS entity_id, e.name AS name, e.type AS type, "
            "coalesce(e.canonical_type, e.type) AS canonical_type, "
            "coalesce(e.context_definition, '') AS context_definition, "
            "e.description AS description ORDER BY e.name LIMIT 80",
            {"graph": c.graph_name},
        )
        names = [n["name"] for n in nodes]
        edges = (
            c.run(
                "MATCH (a:Entity {graph: $graph})-[r]->(b:Entity {graph: $graph}) "
                "WHERE a.name IN $names AND b.name IN $names AND type(r) IN ['RELATES', 'IS_A', 'SYNONYM_OF'] "
                "RETURN coalesce(a.entity_id, a.name) AS source_entity_id, coalesce(b.entity_id, b.name) AS target_entity_id, "
                "a.name AS source, b.name AS target, coalesce(r.type, type(r)) AS label, "
                "type(r) AS edge_kind, r.weight AS weight, r.confidence AS confidence, coalesce(r.run_id, '') AS run_id LIMIT 180",
                {"graph": c.graph_name, "names": names},
            )
            if names
            else []
        )
        return {"nodes": nodes, "edges": edges, "limited": len(nodes) == 80}
    except Exception:
        raise HTTPException(503, "图谱不可用，请检查 Neo4j 连接")


@app.get("/api/graph/node")
def graph_node(name: str = "", entity_id: str = ""):
    if not entity_id and not name:
        raise HTTPException(400, "请提供 entity_id 或 name")
    try:
        c = get_neo4j_client()
        where_clause = (
            "WHERE ($entity_id <> '' AND coalesce(e.entity_id, e.name) = $entity_id) "
            "OR ($name <> '' AND e.name = $name)"
        )
        order_clause = "ORDER BY CASE WHEN $entity_id <> '' AND e.entity_id = $entity_id THEN 0 ELSE 1 END LIMIT 1"
        params = {"graph": c.graph_name, "entity_id": entity_id, "name": name}
        rows = c.run(
            f"MATCH (e:Entity {{graph:$graph}}) {where_clause} "
            f"WITH e {order_clause} "
            "OPTIONAL MATCH (e)-[:APPEARS_IN]->(chunk:Chunk {graph:$graph}) "
            "WHERE chunk IS NULL OR coalesce(properties(chunk)['is_active'], true) = true "
            "RETURN coalesce(e.entity_id, e.name) AS entity_id, e.name AS name, e.type AS type, "
            "coalesce(e.canonical_type, e.type) AS canonical_type, "
            "coalesce(e.context_definition, '') AS context_definition, "
            "e.description AS description, coalesce(e.aliases, []) AS aliases, "
            "collect(DISTINCT {chunk_id:chunk.chunk_id, source_doc:chunk.source_doc, text:chunk.text, position:chunk.position})[0..5] AS sources",
            params,
        )
        if not rows:
            raise HTTPException(404, "实体不存在")
        node_data = dict(rows[0])
        node_data["sources"] = [s for s in (node_data.get("sources") or []) if s.get("chunk_id")]
        hyperfacts: list[dict] = []
        try:
            eid = node_data.get("entity_id") or entity_id
            fact_rows = c.run(
                "MATCH (f:Fact {graph:$graph})-[:INVOLVES]->(e:Entity {graph:$graph}) "
                "WHERE coalesce(e.entity_id, e.name) = $eid AND coalesce(properties(f)['is_active'], true) = true "
                "RETURN coalesce(f.fact_id, '') AS fact_id, f.statement AS statement, "
                "coalesce(f.qualifiers_json, '{}') AS qualifiers_json, coalesce(f.chunk_id, '') AS chunk_id LIMIT 10",
                {"graph": c.graph_name, "eid": eid or node_data.get("name", "")},
            )
            for fr in fact_rows or []:
                if not fr.get("statement"):
                    continue
                try:
                    quals = json.loads(fr.get("qualifiers_json") or "{}")
                    if not isinstance(quals, dict):
                        quals = {}
                except (ValueError, TypeError):
                    quals = {}
                hyperfacts.append(
                    {
                        "fact_id": fr.get("fact_id", ""),
                        "statement": fr["statement"],
                        "qualifiers": quals,
                        "chunk_id": fr.get("chunk_id", ""),
                    }
                )
        except Exception:
            hyperfacts = []
        node_data["hyperfacts"] = hyperfacts
        return node_data
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(503, "实体详情不可用，请检查 Neo4j 连接")


@app.get("/api/graph/path")
def graph_path(
    source_name: str = "",
    target_name: str = "",
    source_id: str = "",
    target_id: str = "",
    max_depth: int = 4,
):
    if not (source_id or source_name) or not (target_id or target_name):
        raise HTTPException(400, "请提供起点与终点实体标识")
    depth_clamped = max(1, min(int(max_depth), 4))
    try:
        c = get_neo4j_client()
        tools = AtomicTools(c)
        rows = tools.find_shortest_path(
            source_name or source_id,
            target_name or target_id,
            max_depth=depth_clamped,
            entity_a_id=source_id or None,
            entity_b_id=target_id or None,
        )
        if not rows:
            return {"found": False, "path": None, "sources": []}
        path = dict(rows[0])
        eids = path.get("path_entity_ids") or []
        sources = (
            c.run(
                "MATCH (e:Entity {graph: $graph})-[:APPEARS_IN]->(ch:Chunk {graph: $graph}) "
                "WHERE coalesce(e.entity_id, e.name) IN $eids AND coalesce(properties(ch)['is_active'], true) = true "
                "RETURN DISTINCT ch.chunk_id AS chunk_id, ch.source_doc AS source_doc, "
                "ch.text AS text, ch.position AS position LIMIT 8",
                {"graph": c.graph_name, "eids": eids},
            )
            if eids
            else []
        )
        return {"found": True, "path": path, "sources": sources}
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(503, "路径推理不可用，请检查 Neo4j 连接")


@app.get("/api/graph")
def graph(entity: str = "", entity_id: str = "", depth: int = 1, entity_type: str = ""):
    depth_clamped = max(1, min(int(depth), 3))
    try:
        c = get_neo4j_client()
        tools = AtomicTools(c)
        if entity:
            matches = tools.search_entity_by_name(entity, limit=30)
        elif entity_type:
            matches = tools.get_entities_by_type(entity_type, limit=50)
        else:
            matches = []

        if entity_id:
            paths = tools.get_n_hop_neighbors(entity or entity_id, depth=depth_clamped, limit=50, entity_id=entity_id)
        elif entity and any(m["name"] == entity for m in matches):
            paths = tools.get_n_hop_neighbors(entity, depth=depth_clamped, limit=50)
        else:
            paths = []
        ids = list({i for p in paths for edge in p.get("evidence_ids", []) for i in edge})
        sources = (
            c.run(
                "MATCH (c:Chunk {graph: $graph}) WHERE c.chunk_id IN $ids AND coalesce(properties(c)['is_active'], true) = true "
                "RETURN c.chunk_id AS chunk_id, c.source_doc AS source_doc, c.text AS text, c.position AS position",
                {"graph": c.graph_name, "ids": ids},
            )
            if ids
            else []
        )
        return {"entities": matches, "paths": paths, "sources": sources, "depth": depth_clamped}
    except Exception:
        raise HTTPException(503, "图谱不可用，请检查 Neo4j 连接")


def _load_doc_governance_artifacts(docs_root: Path) -> tuple[list[dict], list[dict], list[dict]]:
    review_queue: list[dict] = []
    polysemy_alerts: list[dict] = []
    candidate_terms_map: dict[str, dict] = {}
    if not docs_root.is_dir():
        return review_queue, polysemy_alerts, []

    for doc_dir in sorted(docs_root.iterdir()):
        if not doc_dir.is_dir():
            continue
        doc_id = doc_dir.name
        rq_file = doc_dir / "resolution_review_queue.json"
        if rq_file.is_file():
            try:
                for item in json.loads(rq_file.read_text(encoding="utf-8")) or []:
                    if isinstance(item, dict):
                        review_queue.append({"doc_id": doc_id, **item})
            except (OSError, ValueError):
                pass
        pa_file = doc_dir / "polysemy_alerts.json"
        if pa_file.is_file():
            try:
                for item in json.loads(pa_file.read_text(encoding="utf-8")) or []:
                    if isinstance(item, dict):
                        polysemy_alerts.append({"doc_id": doc_id, **item})
            except (OSError, ValueError):
                pass
        ct_file = doc_dir / "candidate_terms.json"
        if ct_file.is_file():
            try:
                for item in json.loads(ct_file.read_text(encoding="utf-8")) or []:
                    term = item.get("term") if isinstance(item, dict) else str(item)
                    term = (term or "").strip()
                    if not term:
                        continue
                    freq = int(item.get("count", 1)) if isinstance(item, dict) else 1
                    rec = candidate_terms_map.setdefault(term, {"term": term, "count": 0, "doc_ids": []})
                    rec["count"] += freq
                    if doc_id not in rec["doc_ids"]:
                        rec["doc_ids"].append(doc_id)
            except (OSError, ValueError):
                pass

    candidate_terms = sorted(candidate_terms_map.values(), key=lambda x: (-x["count"], x["term"]))
    return review_queue, polysemy_alerts, candidate_terms


@app.get("/api/governance/overview")
def governance_overview():
    """聚合返回领域术语摘要、生效同义边批次（按 run_id）、灰区复核队列、一词多义预警与候选新词。"""
    domain_cfg = getattr(settings, "domain_config", {}) or {}
    domain_meta = domain_cfg.get("domain", {}) if isinstance(domain_cfg.get("domain"), dict) else {}
    domain_summary = {
        "domain_file": getattr(settings, "domain", ""),
        "domain_name": domain_meta.get("name", ""),
        "terminology_count": len(domain_cfg.get("terminology") or []),
        "entity_types": list(domain_cfg.get("entity_types") or []),
    }

    docs_root = ROOT / settings.paths.get("extracted_dir", "extracted") / "documents"
    review_queue, polysemy_alerts, candidate_terms = _load_doc_governance_artifacts(docs_root)

    batches_map: dict[str, list[dict]] = {}
    neo4j_available = True
    try:
        c = get_neo4j_client()
        edge_rows = c.run(
            "MATCH (a:Entity {graph: $graph})-[r]->(b:Entity {graph: $graph}) "
            "WHERE type(r) IN ['SYNONYM_OF', 'IS_A'] "
            "RETURN coalesce(a.entity_id, a.name) AS source_entity_id, a.name AS source_name, "
            "coalesce(b.entity_id, b.name) AS target_entity_id, b.name AS target_name, "
            "type(r) AS relation_kind, coalesce(r.weight, r.confidence, 1.0) AS score, "
            "coalesce(r.method, '') AS method, coalesce(r.run_id, 'default') AS run_id "
            "ORDER BY run_id DESC LIMIT 300",
            {"graph": c.graph_name},
        )
        for row in edge_rows or []:
            rid = row.get("run_id") or "default"
            batches_map.setdefault(rid, []).append(dict(row))
    except Exception:
        neo4j_available = False

    batches = [
        {"run_id": rid, "count": len(items), "edges": items}
        for rid, items in batches_map.items()
    ]
    return {
        "neo4j_available": neo4j_available,
        "domain": domain_summary,
        "batches": batches,
        "review_queue": review_queue,
        "polysemy_alerts": polysemy_alerts,
        "candidate_terms": candidate_terms,
    }


@app.post("/api/governance/review")
def governance_review(body: GovernanceReviewRequest):
    """人工审阅灰区候选实体对：批准则写入带独立 run_id 的可回滚边，驳回则确认保持独立。"""
    if body.action == "reject":
        return {"status": "rejected", "source_entity_id": body.source_entity_id, "target_entity_id": body.target_entity_id}

    from src.resolution.synonym_engine import SynonymEdgeEngine

    run_id = f"manual_{uuid.uuid4().hex[:10]}"
    if body.relation_kind == "IS_A":
        links = {
            "is_a_edges": [
                {
                    "child_entity_id": body.source_entity_id,
                    "parent_entity_id": body.target_entity_id,
                    "confidence": body.confidence,
                }
            ]
        }
    else:
        links = {
            "synonym_edges": [
                {
                    "source_entity_id": body.source_entity_id,
                    "target_entity_id": body.target_entity_id,
                    "weight": body.confidence,
                    "confidence": body.confidence,
                    "method": "manual_review",
                }
            ]
        }
    c = get_neo4j_client()
    stats = SynonymEdgeEngine().apply_to_neo4j(c, links, run_id=run_id)
    return {"status": "approved", "run_id": run_id, "relation_kind": body.relation_kind, **stats}


@app.get("/api/status")
def status():
    try:
        get_neo4j_client().run("RETURN 1")
        neo = {"status": "available"}
    except Exception:
        neo = {"status": "unavailable"}
    return {
        "neo4j": neo,
        "llm": {"configured": bool(settings.llm.get("api_key") or os.getenv("LLM_API_KEY")), "model": settings.llm.get("default_model")},
        "embedding": {"model": settings.embedding.get("model_name"), "local_files": Path(settings.embedding.get("model_name", "")).exists()},
        "reranker": {"model": settings.reranker.get("model_name"), "local_files": Path(settings.reranker.get("model_name", "")).exists(), "runtime": "就绪探针见 /readyz"},
        "domain": settings.domain,
    }


static = ROOT / "web" / "dist"
if static.exists():
    app.mount("/", StaticFiles(directory=static, html=True), name="web")
