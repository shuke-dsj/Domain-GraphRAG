"""入库编排管线 —— Contextual 父子分块、并发 HyperFact 抽取与 Manifest 2.0 状态机"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import datetime
import hashlib
import inspect
import json
import logging
import os
from pathlib import Path
import threading

import yaml

from src.errors import ConflictVersionError, ErrorCode, GraphRAGError, InputError
from src.extraction.boundary_defender import BoundaryDefender
from src.extraction.chunker import SmartChunker
from src.extraction.llm_extractor import SchemaConstrainedExtractor, collect_candidate_terms
from src.extraction.models import Entity, ExtractionResult, Fact, Relation
from src.storage.graph_builder import GraphBuilder, make_entity_id, make_fact_id
from src.storage.neo4j_client import Neo4jClient
from src.storage.vector_index import VectorIndexManager

logger = logging.getLogger(__name__)

MANIFEST_SCHEMA_VERSION = "2.0"
DEFAULT_PROMPT_VERSION = "hyperfact_edc_v2"
DEFAULT_CHUNK_VERSION = "contextual_hierarchical_v2"


def atomic_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def _utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _settings_config_hash(settings) -> str:
    if hasattr(settings, "config_hash") and callable(settings.config_hash):
        return settings.config_hash()
    payload = {
        "domain": getattr(settings, "domain", ""),
        "extraction": getattr(settings, "extraction", {}),
        "embedding": getattr(settings, "embedding", {}),
        "neo4j": {k: v for k, v in (getattr(settings, "neo4j", {}) or {}).items() if k != "password"},
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _compute_outputs_checksum(
    chunks: list[dict],
    entities: list[dict],
    relations: list[dict],
    facts: list[dict] | None = None,
) -> str:
    digest_payload = {
        "chunks": [c.get("chunk_id") for c in chunks],
        "entities": sorted(e.get("entity_id") or f"{e.get('type','')}\0{e.get('name','')}" for e in entities),
        "relations": sorted(
            f"{r.get('source','')}|{r.get('relation_type','')}|{r.get('target','')}|{r.get('chunk_id','')}"
            for r in relations
        ),
        "facts": sorted(f.get("fact_id") or f.get("statement", "") for f in (facts or [])),
    }
    raw = json.dumps(digest_payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _build_extractor(llm, defender, domain_config: dict):
    rels = domain_config.get("relation_types") or {}
    terminology = domain_config.get("terminology") or []
    args = (
        llm,
        defender,
        domain_config.get("entity_types") or [],
        rels.get("mandatory") or [],
        rels.get("allow_free", True),
    )
    sig = inspect.signature(SchemaConstrainedExtractor.__init__)
    kwargs = {}
    if "relation_schemas" in sig.parameters and domain_config.get("relation_schemas"):
        kwargs["relation_schemas"] = domain_config.get("relation_schemas")
    if "few_shot_examples" in sig.parameters and domain_config.get("few_shot_examples"):
        kwargs["few_shot_examples"] = domain_config.get("few_shot_examples")
    if "use_boundary_markers" in sig.parameters:
        kwargs["use_boundary_markers"] = bool(terminology)
    return SchemaConstrainedExtractor(*args, **kwargs)


def _call_extract(extractor, chunk: dict, source: str):
    sig = inspect.signature(extractor.extract)
    params = sig.parameters
    if "section_path" in params or "source_doc" in params:
        return extractor.extract(
            chunk["text"],
            chunk["chunk_id"],
            section_path=chunk.get("section_path", ""),
            source_doc=source,
        )
    return extractor.extract(chunk["text"], chunk["chunk_id"])


class IngestionPipeline:
    """Document-scoped extraction checkpoints with Manifest 2.0 and HyperFact/Contextual support."""

    def __init__(self, settings, llm):
        self.settings, self.llm = settings, llm
        path = Path(settings.paths.get("domain_config_dir", "domain_config")) / settings.domain
        with path.open(encoding="utf-8") as f:
            self.domain_config = yaml.safe_load(f) or {}

    def run_from_texts(
        self,
        texts,
        source_doc="",
        skip_resolution=False,
        progress=None,
        document_id=None,
        *,
        doc_version: int = 1,
        is_active: bool = True,
        tenant_id: str = "default",
    ):
        results = []
        for index, text in enumerate(texts):
            source = source_doc or f"文档-{index + 1}"
            source_key = source if len(texts) == 1 else f"{source}:{index}"
            ver_suffix = f":v{doc_version}" if doc_version > 1 else ""
            doc_id = (
                document_id
                if document_id and len(texts) == 1
                else hashlib.sha256(f"{source_key}{ver_suffix}".encode()).hexdigest()[:24]
            )
            results.append(
                self._run_document(
                    text,
                    source,
                    doc_id,
                    progress,
                    skip_resolution,
                    doc_version=doc_version,
                    is_active=is_active,
                    tenant_id=tenant_id,
                )
            )
        return results

    def _run_document(
        self,
        text,
        source,
        doc_id,
        progress,
        skip_resolution,
        *,
        doc_version: int = 1,
        is_active: bool = True,
        tenant_id: str = "default",
    ):
        if not text.strip():
            raise InputError("文档内容为空")

        def update(stage, done=0, total=0):
            logger.info("stage=%s done=%s total=%s document_id=%s", stage, done, total, doc_id)
            if progress:
                progress(stage, done, total)

        directory = Path(self.settings.paths.get("extracted_dir", "extracted")) / "documents" / doc_id
        state_path = directory / "state.json"
        manifest_path = directory / "manifest.json"
        text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        run_id = hashlib.sha256(f"{doc_id}:v{doc_version}:{text_hash}".encode("utf-8")).hexdigest()[:24]

        domain_config = getattr(self, "domain_config", {}) or {}
        domain_config_hash = hashlib.sha256(
            json.dumps(domain_config, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        config_hash = _settings_config_hash(self.settings)
        embedding_cfg = getattr(self.settings, "embedding", {}) or {}
        reranker_cfg = getattr(self.settings, "reranker", {}) or {}
        embedding_model = embedding_cfg.get("model_name", "")
        reranker_model = reranker_cfg.get("model_name", "")
        terminology = domain_config.get("terminology") or []
        terminology_enabled = bool(terminology)

        documents_root = directory.parent
        if documents_root.exists() and not state_path.exists() and int(doc_version) <= 1:
            for candidate in documents_root.glob("*/state.json"):
                try:
                    old = json.loads(candidate.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                if old.get("source_doc") == source and old.get("text_hash") != text_hash:
                    raise ConflictVersionError("同名 source 已存在不同内容，请先显式迁移或删除旧文档")

        if state_path.exists():
            state = json.loads(state_path.read_text(encoding="utf-8"))
            if state.get("text_hash") != text_hash or state.get("source_doc") != source:
                raise ConflictVersionError("文档标识与已有数据不匹配")
        else:
            extraction_cfg = getattr(self.settings, "extraction", {}) or {}
            target_tokens = extraction_cfg.get("chunk_target_tokens", 1500)
            min_tokens = extraction_cfg.get("chunk_min_tokens", 512)
            child_target_tokens = extraction_cfg.get("child_target_tokens", 100)
            child_overlap_tokens = extraction_cfg.get("child_overlap_tokens", 20)
            chunker = SmartChunker(target_tokens=target_tokens, min_tokens=min_tokens)
            parents, children = chunker.chunk_hierarchical(
                text,
                source_doc=source,
                child_target_tokens=min(int(child_target_tokens), target_tokens),
                child_overlap_tokens=min(int(child_overlap_tokens), max(0, int(child_target_tokens) // 2)),
            )
            parent_id_map: dict[str, str] = {}
            chunks = []
            for i, chunk in enumerate(parents):
                item = chunk.model_dump()
                t_digest = hashlib.sha256(chunk.text.encode("utf-8")).hexdigest()[:16]
                scoped_cid = hashlib.sha256(
                    f"{doc_id}:v{doc_version}:{DEFAULT_CHUNK_VERSION}:parent:{chunk.char_start}:{chunk.char_end}:{t_digest}".encode("utf-8")
                ).hexdigest()[:24]
                parent_id_map[chunk.chunk_id] = scoped_cid
                item.update(
                    chunk_id=scoped_cid,
                    document_id=doc_id,
                    position=i + 1,
                    doc_version=int(doc_version),
                    is_active=bool(is_active),
                )
                chunks.append(item)
            child_chunks = []
            for j, child in enumerate(children):
                c_item = child.model_dump()
                ct_digest = hashlib.sha256(child.text.encode("utf-8")).hexdigest()[:16]
                scoped_child_id = hashlib.sha256(
                    f"{doc_id}:v{doc_version}:{DEFAULT_CHUNK_VERSION}:child:{child.char_start}:{child.char_end}:{ct_digest}".encode("utf-8")
                ).hexdigest()[:24]
                c_item.update(
                    chunk_id=scoped_child_id,
                    parent_chunk_id=parent_id_map.get(child.parent_chunk_id, child.parent_chunk_id),
                    document_id=doc_id,
                    position=j + 1,
                    doc_version=int(doc_version),
                    is_active=bool(is_active),
                )
                child_chunks.append(c_item)
            state = {
                "document_id": doc_id,
                "source_doc": source,
                "doc_version": int(doc_version),
                "tenant_id": tenant_id,
                "text_hash": text_hash,
                "chunks": chunks,
                "child_chunks": child_chunks,
                "results": {},
                "stage": "prepared",
                "status": "pending",
            }
            atomic_json(state_path, state)

        existing_manifest = {}
        if manifest_path.exists():
            existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            checks = {
                "input_fingerprint": text_hash,
                "config_hash": config_hash,
                "domain_config_hash": domain_config_hash,
                "prompt_version": DEFAULT_PROMPT_VERSION,
                "chunk_version": DEFAULT_CHUNK_VERSION,
                "embedding_model": embedding_model,
                "skip_resolution": bool(skip_resolution),
            }
            mismatched = [
                k for k, expected in checks.items()
                if k in existing_manifest and existing_manifest.get(k) != expected
            ]
            if mismatched:
                raise ConflictVersionError(
                    f"Manifest 契约指纹变更，阻断旧进度续跑: {mismatched}",
                    detail={"mismatched_fields": mismatched, "source_id": doc_id},
                )

        stage_timestamps = dict(existing_manifest.get("stage_timestamps") or {})
        now = _utc_now_iso()
        manifest = {
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "run_id": run_id,
            "tenant_id": tenant_id,
            "source_id": doc_id,
            "source_doc": source,
            "doc_version": int(doc_version),
            "input_fingerprint": text_hash,
            "config_hash": config_hash,
            "domain_config_hash": domain_config_hash,
            "prompt_version": DEFAULT_PROMPT_VERSION,
            "chunk_version": DEFAULT_CHUNK_VERSION,
            "terminology_enabled": terminology_enabled,
            "skip_resolution": bool(skip_resolution),
            "embedding_model": embedding_model,
            "reranker_model": reranker_model,
            "embedding_dimension": existing_manifest.get("embedding_dimension"),
            "stage": state.get("stage", "prepared"),
            "stage_status": state.get("stage", "prepared"),
            "status": state.get("status", "pending"),
            "error_code": state.get("error_code"),
            "stage_timestamps": stage_timestamps,
            "outputs_checksum": existing_manifest.get("outputs_checksum", ""),
            "created_at": existing_manifest.get("created_at", now),
            "updated_at": now,
        }

        state_lock = threading.Lock()

        def sync_checkpoint(stage_name: str, status_name: str, *, error_code: str | None = None, error_type: str | None = None, extra_manifest: dict | None = None):
            with state_lock:
                ts = _utc_now_iso()
                state["stage"] = stage_name
                state["status"] = status_name
                if error_code is not None:
                    state["error_code"] = error_code
                elif "error_code" in state and status_name != "failed":
                    state.pop("error_code", None)
                if error_type is not None:
                    state["error_type"] = error_type
                elif "error_type" in state and status_name != "failed":
                    state.pop("error_type", None)
                atomic_json(state_path, state)

                stage_timestamps.setdefault(stage_name, ts)
                manifest["stage"] = stage_name
                manifest["stage_status"] = stage_name
                manifest["status"] = status_name
                manifest["error_code"] = error_code
                manifest["updated_at"] = ts
                if extra_manifest:
                    manifest.update(extra_manifest)
                atomic_json(manifest_path, manifest)

        sync_checkpoint(state.get("stage", "prepared"), state.get("status", "pending"))

        chunks = state["chunks"]
        child_chunks = state.get("child_chunks", [])
        sync_checkpoint("extracting", "running")
        update("extracting", len(state["results"]), len(chunks))

        extractor = _build_extractor(self.llm, BoundaryDefender(terminology), domain_config)
        max_concurrent = max(1, int((getattr(self.settings, "extraction", {}) or {}).get("max_concurrent", 1) or 1))
        pending_chunks = [c for c in chunks if c["chunk_id"] not in state["results"]]

        def _process_chunk(chunk_item: dict):
            cid = chunk_item["chunk_id"]
            res = _call_extract(extractor, chunk_item, source)
            dumped_entities = []
            for entity in res.entities:
                item = entity.model_dump()
                item["entity_id"] = make_entity_id(item.get("type", ""), item.get("name", ""))
                dumped_entities.append(item)
            dumped_facts = []
            for fact in getattr(res, "facts", []) or []:
                f_item = fact.model_dump()
                if not f_item.get("fact_id"):
                    f_item["fact_id"] = make_fact_id(cid, f_item.get("statement", ""))
                f_item.setdefault("chunk_id", cid)
                dumped_facts.append(f_item)
            payload = {
                "entities": dumped_entities,
                "relations": [r.model_dump() for r in res.relations],
                "facts": dumped_facts,
            }
            with state_lock:
                state["results"][cid] = payload
                atomic_json(state_path, state)
                done_cnt = len(state["results"])
            update("extracting", done_cnt, len(chunks))

        client = None
        try:
            if max_concurrent > 1 and len(pending_chunks) > 1:
                with ThreadPoolExecutor(max_workers=min(max_concurrent, len(pending_chunks))) as pool:
                    futures = [pool.submit(_process_chunk, ch) for ch in pending_chunks]
                    for fut in as_completed(futures):
                        fut.result()
            else:
                for ch in pending_chunks:
                    _process_chunk(ch)

            entities = [x for result in state["results"].values() for x in result.get("entities", [])]
            relations = [x for result in state["results"].values() for x in result.get("relations", [])]
            facts = [x for result in state["results"].values() for x in result.get("facts", [])]

            # 挖掘高频新词进入待审池（不自动改写领域 YAML）
            parsed_results = [
                ExtractionResult(
                    chunk_id=cid,
                    entities=[Entity(**e) for e in res_dict.get("entities", [])],
                    relations=[Relation(**r) for r in res_dict.get("relations", [])],
                    facts=[Fact(**f) for f in res_dict.get("facts", [])],
                )
                for cid, res_dict in state["results"].items()
            ]
            sync_checkpoint("validating", "running")
            update("validating", len(chunks), len(chunks))

            candidate_terms = collect_candidate_terms(parsed_results, set(terminology), min_freq=2)
            atomic_json(directory / "candidate_terms.json", candidate_terms)

            sync_checkpoint("building", "running")
            update("building", len(chunks), len(chunks))

            config = self.settings.neo4j
            client_kwargs = {}
            if config.get("max_connection_pool_size") is not None:
                client_kwargs["max_connection_pool_size"] = config["max_connection_pool_size"]
            if config.get("connection_acquisition_timeout") is not None:
                client_kwargs["connection_acquisition_timeout"] = config["connection_acquisition_timeout"]
            client = Neo4jClient(
                uri=config.get("uri", "bolt://localhost:7687"),
                user=config.get("user", "neo4j"),
                password=config.get("password", ""),
                database=config.get("database", "neo4j"),
                graph_name=config.get("graph", "default"),
                **client_kwargs,
            )

            client.init_schema()
            builder = GraphBuilder(client)
            wb_params = inspect.signature(builder.write_document).parameters
            wb_kwargs = {}
            if "facts" in wb_params and "child_chunks" in wb_params:
                wb_kwargs["facts"] = facts
                wb_kwargs["child_chunks"] = child_chunks
            if "doc_version" in wb_params and "is_active" in wb_params:
                wb_kwargs["doc_version"] = int(doc_version)
                wb_kwargs["is_active"] = bool(is_active)
            builder.write_document(chunks, entities, relations, **wb_kwargs)

            sync_checkpoint("embedding", "running")
            update("embedding", len(chunks), len(chunks))
            offline_mode = embedding_cfg.get("offline_mode", False)
            versioned_index = bool(embedding_cfg.get("versioned_index", True))
            vm_sig = inspect.signature(VectorIndexManager.__init__).parameters
            vm_kwargs = {
                "model_name": embedding_cfg.get("model_name", "paraphrase-multilingual-MiniLM-L12-v2"),
                "device": embedding_cfg.get("device", "cpu"),
                "offline_mode": offline_mode,
            }
            if "versioned_index" in vm_sig:
                vm_kwargs["versioned_index"] = versioned_index
            vector = VectorIndexManager(client, **vm_kwargs)
            vector.embed_and_update_entities()
            if hasattr(vector, "embed_and_update_chunks"):
                vector.embed_and_update_chunks()
            if hasattr(vector, "embed_and_update_facts"):
                vector.embed_and_update_facts()
            index_ready = vector.create_index()
            if hasattr(vector, "create_chunk_and_fact_indexes"):
                vector.create_chunk_and_fact_indexes()
            emb_dim = getattr(vector, "_dim", None)
            if emb_dim is None and hasattr(vector, "dim") and not isinstance(getattr(type(vector), "dim", None), property):
                emb_dim = getattr(vector, "dim", None)
            if isinstance(emb_dim, int) and existing_manifest.get("embedding_dimension") not in (None, emb_dim):
                raise ConflictVersionError(
                    f"Manifest embedding_dimension 不匹配: expected={existing_manifest.get('embedding_dimension')}, got={emb_dim}",
                    detail={"mismatched_fields": ["embedding_dimension"], "source_id": doc_id},
                )

            if not skip_resolution:
                sync_checkpoint("resolution_review", "running")
                update("resolution_review", len(chunks), len(chunks))
                from src.resolution.llm_disambiguator import LLMDisambiguator
                from src.resolution.synonym_engine import SynonymEdgeEngine

                existing_graph_entities: list[dict] = []
                if hasattr(client, "run"):
                    try:
                        existing_graph_entities = client.run(
                            "MATCH (e:Entity {graph: $graph}) "
                            "RETURN coalesce(e.entity_id, '') AS entity_id, e.name AS name, e.type AS type, "
                            "coalesce(properties(e)['canonical_type'], e.type) AS canonical_type, "
                            "coalesce(e.description, '') AS description, "
                            "coalesce(properties(e)['context_definition'], '') AS context_definition",
                            {"graph": client.graph_name},
                        )
                    except Exception:
                        existing_graph_entities = []

                emb_model = None
                try:
                    emb_model = getattr(vector, "model", None)
                except Exception:
                    emb_model = None

                # G-10: 装配每个实体的原文证据与 1-hop 邻域注入 SynonymEdgeEngine -> decide_pair()
                chunk_text_map = {c.get("chunk_id", ""): c.get("text", "") for c in chunks}
                eid_by_name: dict[str, str] = {}
                for ent in list(existing_graph_entities) + list(entities):
                    eid = ent.get("entity_id") or make_entity_id(ent.get("type", ""), ent.get("name", ""))
                    if ent.get("name") and ent["name"] not in eid_by_name:
                        eid_by_name[ent["name"]] = eid
                evidence_by_eid: dict[str, str] = {}
                for fact in facts:
                    stmt = str(fact.get("statement") or fact.get("evidence") or "")
                    for ename in fact.get("entities") or []:
                        eid = eid_by_name.get(ename)
                        if eid and eid not in evidence_by_eid and stmt:
                            evidence_by_eid[eid] = stmt
                for ent in entities:
                    eid = ent.get("entity_id") or eid_by_name.get(ent.get("name", ""), "")
                    if eid and eid not in evidence_by_eid:
                        c_txt = chunk_text_map.get(ent.get("chunk_id", ""), "")
                        if c_txt:
                            evidence_by_eid[eid] = c_txt[:200]
                neighbors_by_eid: dict[str, list[str]] = {}
                for rel in relations:
                    s_name, t_name = rel.get("source", ""), rel.get("target", "")
                    seid, teid = eid_by_name.get(s_name), eid_by_name.get(t_name)
                    if seid and t_name:
                        neighbors_by_eid.setdefault(seid, []).append(t_name)
                    if teid and s_name:
                        neighbors_by_eid.setdefault(teid, []).append(s_name)

                disambig_cfg = domain_config.get("disambiguation") or {}
                syn_engine = SynonymEdgeEngine(
                    abbreviations=domain_config.get("abbreviations") or {},
                    embedding_model=emb_model,
                    llm_disambiguator=LLMDisambiguator(self.llm),
                    auto_vector_threshold=float(disambig_cfg.get("auto_vector_threshold", 0.88)),
                    review_vector_threshold=float(disambig_cfg.get("review_vector_threshold", 0.72)),
                    lexical_threshold=float(disambig_cfg.get("lexical_threshold", 0.45)),
                    polysemy_threshold=float(disambig_cfg.get("polysemy_sim_threshold", 0.55)),
                )
                links = syn_engine.build_links(
                    entities,
                    existing_graph_entities,
                    evidence_by_eid=evidence_by_eid,
                    neighbors_by_eid=neighbors_by_eid,
                )
                syn_engine.apply_to_neo4j(client, links, run_id=run_id)
                atomic_json(directory / "synonym_edges.json", links["synonym_edges"])
                atomic_json(directory / "resolution_review_queue.json", links["review_queue"])
                atomic_json(directory / "polysemy_alerts.json", links["polysemy_alerts"])
                atomic_json(directory / "resolution_suggestions.json", links["synonym_edges"] + links["is_a_edges"])

            update("publishing", len(chunks), len(chunks))
            state["index_ready"] = bool(index_ready)
            final_stage = "published" if index_ready else "published_degraded"
            final_status = "completed" if index_ready else "completed_degraded"
            checksum = _compute_outputs_checksum(chunks, entities, relations, facts)
            extra = {"outputs_checksum": checksum}
            if isinstance(emb_dim, int):
                extra["embedding_dimension"] = emb_dim
            sync_checkpoint(final_stage, final_status, extra_manifest=extra)
        except Exception as exc:
            err_code = exc.error_code.value if isinstance(exc, GraphRAGError) else ErrorCode.INTERNAL_ERROR.value
            sync_checkpoint("failed", "failed", error_code=err_code, error_type=type(exc).__name__)
            raise
        finally:
            if client is not None:
                client.close()

        update("completed", len(chunks), len(chunks))
        return {
            "document_id": doc_id,
            "chunks": len(chunks),
            "child_chunks": len(child_chunks),
            "entities": len(entities),
            "relations": len(relations),
            "facts": len(facts),
            "index_ready": bool(state.get("index_ready", False)),
            "status": state.get("status", "completed"),
            "outputs_checksum": manifest.get("outputs_checksum", ""),
        }
