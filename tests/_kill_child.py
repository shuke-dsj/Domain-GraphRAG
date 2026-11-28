from __future__ import annotations
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(sys.argv[1])
OUT = Path(sys.argv[2])
STAGE_FILE = Path(sys.argv[3])
TARGET = sys.argv[4]
GRAPH = sys.argv[5]
TEXT = sys.argv[6]
TARGET_DONE = int(sys.argv[7]) if len(sys.argv) > 7 else -1
sys.path.insert(0, str(ROOT))
from src.pipeline.ingestion import IngestionPipeline


class FixtureLLM:
    def extract_entities(self, text, chunk_id="", chunk_preview=""):
        return {
            "entities": [
                {"name": "砂岩", "type": "岩石", "description": "碎屑岩有效储层岩石"},
                {"name": "有效储层", "type": "储层", "description": "具工业油气流能力的储层"},
            ],
            "facts": [
                {"statement": "砂岩属于典型有效储层，孔隙度决定储集能力。", "entities": ["砂岩", "有效储层"]}
            ],
            "relations": [{"source": "砂岩", "target": "有效储层", "relation_type": "属于", "evidence": "砂岩属于有效储层"}],
        }

    def chat(self, messages, **kwargs):
        return '{"decision": "abstain", "confidence": 0.5, "reason": "fixture"}'


settings = SimpleNamespace(
    paths={"extracted_dir": str(OUT / "extracted"), "domain_config_dir": str(ROOT / "domain_config")},
    domain="general.yaml",
    extraction={"chunk_target_tokens": 120, "chunk_min_tokens": 40, "child_target_tokens": 60, "child_overlap_tokens": 10, "max_concurrent": 1},
    neo4j={
        "uri": os.getenv("NEO4J_URI", "bolt://localhost:7687"),
        "user": os.getenv("NEO4J_USER", "neo4j"),
        "password": os.getenv("NEO4J_PASSWORD", "password"),
        "database": os.getenv("NEO4J_DATABASE", "neo4j"),
        "graph": GRAPH,
    },
    embedding={"model_name": str(ROOT / "models" / "paraphrase-multilingual-MiniLM-L12-v2"), "device": "cpu", "offline_mode": True, "versioned_index": True},
    reranker={"model_name": str(ROOT / "models" / "bge-reranker-base"), "device": "cpu"},
)


def progress(stage, done, total):
    STAGE_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = STAGE_FILE.with_suffix(".tmp")
    payload = json.dumps({"stage": stage, "done": done, "total": total})
    for _ in range(20):
        try:
            tmp.write_text(payload, encoding="utf-8")
            tmp.replace(STAGE_FILE)
            break
        except PermissionError:
            time.sleep(0.01)
    if stage == TARGET and (TARGET_DONE < 0 or done >= TARGET_DONE):
        time.sleep(60)


IngestionPipeline(settings, FixtureLLM()).run_from_texts([TEXT], source_doc="kill-recovery.md", skip_resolution=False, progress=progress)
