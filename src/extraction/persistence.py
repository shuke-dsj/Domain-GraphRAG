"""实体提取结果的 JSON 持久化"""


from __future__ import annotations
import json
import os
from pathlib import Path
from src.extraction.models import ExtractionResult


def _atomic_dump(path: Path, value):
    """以临时文件 + fsync + replace 防止进程中断留下半个 JSON。"""
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def save_extraction_results(
    results: list[ExtractionResult],
    output_dir: str | Path,
):
    """将提取结果保存为 entities.json、relations.json、chunks.json"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_entities = []
    all_relations = []
    all_chunks = []

    for r in results:
        for e in r.entities:
            all_entities.append(e.model_dump())
        for rel in r.relations:
            all_relations.append(rel.model_dump())
        all_chunks.append({
            "chunk_id": r.chunk_id,
            "text": r.chunk_text,
        })

    _atomic_dump(output_dir / "entities.json", all_entities)
    _atomic_dump(output_dir / "relations.json", all_relations)
    _atomic_dump(output_dir / "chunks.json", all_chunks)


def load_extraction_results(
    input_dir: str | Path,
) -> list[dict]:
    """加载已保存的提取结果"""
    input_dir = Path(input_dir)
    results = {"entities": [], "relations": [], "chunks": []}
    for key in results:
        path = input_dir / f"{key}.json"
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                results[key] = json.load(f)
    return results
