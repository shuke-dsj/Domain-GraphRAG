"""L2/L4 真实子进程 20 次随机阶段 Kill-Recovery 验证（覆盖 mid-extracting 至 publishing 全阶段）。"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
TEXT = "\n\n".join(
    [
        f"第{i}节：砂岩有效储层在区域构造带中表现稳定，砂岩有效孔隙度与渗透率决定产能指标{i}。" * 4
        for i in range(1, 9)
    ]
)

# 共 20 次 Kill 注入：7 次发生在 extracting 中途（不同 chunk done 进度），其余 13 次覆盖 validating/building/embedding/resolution_review/publishing
KILL_SCHEDULE: list[tuple[str, int]] = [
    ("extracting", 1),
    ("extracting", 2),
    ("extracting", 3),
    ("extracting", 1),
    ("extracting", 2),
    ("extracting", 3),
    ("extracting", 2),
    ("validating", -1),
    ("validating", -1),
    ("building", -1),
    ("building", -1),
    ("building", -1),
    ("embedding", -1),
    ("embedding", -1),
    ("embedding", -1),
    ("resolution_review", -1),
    ("resolution_review", -1),
    ("publishing", -1),
    ("publishing", -1),
    ("publishing", -1),
]


def _neo4j_conn() -> tuple[str, str, str]:
    sys.path.insert(0, str(ROOT))
    from src.config.settings import Settings

    s = Settings.load()
    return (
        os.getenv("NEO4J_URI") or s.neo4j.get("uri", "bolt://localhost:7687"),
        os.getenv("NEO4J_USER") or s.neo4j.get("user", "neo4j"),
        os.getenv("NEO4J_PASSWORD") or s.neo4j.get("password", ""),
    )


def graph_hash(graph: str) -> str:
    sys.path.insert(0, str(ROOT))
    from src.storage.neo4j_client import Neo4jClient

    uri, user, pwd = _neo4j_conn()
    client = Neo4jClient(uri, user, pwd, graph_name=graph)
    try:
        nodes = client.run(
            "MATCH (x {graph:$graph}) "
            "RETURN labels(x) AS labels, coalesce(x.entity_id, x.fact_id, x.chunk_id, x.name, elementId(x)) AS id "
            "ORDER BY id",
            {"graph": graph},
        )
        edges = client.run(
            "MATCH (a {graph:$graph})-[r]->(b {graph:$graph}) "
            "RETURN coalesce(a.entity_id, a.fact_id, a.chunk_id, a.name) AS a, "
            "type(r) AS t, coalesce(b.entity_id, b.fact_id, b.chunk_id, b.name) AS b "
            "ORDER BY a, t, b",
            {"graph": graph},
        )
        payload = json.dumps([nodes, edges], ensure_ascii=False, sort_keys=True).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()
    finally:
        client.close()


def run_child(out: Path, stage: str, target_done: int, graph: str, kill: bool = False):
    stage_file = out / "stage.json"
    uri, user, pwd = _neo4j_conn()
    env = os.environ.copy()
    env.update(NEO4J_URI=uri, NEO4J_USER=user, NEO4J_PASSWORD=pwd)
    proc = subprocess.Popen(
        [sys.executable, str(ROOT / "tests" / "_kill_child.py"), str(ROOT), str(out), str(stage_file), stage, graph, TEXT, str(target_done)],
        cwd=ROOT,
        env=env,
    )
    if kill:
        deadline = time.time() + 120
        while time.time() < deadline:
            if proc.poll() is not None:
                raise AssertionError(f"child exited early ({proc.returncode}) before stage: {stage}")
            if stage_file.exists():
                try:
                    cur = json.loads(stage_file.read_text(encoding="utf-8"))
                    if cur.get("stage") == stage and (target_done < 0 or int(cur.get("done", 0)) >= target_done):
                        proc.kill()
                        proc.wait(timeout=15)
                        return
                except (OSError, ValueError):
                    pass
            time.sleep(0.1)
        proc.kill()
        proc.wait(timeout=15)
        raise AssertionError(f"stage not reached: {stage} (done>={target_done})")
    if proc.wait(timeout=240) != 0:
        raise AssertionError(f"child failed during recovery: {stage}")


def main() -> int:
    assert len(KILL_SCHEDULE) == 20
    with tempfile.TemporaryDirectory() as temp_dir:
        temp = Path(temp_dir)
        baseline_graph = "kill_base_" + uuid.uuid4().hex[:8]
        run_child(temp / "baseline", "never", -1, baseline_graph, kill=False)
        baseline_hash = graph_hash(baseline_graph)

        try:
            for idx, (stage, td) in enumerate(KILL_SCHEDULE, 1):
                graph = f"kill_{idx}_{stage}_{uuid.uuid4().hex[:6]}"
                out = temp / f"run_{idx}"
                try:
                    run_child(out, stage, td, graph, kill=True)
                    run_child(out, "never", -1, graph, kill=False)
                    recovered_hash = graph_hash(graph)
                    if recovered_hash != baseline_hash:
                        raise AssertionError(f"run #{idx} ({stage} done={td}) hash mismatch: {recovered_hash} != {baseline_hash}")
                    print(f"kill_{idx:02d}_{stage}(done={td})=PASS hash={recovered_hash[:12]}")
                finally:
                    from src.storage.neo4j_client import Neo4jClient

                    uri, user, pwd = _neo4j_conn()
                    cl = Neo4jClient(uri, user, pwd, graph_name=graph)
                    try:
                        cl.clear_graph()
                    finally:
                        cl.close()
        finally:
            from src.storage.neo4j_client import Neo4jClient

            uri, user, pwd = _neo4j_conn()
            cl = Neo4jClient(uri, user, pwd, graph_name=baseline_graph)
            try:
                cl.clear_graph()
            finally:
                cl.close()

    print("REAL_INGESTION_KILL_RECOVERY_20X=PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
