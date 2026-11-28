"""真实 Neo4j P0 验收脚本。

运行前设置 NEO4J_URI、NEO4J_USER、NEO4J_PASSWORD，可选 NEO4J_DATABASE。
脚本只使用随机 marker，事务失败后会清理 marker 节点，不执行全图删除。
"""

from __future__ import annotations

import os
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.storage.neo4j_client import Neo4jClient
from src.storage.vector_index import VectorIndexManager


def main() -> int:
    uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    user = os.getenv("NEO4J_USER", "neo4j")
    password = os.getenv("NEO4J_PASSWORD", "")
    database = os.getenv("NEO4J_DATABASE", "neo4j")
    graph = f"acceptance_{uuid.uuid4().hex[:12]}"
    marker = f"p0_{uuid.uuid4().hex}"
    client = None
    try:
        client = Neo4jClient(uri, user, password, database=database, graph_name=graph)
        try:
            client.execute_write_batch([
                (
                    "CREATE (n:Entity {name: $name, graph: $graph, marker: $marker})",
                    {"name": "rollback_probe", "graph": graph, "marker": marker},
                ),
                ("THIS IS INVALID CYPHER", {}),
            ])
        except Exception:
            pass
        remaining = client.run(
            "MATCH (n:Entity {graph: $graph, marker: $marker}) RETURN count(n) AS count",
            {"graph": graph, "marker": marker},
        )[0]["count"]
        if remaining != 0:
            raise AssertionError(f"事务回滚失败，残留节点数={remaining}")
        print("TRANSACTION_ROLLBACK=PASS")

        model_name = os.getenv(
            "NEO4J_ACCEPTANCE_EMBEDDING_MODEL",
            str(Path(__file__).resolve().parents[1] / "models" / "paraphrase-multilingual-MiniLM-L12-v2"),
        )
        manager = VectorIndexManager(client, model_name=model_name, device="cpu")
        info = manager.get_index_info()
        if not info:
            if not manager.create_index():
                raise AssertionError("未找到 entity_description_vector 索引，且创建失败")
            info = manager.get_index_info()
            if not info:
                raise AssertionError("创建后仍未找到 entity_description_vector 索引")
        if not manager.wait_until_online(timeout=0):
            raise AssertionError(f"向量索引未 ONLINE: state={info.get('state')}")
        print(f"VECTOR_INDEX_ONLINE=PASS state={info.get('state')}")
        actual_dimension = manager._index_dimension(info.get("options"))
        print(f"VECTOR_INDEX_DIMENSION={actual_dimension}")
        if int(actual_dimension) != int(manager.dim):
            raise AssertionError(f"正常模型维度校验失败: index={actual_dimension}, model={manager.dim}")
        manager._dim = 768
        try:
            manager.wait_until_online(timeout=0)
        except ValueError:
            print("VECTOR_INDEX_DIMENSION_MISMATCH=PASS")
        else:
            raise AssertionError("错误模型维度未被拒绝")
        return 0
    except Exception as exc:
        print(f"ACCEPTANCE_FAILED={type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    finally:
        if client is not None:
            try:
                client.run(
                    "MATCH (n {graph: $graph, marker: $marker}) DETACH DELETE n",
                    {"graph": graph, "marker": marker},
                )
            finally:
                client.close()


if __name__ == "__main__":
    raise SystemExit(main())
