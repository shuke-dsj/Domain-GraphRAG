"""Neo4j 客户端 —— 连接管理、会话池、参数化查询与瞬态重试"""

from __future__ import annotations

import hashlib
import logging
import socket
import time
from typing import Any, Callable, Dict, List, TypeVar
from urllib.parse import urlsplit, urlunsplit

from neo4j import Driver, GraphDatabase, Session, unit_of_work
from neo4j.exceptions import Neo4jError, TransientError

from src.errors import ErrorCode, StorageError

logger = logging.getLogger(__name__)
_T = TypeVar("_T")


class Neo4jClient:
    """Neo4j 图数据库客户端，封装连接池、事务超时、瞬态重试与参数化查询

    社区版通过 graph_name 属性隔离不同知识库（企业版可直接建多个数据库）。
    """

    def __init__(
        self,
        uri: str,
        user: str,
        password: str,
        database: str = "neo4j",
        graph_name: str = "default",
        *,
        max_connection_pool_size: int = 50,
        connection_acquisition_timeout: float = 60.0,
        transaction_timeout: float = 30.0,
        max_retries: int = 2,
    ):
        self.uri = uri
        self.user = user
        self.database = database
        self.graph_name = graph_name
        self.max_connection_pool_size = max_connection_pool_size
        self.connection_acquisition_timeout = connection_acquisition_timeout
        self.transaction_timeout = transaction_timeout
        self.max_retries = max(0, int(max_retries))
        driver_uri = self._resolve_local_driver_uri(uri)
        self._driver: Driver = GraphDatabase.driver(
            driver_uri,
            auth=(user, password),
            max_connection_pool_size=max_connection_pool_size,
            connection_acquisition_timeout=connection_acquisition_timeout,
        )
        self._verify_connection()

    @staticmethod
    def _resolve_local_driver_uri(uri: str) -> str:
        """Windows 上 localhost 优先解析 ::1 会触发 ~2s TCP 超时；若仅 127.0.0.1 可达则直连 IPv4。"""
        try:
            parts = urlsplit(uri)
            if parts.scheme not in ("bolt", "neo4j") or parts.hostname != "localhost":
                return uri
            port = parts.port or 7687
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s4:
                s4.settimeout(0.05)
                if s4.connect_ex(("127.0.0.1", port)) != 0:
                    return uri
            try:
                with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as s6:
                    s6.settimeout(0.05)
                    if s6.connect_ex(("::1", port)) == 0:
                        return uri
            except OSError:
                pass
            netloc = f"127.0.0.1:{parts.port}" if parts.port else "127.0.0.1"
            if parts.username is not None:
                auth = f"{parts.username}:{parts.password}@" if parts.password is not None else f"{parts.username}@"
                netloc = f"{auth}{netloc}"
            return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))
        except Exception:
            return uri

    def _verify_connection(self):
        try:
            with self._driver.session(database=self.database) as session:
                session.run("RETURN 1")
            logger.info("Neo4j connected: %s, db=%s, graph=%s", self.uri, self.database, self.graph_name)
        except Exception as e:
            self._driver.close()
            hint = ""
            err_str = str(e)
            if "Unauthorized" in err_str or "authentication" in err_str.lower():
                hint = (
                    "\nNeo4j 认证失败。请检查：\n"
                    "  1. 是否已从 .env.example 创建 .env 文件并填入真实密码？\n"
                    "  2. Neo4j 用户名/密码是否正确？（默认 neo4j/你的密码）\n"
                    "  3. Neo4j 服务是否已启动？"
                )
            logger.error("Neo4j connection failed: %s%s", e, hint)
            raise StorageError(
                f"Neo4j connection failed: {e}{hint}",
                error_code=ErrorCode.NEO4J_UNAVAILABLE,
                retryable=True,
            ) from e

    @property
    def driver(self) -> Driver:
        return self._driver

    def session(self) -> Session:
        return self._driver.session(database=self.database)

    def _run_with_retry(self, fn: Callable[[], _T]) -> _T:
        retries = max(0, int(getattr(self, "max_retries", 2)))
        last_error: Exception | None = None
        for attempt in range(retries + 1):
            try:
                return fn()
            except TransientError as exc:
                last_error = exc
                if attempt < retries:
                    time.sleep(min(0.2 * (2 ** attempt), 1.0))
        raise StorageError(
            f"Neo4j transient transaction failed after {retries + 1} attempts: {last_error}",
            error_code=ErrorCode.NEO4J_UNAVAILABLE,
            retryable=True,
        ) from last_error

    # ── 通用查询 ────────────────────────────────────────────

    def run(self, cypher: str, params: dict = None) -> List[Dict[str, Any]]:
        """执行参数化 Cypher 查询，返回记录列表"""
        with self.session() as session:
            result = session.run(cypher, params or {})
            return [dict(record) for record in result]

    def execute_write(self, cypher: str, params: dict = None):
        """执行写事务（含瞬态错误有限重试与事务超时）"""
        timeout = getattr(self, "transaction_timeout", 30.0)

        @unit_of_work(timeout=timeout)
        def work(tx):
            return tx.run(cypher, params or {}).consume()

        def op():
            with self.session() as session:
                session.execute_write(work)

        self._run_with_retry(op)

    def execute_write_batch(self, statements: list[tuple[str, dict]]):
        """在同一个 Neo4j 事务中原子执行一组写语句。"""
        if not statements:
            return
        timeout = getattr(self, "transaction_timeout", 30.0)

        @unit_of_work(timeout=timeout)
        def work(tx):
            for cypher, params in statements:
                tx.run(cypher, params or {}).consume()

        def op():
            with self.session() as session:
                session.execute_write(work)

        self._run_with_retry(op)

    def execute_read(self, cypher: str, params: dict = None) -> List[Dict[str, Any]]:
        """执行读事务"""
        timeout = getattr(self, "transaction_timeout", 30.0)

        @unit_of_work(timeout=timeout)
        def work(tx):
            return [dict(record) for record in tx.run(cypher, params or {})]

        def op():
            with self.session() as session:
                return session.execute_read(work)

        return self._run_with_retry(op)

    # ── Schema 初始化 ─────────────────────────────────────

    def init_schema(self):
        """创建稳定主键约束与索引，并移除遗留的全局 entity_name_graph 唯一约束。"""
        self.migrate_entity_ids()

        # 解除旧版 (e.name, e.graph) 唯一约束，允许同名不同类型实体共存
        try:
            self.run("DROP CONSTRAINT entity_name_graph IF EXISTS")
        except Neo4jError as e:
            logger.warning("Drop legacy constraint entity_name_graph skipped/failed: %s", type(e).__name__)

        constraints = [
            "CREATE CONSTRAINT chunk_id_graph IF NOT EXISTS "
            "FOR (c:Chunk) REQUIRE (c.chunk_id, c.graph) IS UNIQUE",
            "CREATE CONSTRAINT entity_id_graph IF NOT EXISTS "
            "FOR (e:Entity) REQUIRE (e.entity_id, e.graph) IS UNIQUE",
            "CREATE CONSTRAINT fact_id_graph IF NOT EXISTS "
            "FOR (f:Fact) REQUIRE (f.fact_id, f.graph) IS UNIQUE",
        ]
        indexes = [
            "CREATE INDEX entity_type IF NOT EXISTS FOR (e:Entity) ON (e.type)",
            "CREATE INDEX entity_name IF NOT EXISTS FOR (e:Entity) ON (e.name)",
            "CREATE INDEX entity_graph IF NOT EXISTS FOR (e:Entity) ON (e.graph)",
            "CREATE INDEX chunk_parent IF NOT EXISTS FOR (c:Chunk) ON (c.parent_chunk_id)",
        ]

        for cypher in constraints + indexes:
            try:
                self.run(cypher)
            except Neo4jError as e:
                # IF NOT EXISTS 已经覆盖已存在场景，其余错误必须阻断写入。
                logger.error("Schema init failed: %s", type(e).__name__)
                raise StorageError(
                    "Neo4j schema initialization failed",
                    error_code=ErrorCode.NEO4J_UNAVAILABLE,
                ) from e

        fulltext_indexes = [
            "CREATE FULLTEXT INDEX chunk_text_fulltext IF NOT EXISTS "
            "FOR (c:Chunk) ON EACH [c.text, c.contextual_text]",
            "CREATE FULLTEXT INDEX fact_text_fulltext IF NOT EXISTS "
            "FOR (f:Fact) ON EACH [f.statement]",
        ]
        for cypher in fulltext_indexes:
            try:
                self.run(cypher)
            except Exception as exc:
                logger.warning("Fulltext index creation skipped/unsupported: %s", type(exc).__name__)

    def migrate_entity_ids(self):
        """为旧图中缺失 entity_id 的实体补齐稳定 ID。"""
        rows = self.run(
            "MATCH (e:Entity {graph: $graph}) WHERE e.entity_id IS NULL "
            "RETURN elementId(e) AS element_id, e.name AS name, e.type AS type",
            {"graph": self.graph_name},
        )
        for row in rows:
            entity_id = hashlib.sha256(
                f"{row.get('type', '')}\0{row.get('name', '')}".encode("utf-8")
            ).hexdigest()[:32]
            self.execute_write(
                "MATCH (e:Entity) WHERE elementId(e) = $element_id SET e.entity_id = $entity_id",
                {"element_id": row["element_id"], "entity_id": entity_id},
            )

    def clear_graph(self):
        """清空当前 graph 下的所有节点和关系"""
        self.run(
            "MATCH (n {graph: $graph}) DETACH DELETE n",
            {"graph": self.graph_name},
        )

    def close(self):
        self._driver.close()
