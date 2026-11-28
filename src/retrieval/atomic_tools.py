"""原子化 Cypher 工具 —— Agent 传参调用，避免 Text-to-Cypher 风险与跨图穿透"""

from typing import Dict, List, Optional

from src.storage.neo4j_client import Neo4jClient


class AtomicTools:
    """封装高频图检索动作为参数化函数，支持 entity_id 精确主键检索并保证图隔离。"""

    def __init__(self, client: Neo4jClient):
        self.client = client
        self.graph = client.graph_name

    def get_n_hop_neighbors(
        self,
        entity_name: str,
        depth: int = 2,
        directed: bool = False,
        limit: int = 50,
        *,
        entity_id: str | None = None,
    ) -> List[Dict]:
        """获取实体 N 跳范围内的邻居子图（优先按 entity_id 锚定，防同名跨类型混并）。"""
        if not isinstance(depth, int) or isinstance(depth, bool) or not 1 <= depth <= 3:
            raise ValueError("depth must be an integer between 1 and 3")
        limit = max(1, min(int(limit), 30))
        right_arrow = ">" if directed else ""
        start_filter = (
            "AND (coalesce(start.entity_id, start.name) = $entity_id OR ($name <> '' AND start.name = $name))"
            if entity_id
            else "AND start.name = $name"
        )
        cypher = f"""
        MATCH path = (start:Entity {{graph: $graph}})-[*1..{depth}]-{right_arrow}(neighbor:Entity)
        WHERE all(n IN nodes(path) WHERE n.graph = $graph)
          {start_filter}
          AND all(r IN relationships(path) WHERE type(r) IN ['RELATES', 'IS_A'])
        WITH path LIMIT $limit
        RETURN [n in nodes(path) | n.name] AS node_chain,
               [n in nodes(path) | coalesce(n.entity_id, n.name)] AS entity_id_chain,
               [r in relationships(path) | COALESCE(r.type, type(r))] AS edge_types,
               [i IN range(0, length(path)-1) | startNode(relationships(path)[i]) = nodes(path)[i]] AS directions,
               [r in relationships(path) | COALESCE(r.chunk_ids, [])] AS evidence_ids,
               [n in nodes(path) | COALESCE(n.description, '')] AS descriptions
        """
        params = {"name": entity_name, "limit": limit, "graph": self.graph}
        if entity_id:
            params["entity_id"] = entity_id
        return self.client.run(cypher, params)

    def find_shortest_path(
        self,
        entity_a: str,
        entity_b: str,
        max_depth: int = 4,
        *,
        entity_a_id: str | None = None,
        entity_b_id: str | None = None,
    ) -> List[Dict]:
        """查找同图内两个实体之间的最短路径（强制校验中间节点全部属于当前 $graph）。"""
        if not isinstance(max_depth, int) or isinstance(max_depth, bool) or not 1 <= max_depth <= 4:
            raise ValueError("max_depth must be an integer between 1 and 4")
        filter_a = "AND coalesce(a.entity_id, a.name) = $a_id" if entity_a_id else "AND a.name = $a"
        filter_b = "AND coalesce(b.entity_id, b.name) = $b_id" if entity_b_id else "AND b.name = $b"
        cypher = f"""
        MATCH path = shortestPath(
            (a:Entity {{graph: $graph}})-[*1..{max_depth}]-(b:Entity {{graph: $graph}})
        )
        WHERE all(n IN nodes(path) WHERE n.graph = $graph)
          {filter_a}
          {filter_b}
          AND all(r IN relationships(path) WHERE type(r) IN ['RELATES', 'IS_A'])
        RETURN [n in nodes(path) | n.name] AS path_nodes,
               [n in nodes(path) | coalesce(n.entity_id, n.name)] AS path_entity_ids,
               [r in relationships(path) | type(r)] AS edge_types,
               length(path) AS path_length
        """
        params = {"a": entity_a, "b": entity_b, "graph": self.graph}
        if entity_a_id:
            params["a_id"] = entity_a_id
        if entity_b_id:
            params["b_id"] = entity_b_id
        return self.client.run(cypher, params)

    def get_entity_context(self, entity_name: str, *, entity_id: str | None = None) -> List[Dict]:
        """获取实体详细上下文（优先按 entity_id 精准定位）。"""
        anchor = "entity_id: $entity_id, graph: $graph" if entity_id else "name: $name, graph: $graph"
        cypher = f"""
        MATCH (e:Entity {{{anchor}}})
        OPTIONAL MATCH (e)-[r:RELATES]-(other:Entity {{graph: $graph}})
        OPTIONAL MATCH (e)-[:APPEARS_IN]->(c:Chunk {{graph: $graph}})
        WHERE c IS NULL OR coalesce(c.is_active, true) = true
        RETURN coalesce(e.entity_id, e.name) AS entity_id,
               e.name AS name,
               e.type AS type,
               e.description AS description,
               e.aliases AS aliases,
               collect(DISTINCT other.name)[0..10] AS related_entities,
               collect(DISTINCT c.text)[0..3] AS source_snippets
        """
        params = {"name": entity_name, "graph": self.graph}
        if entity_id:
            params["entity_id"] = entity_id
        return self.client.run(cypher, params)

    def get_entities_by_type(self, entity_type: str, limit: int = 100) -> List[Dict]:
        """按类型列出实体"""
        limit = max(1, min(int(limit), 200))
        return self.client.run(
            "MATCH (e:Entity {type: $type, graph: $graph}) "
            "RETURN coalesce(e.entity_id, e.name) AS entity_id, e.name AS name, e.description AS description LIMIT $limit",
            {"type": entity_type, "limit": limit, "graph": self.graph},
        )

    def check_relation_exists(
        self,
        source: str,
        target: str,
        relation_type: Optional[str] = None,
        *,
        source_entity_id: str | None = None,
        target_entity_id: str | None = None,
    ) -> bool:
        """检查两个实体间是否存在特定关系"""
        anchor_a = "entity_id: $source_id, graph: $graph" if source_entity_id else "name: $source, graph: $graph"
        anchor_b = "entity_id: $target_id, graph: $graph" if target_entity_id else "name: $target, graph: $graph"
        cypher = f"""
        MATCH (a:Entity {{{anchor_a}}})-[r:RELATES]->(b:Entity {{{anchor_b}}})
        WHERE $relation_type IS NULL OR r.type = $relation_type
        RETURN count(r) > 0 AS exists
        """
        params = {"source": source, "target": target, "graph": self.graph, "relation_type": relation_type}
        if source_entity_id:
            params["source_id"] = source_entity_id
        if target_entity_id:
            params["target_id"] = target_entity_id
        results = self.client.run(cypher, params)
        return results[0]["exists"] if results else False

    def search_entity_by_name(self, keyword: str, limit: int = 10) -> List[Dict]:
        """按名称模糊搜索实体"""
        limit = max(1, min(int(limit), 100))
        cypher = """
        MATCH (e:Entity)
        WHERE e.graph = $graph AND e.name CONTAINS $keyword
        RETURN coalesce(e.entity_id, e.name) AS entity_id, e.name AS name, e.type AS type, e.description AS description
        LIMIT $limit
        """
        return self.client.run(cypher, {"keyword": keyword, "limit": limit, "graph": self.graph})
