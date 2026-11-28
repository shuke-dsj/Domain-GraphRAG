# 模块 6 归档：Web 单例并发解耦与 Gate B 部门级综合验收

> **模块定位**：打通部门级生产部署的"最后一公里"，解决 Web 服务每请求重复加载模型、全局会话互斥锁死、SQLite 锁库与大文本 bloat、缺乏可观测性探针、流式响应与文档 API 级清理能力等问题，并在真实 Neo4j 5.26 + 本地 SentenceTransformer 模型下完成 **20 并发压测与全系统 Gate B 综合验收**。

---

## 1. 原项目设计与核心缺陷

在模块 6 改造前，[src/web/app.py](../../src/web/app.py) 与底层连接/检索链路在单人 PoC 演示下尚可运行，但在部门级多人并发场景存在 **6 类致命瓶颈**：

1. **伪无状态与重复初始化灾难**：早期 `/api/ask` 路径或依赖构造未对 `Neo4jClient`、`SentenceTransformer` 与 `QueryPipeline` 建立配置签名感知的进程级单例，或缺少缓存清理/重建钩子；同时 `VectorIndexManager` 在 HippoRAG 2 单次检索中对 `chunk` / `fact` / `entity` 分别执行了 **3 次独立查询编码**。
2. **全局 `session_lock` 串行阻塞（跨会话连坐）**：不同用户（会话 A 与会话 B）本无数据竞争，但共用一把全局互斥锁，只要会话 A 正在生成或入库，会话 B、C、D 的读写全部被迫排队。
3. **SQLite 并发锁库与载荷膨胀**：默认 DELETE 日志模式下高并发易抛 `sqlite3.OperationalError: database is locked`；且上传文档原文直接作为 TEXT 大字段塞入 SQLite 任务行，导致 WAL/页面锁竞争加剧。
4. **运行黑盒与接口缺失**：
   - 缺少区分存活与就绪的 `/healthz` 和 `/readyz` 探针，无法判断 Neo4j 连通性与版本化向量索引 `ONLINE` 状态；
   - 仅支持同步阻塞 `/api/ask`，长答案场景无实时进度/分片 SSE（`/api/ask/stream`）；
   - 仅能查询上传状态，缺少 `DELETE /api/documents/{job_id}` 对接模块 5 图谱 GC 实现端到端闭环删档。
5. **高并发压测暴露的深层隐藏瓶颈（实测发现并根治）**：
   首次运行 20 并发真实 Neo4j 压测时，即便关闭了全局锁，`p95_ms` 仍高达 **3014.34ms**（超过 Gate B `< 2500ms` SLO）。通过分段打点隔离诊断，精确定位到两大隐形杀手：
   - **Neo4j Vector Index 并发争抢**：20 个线程同时调用 `search_similar_chunks` / `search_similar_facts` / `search_similar_entities`，因小图返回行数低于 `top_k` 又触发全图 Cypher 扫描（单次检索 6 次 Neo4j 往返 × 20 并发 = 120 次并发检索，`vec_f` 峰值高达 **2196.0ms**）；
   - **Windows `localhost` IPv6 回环超时**：`config.yaml` 默认 `bolt://localhost:7687` 在 Windows 下优先尝试连接 `::1`，当 Neo4j 仅监听 IPv4 `127.0.0.1` 时，并发建立新 Bolt 连接会触发约 **2050ms** 的系统级 TCP SYN 超时回退。

---

## 2. 改造与优化方案

### 2.1 Web 并发架构重塑（`src/web/app.py`）

- **配置签名感知单例（`get_neo4j_client()` / `get_query_pipeline()`）**：按 `(uri, user, database, graph, embedding_model, reranker_model, domain, llm_model)` 构造签名键，配置不变时全进程共享唯一直连池与本地模型权重；配置切换或调用 `reset_runtime_caches()` 时安全关闭并重建，压测实测 `pipeline_inits=1`。
- **分片会话锁（`_get_session_lock(session_id)`）**：按 `session_id` 粒度分配独立轻量互斥锁（并在删除会话时清理），保证同会话多轮消息顺序写入、`不同会话 100% 并发无阻塞`。
- **SQLite WAL + 上传外置 + 请求追踪**：初始化开启 `PRAGMA journal_mode=WAL` 与 `PRAGMA busy_timeout=30000`；上传原文本落盘至独立文件 `DATA/uploads/{job_id}.txt`，数据库仅保留路径引用；新增 `trace_middleware` 为每个 HTTP 请求注入 `X-Trace-ID` 并记录结构化延迟日志。
- **探针、SSE 与 API 级 GC**：
  - `GET /healthz`：轻量进程存活检查（毫秒级 200）；
  - `GET /readyz`：真实探测 Neo4j `RETURN 1`、版本化向量索引 `ONLINE` 状态与本地 Embedding 模型可用性，任一故障返回 HTTP `503` 与精确 `checks` 明细；
  - `POST /api/ask/stream`：标准 `text/event-stream`，依次推送 `event: meta`（trace_id / retrieval_mode）、`event: delta`（分片答案）与 `event: done`（完整结构化载荷与耗时指标）；
  - `DELETE /api/documents/{job_id}`：同步调用 `DocumentLifecycleManager.delete_document()` 执行图谱原子删档 GC、清理上传外置文本与 SQLite 任务记录，并自动递增图快照版本失效读缓存。

### 2.2 并发检索与连接池深度调优

- **查询向量单次编码与线程安全 LRU 缓存（`src/storage/vector_index.py`）**：新增 `_encode_query()`，使用 `_encode_lock` 保护 `OrderedDict`（`maxsize=256`）避免高并发 CPU OpenMP 线程抖动，并禁用 `show_progress_bar` 冗余开销。
- **图快照内存稠密向量矩阵（`src/retrieval/hybrid_search.py`）**：`_get_graph_snapshot()` 在受控规模（≤ 20,000 节点）下顺带拉取节点向量并构建归一化 `float32` 连续矩阵（`chunk_matrix`、`fact_matrix`、`entity_matrix`）。在线查询时仅编码 **1 次** `query_vec`，通过零 Neo4j I/O 的 BLAS 矩阵乘法 `mat @ q` 在亚毫秒内完成三路向量召回（矩阵缺失或超规模时无缝回退 Neo4j 原生向量检索）；写库、删档或同义边更新通过 `bump_graph_version()` 立即失效快照。
- **Windows 本地 `localhost` IPv4 快速直连（`src/storage/neo4j_client.py`）**：新增 `_resolve_local_driver_uri()`，仅当配置为明文 `bolt://localhost` / `neo4j://localhost` 且 `127.0.0.1` 可达而 `::1` 在 50ms 内未就绪时，自动直连 `127.0.0.1`，消除并发建池时的 2 秒 TCP SYN 回退停顿（保留 `self.uri` 审计显示与 TLS 域名校验兼容性）。

### 2.3 改造前后并发链路对比

```mermaid
flowchart LR
    subgraph Before["改造前：并发队列阻塞与 2 秒连接停顿"]
        direction TB
        U1["20 并发用户请求"] --> GL["全局唯一 session_lock<br/>跨会话排队等待"]
        GL --> LP["localhost 建池试探 ::1<br/>触发 ~2050ms SYN 超时"]
        LP --> NV["每请求 3 次编码 + 6 次 Neo4j 向量/全表扫描<br/>Lucene 竞争 vec_f 峰值 2196ms"]
    end

    subgraph After["改造后：单例复用 + 分片锁 + 亚秒级内存矩阵召回"]
        direction TB
        U2["20 并发用户请求"] --> SL["按 session_id 分片锁<br/>跨会话完全并行"]
        SL --> SG["签名感知 QueryPipeline 单例<br/>Neo4jClient 直连 127.0.0.1 (42ms 建池)"]
        SG --> EC["LRU 线程安全单次编码<br/>_encode_query (1x)"]
        EC --> MM["版本化图快照 BLAS 矩阵<br/>0-IO 三路召回 + PPR (P95 685.1ms)"]
    end
```

---

## 3. 形象示例：20 人同时查手册与一键删档流程

1. **早高峰 20 人并发提问**：
   某测井解释室 20 位工程师周一早上 9 点同时在 Web 端分别创建各自会话并发起提问（`NMR 测井 T2 截止值`、`砂岩孔隙度评价` 等）。
   - 优化前：1 号工程师卡住其余 19 人的全局锁；Neo4j 连接池每次在 `::1` 上白白等 2 秒，同时 120 次 Neo4j 向量检索把 Lucene 索引挤爆，第 20 位工程师等待超过 **3.01 秒**。
   - 优化后：Web 服务仅构建 **1 次** `QueryPipeline` 单例（`pipeline_inits=1`）；20 个会话分走 20 把独立分片锁、在 0.73 秒总墙钟时间内全部完成响应（`P95 = 685.1ms`，`error_rate = 0.0%`）。
2. **过期标准文档一键下线（API GC）**：
   管理员发现《旧版现场规范》已作废，调用 `DELETE /api/documents/{job_id}`，接口原子级移除其专属 `1` 个 Chunk、`1` 条 Fact、`1` 条独立 Relation 及成为孤岛的 `1` 个专有实体，并递增图版本号使内存检索快照即时刷新，跨文档共享概念与其余文档数据毫发无损。

---

## 4. 黄金验收结果与全系统回归台账

以下命令全部在**最后一次代码编辑后**于本机真实环境中执行通过（真实 Neo4j Community 5.26.34 + 本地模型 `models/paraphrase-multilingual-MiniLM-L12-v2`）：

### 4.1 全量模块单元测试（`unittest discover`）
- **命令**：`.\.venv\Scripts\python.exe -m compileall -q src main.py tests; .\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v`
- **结果**：**`Ran 73 tests in 25.049s` -> `OK`**（覆盖模块 1–6 及全部 P0/P1 回归契约）。

### 4.2 Gate B 部门级真实 Neo4j 综合验收（[`tests/gate_b_final_acceptance.py`](../../tests/gate_b_final_acceptance.py)）
| 验收检查项 | 优化前基线 / 预期门槛 | 本次实测结果 | 结论 |
|---|---|---|---|
| **存活与就绪探针** | `/healthz` 200；`/readyz` 校验 Neo4j 与向量索引 | `PROBES=PASS {'status': 'online', 'dimension': 384}` | **PASS** |
| **SSE 流式问答** | 含 `event: meta` / `event: delta` / `event: done` | `SSE_STREAM=PASS` | **PASS** |
| **20 并发 `/api/ask` 压测** | `pipeline_inits=1`，`error_rate < 0.5%`，`P95 < 2500ms` | **`wall_ms=734.6`，`p95_ms=685.1`，`pipeline_inits=1`，`error_rate=0.0%`** | **PASS** |
| **文档 API 级删除 GC** | 删除 `doc_A` 及其孤立实体，不误伤 `doc_B` | `API_DOCUMENT_GC=PASS {'deleted_chunks': 1, 'deleted_facts': 1, 'deleted_relations': 1, 'updated_relations': 0, 'deleted_orphan_entities': 1}` | **PASS** |

### 4.3 模块 4 & 模块 5 跨模块无回归验证
- **模块 4 真实 Neo4j 基准（[`tests/benchmark_module4_retrieval.py`](../../tests/benchmark_module4_retrieval.py)）**：
  - `LEGACY_BASELINE`: `recall_at_5=0.75, recall_at_10=0.75, mrr_at_10=0.6333, p95_ms=34.49, avg_ms=29.16`
  - `MODULE4_HIPPORAG2`: **`recall_at_5=1.0, recall_at_10=1.0, mrr_at_10=0.8917, p95_ms=105.22, avg_ms=6.33`**（`BENCHMARK_MODULE4=PASS`）
- **模块 5 真实 Neo4j 联调（[`tests/real_module5_neo4j_acceptance.py`](../../tests/real_module5_neo4j_acceptance.py)）**：
  - `SYNONYM_EDGE_WRITTEN=PASS count=1`
  - `CROSS_DOC_SYNONYM_RETRIEVAL=PASS hits=['chunk_b1', 'chunk_a1']`
  - `INTEGRITY_AUDIT= {'dangling_facts': 0, 'orphan_entities': 0, 'empty_evidence_relations': 0}`
  - `LIFECYCLE_GC_ISOLATION=PASS`、`SYNONYM_ROLLBACK=PASS` -> **`MODULE5_REAL_NEO4J=PASS`**
