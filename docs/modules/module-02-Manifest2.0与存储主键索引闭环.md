# 模块 2 归档：Run Manifest 2.0、全链路 `entity_id` 主键与向量索引闭环

> **归档范围**：`src/pipeline/ingestion.py`、`src/pipeline/query.py`、`src/storage/neo4j_client.py`、`src/storage/graph_builder.py`、`src/storage/vector_index.py`、`src/errors.py`  
> **配套测试**：[test_module2_contracts.py](../../tests/test_module2_contracts.py)、[neo4j_real_acceptance.py](../../tests/neo4j_real_acceptance.py)

---

## 1. 原项目设计与核心缺陷

### 1.1 原设计概况
原系统的入库流程将分块结果与抽取进度保存在 `extracted/documents/<doc_id>/state.json`，入库阶段建图时通过 `GraphBuilder` 写入 Neo4j，再由 `VectorIndexManager` 为实体计算向量并建立默认名为 `entity_description_vector` 的索引。

### 1.2 存在的关键缺陷（为什么必须改）

1. **`manifest.json` 形同虚设，断点续跑会“混编脏数据”**：
   - 原 `IngestionPipeline` 仅在最开始写了一次初始 `manifest.json`，入库完成或失败后**从不回写终态**；二次续跑只校验 `text_hash`，根本不校验 `config_hash`、`embedding_model`、`domain_config`、`skip_resolution` 是否改变。
   - 异常发生时一律硬编码写入 `ErrorCode.INTERNAL_ERROR`，丢失真实故障原因（如限流、超时）。
2. **身份证与名字混用（“双主键分裂”）**：
   - 原 `Neo4jClient.init_schema()` 同时创建了 `(e.name, e.graph)` 和 `(e.entity_id, e.graph)` 两个唯一约束，且建边（`APPEARS_IN`、`RELATES`）与更新向量（`embed_and_update_entities`）全都在用 `e.name` 匹配！
   - 只要同一份文档出现同名但不同类型的两个实体（例如概念里的“砂岩”和地层分类里的“砂岩”），建图立刻触发唯一约束报错或互相覆盖。
3. **向量索引“单房间混住”与查询维度漏检**：
   - 所有模型共用一个 `entity_description_vector` 索引名，切换新维度 Embedding 模型容易发生维度冲突；查询门禁（Step 0）只检查了索引是否 `ONLINE`，未校验当前配置模型的维度与在线索引维度是否一致。
4. **Neo4j 缺少并发死锁瞬态重试**：
   - 多步写入遇瞬态锁冲突（`TransientError`）直接崩溃，缺少连接池边界配置与事务超时保护。

```mermaid
flowchart TB
    subgraph Before["改造前：配置漂移续跑 + 姓名撞车"]
        M1["上次用模型 A 抽到一半中断"] -->|"改用模型 B / 改了配置续跑"| M2["不校验 Manifest 直接接着跑 -> 脏数据混合"]
        N1["Entity: 砂岩 (岩石)"] & N2["Entity: 砂岩 (储层类型)"] -->|"唯一约束 (name, graph)"| Boom["主键撞车 / 覆盖属性!"]
        Q1["Query Step 0"] -->|"只查 state == ONLINE"| DimFail["768维模型查384维索引 -> 检索崩溃"]
    end
```

---

## 2. 当前项目改动与优化点

### 2.1 Manifest 2.0 全生命周期状态机与续跑阻断（`src/pipeline/ingestion.py`）
- **全阶段同步落盘**：`prepared → extracting → building → embedding → resolution_review → publishing → published / failed` 每一阶段迁移都以 `tmp + fsync + os.replace` 原子同步更新 `state.json` 与 `manifest.json`，并记录 `stage_timestamps` 与最终 `outputs_checksum`。
- **契约指纹强制比对**：断点续跑时自动核对 `input_fingerprint`、`config_hash`、`domain_config_hash`、`prompt_version`、`embedding_model`、`skip_resolution`——**任一变更立刻抛出 `ConflictVersionError`（`CONFLICT_VERSION_MISMATCH`）阻断旧进度复用**。
- **结构化错误码透传**：捕获 `GraphRAGError` 时忠实记录真实 `error_code`（如 `LLM_RATE_LIMIT`），告别全盘 `INTERNAL_ERROR`。

### 2.2 全链路 `entity_id` 主键统一（`neo4j_client.py`、`graph_builder.py`）
- **解除姓名紧箍咒**：`Neo4jClient.init_schema()` 自动执行 `DROP CONSTRAINT entity_name_graph IF EXISTS`，仅保留 `(e.entity_id, e.graph)` 与 `(c.chunk_id, c.graph)` 唯一约束，同时保留 `e.name` 普通索引保障按名检索速度。
- **全链路 ID 锚定**：`GraphBuilder.write_document()` 抽出独立纯函数 `make_entity_id(type, name)`，在建实体节点、`APPEARS_IN` 关系、`RELATES` 关系以及 `VectorIndexManager.embed_and_update_entities()` 写回向量时，全部通过 `entity_id` 精准定位。
- **事务超时与瞬态重试**：`Neo4jClient` 集成连接池参数、`unit_of_work(timeout=...)` 事务超时以及针对 `TransientError` 的指数退避重试。

### 2.3 向量索引版本隔离与查询维度门禁（`vector_index.py`、`query.py`）
- 新增 `VectorIndexManager.build_versioned_index_name(model_name, dim)`，支持按模型名称和维度自动隔离物理索引名（如 `entity_vec_paraphrase_multilingual_minilm_l12_v2_384`）。
- 写入向量前严格检测 `NaN`/`Inf` 与维度匹配，节点同步记录 `e.embedding_dim`，模型或维度变化时自动重算。
- `QueryPipeline.ask()` Step 0 补齐维度一致性校验，在线索引与配置模型维度不符时立即返回 `INDEX_DIMENSION_MISMATCH`，不调用 LLM。

```mermaid
flowchart TB
    subgraph After["改造后：指纹门禁 + 身份证主键 + 维度隔离"]
        R1["续跑检查 manifest.json"] -->|"配置/模型/领域词表变更"| Blk["CONFLICT_VERSION_MISMATCH 阻断"]
        R1 -->|"契约一致"| Resume["原子恢复并写入终态与 checksum"]
        E1["砂岩 (岩石) -> entity_id_A"] & E2["砂岩 (储层类型) -> entity_id_B"] -->|"按 entity_id 建边与写向量"| Coexist["同名跨类型和平共存"]
        Q2["Query Step 0"] -->|"ONLINE + 维度一致校验"| SafeQ["不匹配直接拦截 INDEX_DIMENSION_MISMATCH"]
    end
```

---

## 3. 生动案例：改造前后的真实对比

> **场景故事**：石油工程文档中同时出现了两个“砂岩”——一个是岩性分类 `砂岩 (type=岩石)`，另一个是储层分类 `砂岩 (type=储层类型)`。同时工程师在入库到第 3 个切片断电后，顺手把 `config.yaml` 里的 `embedding` 模型从 384 维换成了 768 维模型，想直接接着跑完剩下的切片。

- **改造前（车祸现场）**：
  1. 建图时系统用 `{name: "砂岩"}` 唯一键，第二个“砂岩”直接把第一个“砂岩”的类型和描述覆盖掉，关系边也全部乱连到同一个节点上；
  2. 断点续跑不检查模型变更，前 2 个切片的实体带着 384 维特征、后半段准备写 768 维特征，最后在建索引或查询时全部炸裂，且 `manifest.json` 仍停留在过时的 `prepared/pending` 状态。
- **改造后（井然有序）**：
  1. 两个“砂岩”分别生成独立的 32 位身份证 `entity_id`（基于 `type + name` 哈希），在图谱里和平共存、各自连向正确的文本块和关系；
  2. 断点续跑当场拦截并报错：`[CONFLICT_VERSION_MISMATCH] Manifest 契约指纹变更，阻断旧进度续跑: ['embedding_model']`，强制先切换隔离版本或重新入库，彻底杜绝半新半旧的脏图谱；
  3. 即使在 `extracting / building / embedding / publishing` 任意阶段遭遇进程被强杀（`kill`），再次续跑后的最终图谱 `outputs_checksum` 与一口气跑完的基线 **100% 字节级一致**。

---

## 4. 实现效果与验收结论

- **单元测试与契约验收**：`.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v`
  - **52 个测试全部通过（OK，耗时 24.931s）**，`compileall` 编译通过。
  - 新增 [test_module2_contracts.py](../../tests/test_module2_contracts.py) 覆盖：
    - Manifest 2.0 终态、时间戳、`outputs_checksum` 及 4 类变更（`embedding_model` / `config_hash` / `skip_resolution` / `domain_config`）续跑阻断；
    - 故障注入 `LLMError(LLM_RATE_LIMIT)` 真实透传到 `manifest.json`；
    - **全 4 阶段（含 `extracting`）随机 20 次中断恢复**：20/20 次恢复后的 `outputs_checksum` 与完整基线 100% 一致；
    - 同名跨类型实体独立 `entity_id` 写入与 `DROP CONSTRAINT entity_name_graph IF EXISTS` 验证；
    - `TransientError` 事务重试、版本化向量索引命名、NaN 向量拒写与 Query Step 0 维度门禁。
- **真实 Neo4j 数据库验收**：运行 `.\.venv\Scripts\python.exe tests\neo4j_real_acceptance.py`（针对本机 Neo4j 5.26.34）：
  - `TRANSACTION_ROLLBACK=PASS`
  - `VECTOR_INDEX_ONLINE=PASS state=ONLINE`
  - `VECTOR_INDEX_DIMENSION=384`
  - `VECTOR_INDEX_DIMENSION_MISMATCH=PASS`
