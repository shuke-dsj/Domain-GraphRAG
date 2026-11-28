# 模块 5 归档：非破坏性 `[:SYNONYM_OF]` 同义边、语境抗歧义与文档生命周期 GC

> **归档范围**：`src/resolution/coarse_clustering.py`、`src/resolution/llm_disambiguator.py`、`src/resolution/synonym_engine.py`、`src/storage/lifecycle.py`、`src/storage/graph_builder.py`、`src/pipeline/ingestion.py`、`domain_config/petroleum.yaml`  
> **配套验证**：[test_module5_contracts.py](../../tests/test_module5_contracts.py)、[real_module5_neo4j_acceptance.py](../../tests/real_module5_neo4j_acceptance.py)

---

## 1. 原项目设计与核心缺陷

### 1.1 原设计概况
原系统在入库后先用 `unique = {e['name']: e for e in entities}` 对单文档实体字典去重，再调用 `CoarseClusterer` 对全图跑 $O(N^2)$ 向量相似度聚类、`FrequencyAnalyzer` 正则子串计数和 `LLMDisambiguator` 三分类给出消歧建议，而物理合并接口 `merge_aliases()` 已直接报错禁用，且没有任何文档删除或版本替换 GC 能力。

### 1.2 存在的关键缺陷（为什么必须破而后立）
1. **一词多义还没进消歧就被覆盖销毁**：
   - `unique = {e['name']: e}` 直接按名字覆盖实体，含油“饱和度”与含水“饱和度”同文档共存时直接丢失后者；
2. **只做单文档聚类，跨文档缩写永远孤岛**：
   - 文档 A 写“核磁共振测井”，文档 B 写“NMR”，分两次入库在图上永久断链；小模型对中英缩写向量相似度低，纯靠向量聚类必漏召；
3. **未按类型隔离 & 顺序敏感 & 缺少 `abstain`**：
   - `孔隙度(参数)` 与 `孔隙度测井(方法)` 混进同簇；不同输入顺序导致不同分簇；LLM 把握不足时无 `abstain` 退路；
4. **物理合并不可逆且阻碍文档更新**：
   - 一旦物理合并节点，删旧版文档（V1→V2）时无法分辨哪些边属于旧版、哪些属于其他活跃文档，必然留下“幽灵知识”或误删共享知识。

```mermaid
flowchart TB
    subgraph Before["改造前：字典暴力去重 + 物理合并死胡同"]
        E1["含油饱和度 / 含水饱和度"] -->|"dict[name] 覆盖"| Loss["一词多义直接消失!"]
        A1["文档A: 核磁共振测井"] & B1["文档B: NMR"] -->|"只看单文档不查存量"| Iso["跨文档孤岛, 检索断链"]
        V1["旧文档 V1 需要更新/删除"] -->|"无 document_id 溯源与 GC"| Ghost["幽灵边/孤立节点残留"]
    end
```

---

## 2. 当前项目改动与优化点

### 2.1 类型隔离聚类 + 4 分类 `abstain` 精判（`coarse_clustering.py`、`llm_disambiguator.py`）
- `CoarseClusterer` 默认按 `canonical_type / type` 严格分桶并按 `(name, entity_id)` 排序，彻底消除**跨类型混聚**与**顺序敏感性**；`find_candidates()` 改为单次批量编码。
- `LLMDisambiguator` 升级为 `same_entity / is_a / distinct / abstain` 四分类，新增 `decide_pair()` 接收上下文定义、原文依据与邻域，置信度低于阈值或异常时自动保守 `abstain`。

### 2.2 非破坏性三路同义边引擎与一词多义检测（`synonym_engine.py`、`petroleum.yaml`）
- **严禁物理删并节点**：通过 `SynonymEdgeEngine` 在同类型实体间写入可逆加权边 `[:SYNONYM_OF {weight, method, confidence, run_id}]`（并在 `petroleum.yaml` 预置 `NMR/GR/ESP/BOP/SP/AC` 缩写词典）。
- **三路增量候选召回**：
  1. **规则缩写/别名词典**（`method="dict"`，`0.98` 高权直连，0 LLM 成本）；
  2. **同类型定义向量高阈值**（`>= 0.88` 且排除中文前缀定语上下位陷阱如 `砂岩/细砂岩`）；
  3. **灰区/词法候选交由 LLM 精判或进入 `resolution_review_queue.json`（`abstain`）**。
- **一词多义预警（`detect_polysemy_conflicts`）**：同名实体在不同语境定义余弦 `< 0.45` 时生成 `polysemy_alerts.json`，保持语境独立不覆盖；支持 `rollback_run(run_id)` 按批次撤回同义边。

### 2.3 文档 V1→V2 原子生命周期与零残留 GC（`lifecycle.py`、`graph_builder.py`）
- `GraphBuilder` 为 `:Fact` 持久化 `document_id`。
- `DocumentLifecycleManager.delete_document()` 在**单个 Neo4j 写事务**中原子完成：删目标文档 `:Fact` → 剥离 `RELATES.chunk_ids` 并删空边（保留共享边）→ 删目标 `:Chunk` → **GC 清理无任何活跃文档/事实引用的孤立 `:Entity`**（保留跨文档共享实体）；提供 `replace_document()`（V1→V2 替换）与 `audit_graph_integrity()`（图谱 0 悬空/孤立巡检）。

```mermaid
flowchart TB
    subgraph After["改造后：非破坏性 [:SYNONYM_OF] + 原子文档 GC"]
        DA["文档A: 核磁共振测井 + 砂岩(共享)"] & DB["文档B: NMR + 砂岩(共享)"] -->|"三路同义引擎 (词典+词法+定义向量)"| Syn["写入可逆 [:SYNONYM_OF] 边\n(原节点完整保留, PPR 跨文档召回)"]
        Del["删除/更新 文档A"] -->|"单事务原子 GC"| Clean["清文档A专属Chunk/Fact/边/孤立实体\n保留文档B与共享实体砂岩 (0幽灵边)"]
    end
```

---

## 3. 生动案例：改造前后的真实对比

> **场景故事**：企业知识库第 1 周入库了老文档《Doc A：测井方法规范》（使用全称“核磁共振测井”并提及共享岩石“砂岩”）；第 2 周入库《Doc B：现场施工参数》（通篇使用英文缩写“NMR”，同样提及“砂岩”）；第 3 周因为 Doc A 废止，管理员需要彻底下线 Doc A。

- **改造前（进退两难）**：
  - 查“NMR 砂岩孔隙度”时，完全召回不到 Doc A 里的核心原理；如果把 `NMR` 和 `核磁共振测井` 强行物理合并为一个节点，第 3 周废止 Doc A 时根本分不清哪些属性、哪些边该留还是该删，要么删坏 Doc B，要么留下一堆幽灵废话。
- **改造后（收放自如）**：
  1. Doc B 入库时，`SynonymEdgeEngine` 自动在 `NMR` 和 `核磁共振测井` 之间挂上一条可逆的 `[:SYNONYM_OF]` 边，两个节点各保各的上下文；
  2. 在真实 Neo4j 中调用模块 4 PPR 检索 `"NMR 测井 T2谱 孔隙度"`，**一次性把 `chunk_b1` 和 `chunk_a1` 双双召回**；
  3. 管理员执行 `delete_document("doc_A")` 后，Doc A 独有的 `核磁共振测井` 节点与 Fact 被毫秒级彻底回收，而共享的 `砂岩` 与 Doc B 的 `NMR` 丝毫无损，图谱完整性巡检 `dangling_facts=0, orphan_entities=0, empty_evidence_relations=0`。

---

## 4. 验收结果与量化指标

### 4.1 30 对标注集与全量单元测试（L1/L2）
- `.\.venv\Scripts\python.exe -m compileall -q src main.py tests`：**通过**
- `.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v`：**70 个测试全部通过（OK，耗时 28.730s）**
- [test_module5_contracts.py](../../tests/test_module5_contracts.py) **30 对金标准集**（15 对真同义 + 15 对强干扰跨类型/上下位/兄弟负样本）：
  - **Precision ≥ 0.95**、**Recall ≥ 0.92**、**跨类型误连数 = 0**、**链式误连数 = 0**；
  - 聚类顺序无关性 100%，同名“饱和度”一词多义告警触发正常，低置信对保守 `abstain`。

### 4.2 真实 Neo4j 5.26 + 真实本地模型端到端联调（L2/L3，0 告警）
运行脚本：[real_module5_neo4j_acceptance.py](../../tests/real_module5_neo4j_acceptance.py)
- `SYNONYM_EDGE_WRITTEN=PASS count=1`（自动建立 `NMR <-> 核磁共振测井` 同义边）
- `CROSS_DOC_SYNONYM_RETRIEVAL=PASS hits=['chunk_b1', 'chunk_a1']`（HippoRAG 2 PPR 跨文档同时召回）
- `GC_REPORT= {'deleted_chunks': 1, 'deleted_facts': 1, 'deleted_relations': 1, 'updated_relations': 0, 'deleted_orphan_entities': 1}`
- `INTEGRITY_AUDIT= {'dangling_facts': 0, 'orphan_entities': 0, 'empty_evidence_relations': 0}`
- `LIFECYCLE_GC_ISOLATION=PASS`、`SYNONYM_ROLLBACK=PASS`、`MODULE5_REAL_NEO4J=PASS`
