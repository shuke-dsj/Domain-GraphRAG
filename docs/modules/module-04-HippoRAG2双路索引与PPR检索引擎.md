# 模块 4 归档：HippoRAG 2 双路索引、识别记忆与本地 PPR 检索引擎

> **归档范围**：`src/retrieval/bm25.py`、`src/retrieval/ppr_engine.py`、`src/retrieval/hybrid_search.py`、`src/retrieval/reranker.py`、`src/storage/vector_index.py`、`src/pipeline/query.py`、`src/pipeline/conversation.py`、`src/pipeline/ingestion.py`  
> **配套验证**：[test_module4_contracts.py](../../tests/test_module4_contracts.py)、[benchmark_module4_retrieval.py](../../tests/benchmark_module4_retrieval.py)

---

## 1. 原项目设计与核心缺陷（为什么旧检索必然退化）

### 1.1 原设计概况
原系统采用“实体向量找 Top-5 → 固定 2-hop 图遍历（`LIMIT 30`）→ 仅用三元组字符串重排 → 读路径 `_ensure_embeddings()` 写库 → 句级正则一刀切引用校验”的初代链路。

### 1.2 存在的关键缺陷（结合真实基准实证）
1. **单腿走路，丢表格、丢数值、丢中文词**：
   - 完全没有 Chunk 级向量检索和 BM25 词法索引；关键词回退用 `query.split()[0]` 做 `CONTAINS`，对无空格中文等于拿整句去匹配实体名，几乎 0 命中。在下面的 **20 题真实 Neo4j 基准**中，旧架构 Recall@10 仅 **0.75**（涉及 `35MPa`、`API-16A`、表格数值、缩写跨块题大量漏召）。
2. **2-hop 盲目扩散是噪声放大器**：
   - 高频节点（如“测井”“砂岩”）挂几十上百条边，`LIMIT 30` 随机截断极易把真正答案挤掉；同时跨越同义节点（如 `NMR` ↔ `核磁共振测井`）的 3 跳因果链完全够不到。
3. **多轮对话 `str.replace` 经典误伤**：
   - 上轮实体是“砂岩”，下轮问“**其它**岩石**应该**怎么判断？”会被暴力改写为“**砂岩他**岩石**应砂岩**怎么判断？”。
4. **读路径偷偷写库 + 引用校验误杀好答案**：
   - `QueryPipeline.ask()` 每次都触发 `_ensure_embeddings()` 扫描写库；`Reranker` 只拿干瘪三元组打分不看原文；句号切分强制每句带 `[chunk_id]` 经常把段尾统一标注的优质答案误杀为 `citation_missing`。

```mermaid
flowchart TB
    subgraph Before["改造前：单腿实体图 + 暴力替换 + 读路径写库"]
        Q0["问题: 其它岩石的35MPa标准？"] -->|"str.replace 误改"| B0["砂岩他岩石的35MPa标准？"]
        B0 -->|"读路径触发写库"| E0["_ensure_embeddings()"]
        E0 -->|"只查实体向量"| G0["固定 2-hop LIMIT 30\n(漏表格/漏数值/跨词断链)"]
        G0 -->|"只排三元组字符串"| R0["句级正则一刀切拒答"]
    end
```

---

## 2. 当前项目改动与优化点（HippoRAG 2 + Contextual 双路范式）

### 2.1 中英混合工程 BM25 + 三层向量化（`bm25.py`、`vector_index.py`）
- 新增 `BM25Index` 与 `tokenize_mixed_zh_en()`：完整保留 `35mpa`、`api-16a`、`nmr`、`12%` 等技术代号与数值，并对中文抽取 2-gram + 单字词元。
- `VectorIndexManager` 扩展至 **Entity + Contextual Chunk + Fact** 三层向量化，支持原生索引优先 + 图内精确余弦回退，并在 `IngestionPipeline` 入库期完成全部计算。

### 2.2 识别记忆过滤 + 本地稀疏矩阵 PPR（`ppr_engine.py`、`hybrid_search.py`）
- **双路 RRF 召回**：`Chunk(Dense + BM25)` 与 `Fact(Dense + BM25)` 分别通过 RRF 融合。
- **识别记忆门禁（`RecognitionMemoryFilter`）**：对召回的 Fact 种子做相对+绝对双阈值过滤（优先 Reranker / 可选轻量 LLM），剔除伪相关噪声，避免误导图扩散。
- **毫秒级稀疏 PPR（`PersonalizedPageRankEngine`）**：使用 `scipy.sparse.csr_matrix` 加载图内 `INVOLVES`、`FROM_CHUNK`、`APPEARS_IN`、`RELATES`、`SYNONYM_OF`、`CHILD_OF` 拓扑，按出度归一化构建转移矩阵（天然抑制 50 边以上枢纽节点的噪声），通过幂迭代在 **<15ms** 内完成多跳信号传播并按 Small-to-Big 策略回填完整父 Chunk。

### 2.3 联合重排、读路径净化与安全多轮改写（`reranker.py`、`conversation.py`、`query.py`）
- `Reranker` 将 `path_text` 与 `evidence_text` 原文联合输入 Cross-Encoder，并显式暴露 `last_degraded` 降级状态。
- `ConversationManager.resolve_pronouns()` 引入复合词保护（`其它`/`应该`/`其中` 等绝不误拆）与词边界正则，并新增 `rewrite_query()`（轻量 LLM 改写 + Local/Global 意图识别 + 异常自动回退）。
- `QueryPipeline.ask()` **100% 只读**（彻底移除 `_ensure_embeddings()` 写操作），升级为**段落级宽容引用校验**（段尾合法 `[chunk_id]` 自动覆盖同段前导铺垫句，同时 100% 拦截编造 ID 与无引用段落）。

```mermaid
flowchart TB
    subgraph After["改造后：HippoRAG 2 双路召回 + 识别记忆 + 本地 PPR"]
        Q1["多轮问题"] -->|"复合词保护 / LLM 改写 + 意图路由"| R1["路1: Contextual Chunk\n(Dense + 中英 BM25 -> RRF)"]
        Q1 --> R2["路2: HyperFact 原子事实\n(Dense + 中英 BM25 -> RRF)"]
        R2 -->|"识别记忆过滤去噪"| PPR["本地稀疏矩阵 PPR (<15ms)\n跨 INVOLVES + SYNONYM_OF + FROM_CHUNK"]
        R1 & PPR --> Parent["Small-to-Big 汇聚父块\n+ 中文联合 Reranker 精排"]
        Parent --> Ans["严格只读生成 + 段落级防编造引用校验"]
    end
```

---

## 3. 生动案例：改造前后的真实对比

> **场景故事**：工程师在多轮对话里先问了“砂岩”，接着追问：“**其它**测井方法里，能用来验证 **Ⅰ类有效储层** 所需 **孔隙度** 的 **NMR** 技术，用什么谱来反演？”

- **改造前（连续翻车）**：
  1. 多轮指代把“其它”粗暴替换成“砂岩他”；
  2. 图谱里文档 A 写的是“核磁共振测井测量有效孔隙度”，文档 B 写的是“NMR 使用 T2 谱”，没有物理合并就是两座孤岛；
  3. 问题既要跨 `有效孔隙度 ← 核磁共振测井 ←(SYNONYM_OF)→ NMR → T2谱` 3 跳，又要精准匹配英文缩写 `NMR`——旧架构在第一步就漏召回，直接给出“未找到相关知识”。
- **改造后（精准闭环）**：
  1. `ConversationManager` 保护“其它”不被误拆，完整保留问题意图；
  2. BM25 秒级命中 `NMR` 与 `T2谱` 相关 Fact/Chunk，向量同时召回 `核磁共振测井`；
  3. `RecognitionMemoryFilter` 剔除无关噪音 Fact 后，`PersonalizedPageRankEngine` 沿着 `Fact → Entity(NMR) → [:SYNONYM_OF] → Entity(核磁共振测井) → Fact → Chunk` 稳稳把两篇互为因果的父块同时推到 Top-2，回答条理清晰且引用 100% 可验证。

---

## 4. 金标准验收与真实对比基准结果

### 4.1 全量单元测试（L1/L2）
- `.\.venv\Scripts\python.exe -m compileall -q src main.py tests`：**通过**
- `.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v`：**66 个测试全部通过（OK，耗时 38.539s）**
- [test_module4_contracts.py](../../tests/test_module4_contracts.py) 实证覆盖：3 跳 + 同义边 + 50 条枢纽噪音边 PPR Top-1 命中（<50ms）、识别记忆去噪、一词多义“饱和度”隔离、`35MPa`/`API-13B` 混合 BM25 命中、QueryPipeline 严格只读与段落引用防编造、`其它`/`应该` 防误改与 LLM 改写回退。

### 4.2 真实 Neo4j 5.26 + 真实本地模型 20 题金标准评测（L3）
运行脚本：[benchmark_module4_retrieval.py](../../tests/benchmark_module4_retrieval.py)（本机 Neo4j 5.26 + `paraphrase-multilingual-MiniLM-L12-v2`，12 个测井工程父块，20 道覆盖单跳/表格数值/缩写同义/多跳推理/一词多义题，**0 Neo4j 告警**）：

| 评测架构 | Recall@5 | Recall@10 | MRR@10 | 平均延迟 | P95 延迟 | 结论 |
|---|---|---|---|---|---|---|
| **旧架构基线**（实体向量 + 2-hop 图遍历） | 0.7500 | 0.7500 | 0.6333 | 48.65 ms | 61.81 ms | 未达门槛（漏表格/缩写/多跳） |
| **模块 4 新架构**（HippoRAG 2 + BM25 + PPR） | **1.0000 (+0.25)** | **1.0000 (+0.25)** | **0.8583 (+0.225)** | 143.43 ms | 345.53 ms | **超额达标（`BENCHMARK_MODULE4=PASS`）** |
