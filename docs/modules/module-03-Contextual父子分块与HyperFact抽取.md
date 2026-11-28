# 模块 3 归档：Contextual 父子分块与 HyperFact/EDC 并发抽取

> **归档范围**：`src/extraction/models.py`、`src/extraction/chunker.py`、`src/extraction/boundary_defender.py`、`src/extraction/llm_extractor.py`、`src/pipeline/ingestion.py`、`src/storage/neo4j_client.py`、`src/storage/graph_builder.py`、`src/utils/pdf_ocr_extract.py`  
> **配套测试**：[test_module3_contracts.py](../../tests/test_module3_contracts.py)

---

## 1. 原项目设计与核心缺陷（破而后立的出发点）

### 1.1 原设计概况
原系统用字符比例粗略估算中文 token 数并按双换行切分大块；再用 AC 自动机直接往原文中插入 `【】` 括号包裹静态词典术语；最后让 LLM 抽取实体与二元关系 `(source, relation_type, target)` 并串行落盘。

### 1.2 存在的关键缺陷（对照主流文献诊断）
1. **“光秃秃”切大块，丢失主语与定量表格**：
   - 原 `SmartChunker` 既没有章节标题路径，也没有父子层级（Small-to-Big）与重叠上下文。脱离标题后的段落（如“*其有效孔隙度需 ≥ 12%*”）在检索时丢掉主语；超长无标点中文或超大表格还会突破上限或丢失表头。
   - 对照 **Anthropic Contextual Retrieval（2024）**：缺少上下文语境头的裸切块会导致高企的检索失败率；注入文档/章节上下文后可显著降低召回漏失。
2. **直接往原文插 `【】` + 静态白名单，既破坏偏移又污染词表**：
   - 往原文插入符号改变了字符偏移，使抽取出的证据无法精确锚定回原文；同时静态白名单覆盖不了工程动态复合词，若让 LLM 自动往白名单追加术语，还会引起噪声滚雪球。
3. **二元三元组撕碎多元工程条件**：
   - 对照 **HyperGraphRAG（2025）与 EMNLP 2024《EDC》**：把“*温度>120℃且含水饱和度<40%时，高阻细砂岩经核磁共振测井测得有效孔隙度≥12%属于Ⅰ类储层*”硬拆成二元边，阈值、工况和多实体协同关系会全部丢失；而把大段类型/关系限制硬塞给提示词却不做后置校验，极易出现主宾颠倒的脏边。
4. **串行抽取慢、PDF 句柄泄漏**：
   - `config.yaml` 中的 `max_concurrent: 4` 未生效，大文档纯串行等待；`pdf_ocr_extract.py` 异常时不关闭 PDF 句柄，导致 Windows 临时文件占用。

```mermaid
flowchart TB
    subgraph Before["改造前：裸切大块 + 插入污染 + 碎裂三元组"]
        T0["原始文档"] --> C0["正则估 token 裸切大块\n(无章节头/无子块/超限风险)"]
        C0 --> M0["AC 直接插 【】 改写原文\n(偏移破坏)"]
        M0 --> E0["串行抽二元边 (A, r, B)\n(丢条件/主宾倒置不拦)"]
    end
```

---

## 2. 当前项目改动与优化点

### 2.1 真实 Tokenizer + Contextual 父子分块 + 表格保护（`src/extraction/chunker.py`、`models.py`）
- **Rust Tokenizer 精确计数**：集成 `tokenizers.Tokenizer` 读取本地 `tokenizer.json` 并内存缓存（无模型文件时退回校准估算），结合句子切分与字符二分硬切，**严格保证任何分块（含无标点文本与超大表格）绝不突破 `target_tokens`**。
- **Contextual Header + 父子双层分块**：自动维护 Markdown `#/##/###` 标题栈，生成带 `[文档: ... | 章节: ...]` 的 `contextual_text` 与精确 `char_start..char_end`；`chunk_hierarchical()` 同步产出父块（完整语境与表格，用于生成与抽取）与带 overlap 的子块（用于模块 4 高精度向量/BM25 召回）。
- **超限 Markdown 表格表头续写**：当表格超过 `target_tokens` 时按行切分，自动在每个分片顶部复制表头和分隔线；极端单行超限时自动安全退化切分不超限。

### 2.2 Span 化可逆视图防御（`src/extraction/boundary_defender.py`）
- 主链路默认不再往原文插入 `【】`；需要术语提示时，通过 `find_spans()` + `render_view()`（支持 NFKC 全半角/大小写归一化与最长匹配优先）仅渲染临时视图，并提供 `restore_text()` 实现 **0 字符误差**双向还原。

### 2.3 HyperFact 多元事实 + EDC 后置规范化 + 并发抽取（`llm_extractor.py`、`ingestion.py`、`graph_builder.py`）
- **HyperFact 超边模型**：`Fact` 与 `Relation` 支持 `qualifiers` 工况/阈值字典；`Entity` 增加 `context_definition`（上下文定义，服务模块 5 抗一词多义）与 `canonical_type`。
- **代码层硬防线**：`_validate_and_canonicalize()` 执行 NFKC 归一化去重、关系端点闭包、严格白名单拦截（`allow_free_relations=False`）以及可选 `relation_schemas` 主宾类型校验；若旧模型只输出二元关系，自动合成 `Fact` 超边确保平滑兼容。
- **激活线程池并发与待审词池**：`IngestionPipeline` 根据 `extraction.max_concurrent` 启用 `ThreadPoolExecutor` 并发抽取（线程锁保护原子 checkpoint 落盘）；高频新术语写入 `candidate_terms.json` 待审池，绝不自动污染配置白名单。
- **超图与 OCR 增强**：`Neo4jClient` 增加 `Fact` 唯一约束与 `Chunk(parent_chunk_id)` 索引；`GraphBuilder` 写入 `:Fact`、`[:INVOLVES]`、`[:FROM_CHUNK]`、`[:CHILD_OF]`；`pdf_ocr_extract.py` 用 `finally: doc.close()` 彻底消除句柄泄漏并输出空页率统计。

```mermaid
flowchart TB
    subgraph After["改造后：Contextual 父子块 + HyperFact 超边 + 并发抽取"]
        T1["原始文档 / PDF"] --> C1["真实 Tokenizer 父子分块\n+ [文档|章节] 面包屑 + 表格续表头"]
        C1 -->|"父块 (并发线程池 max_concurrent)"| E1["HyperFact + EDC 抽取\n(:Fact 保留条件 + :Entity 语境定义)"]
        E1 --> V1["硬校验闭环:\n端点闭包 + 白名单 + 主宾类型 Schema"]
        V1 --> G1[("Neo4j 超图写入:\n:Chunk(父/子) + :Fact + :Entity")]
        E1 --> P1["candidate_terms.json\n(人工待审词池, 零词表污染)"]
    end
```

---

## 3. 生动案例：改造前后的真实对比

> **场景故事**：某份测井规范在“## 3.2 砂岩孔隙度标准”章节下写着：“*温度大于 120℃ 且含水饱和度小于 40% 时，细砂岩经核磁共振测井测得有效孔隙度 ≥ 12%，属于Ⅰ类有效储层。*”紧接着还有一张 30 行的储层分级 Markdown 大表。

- **改造前（信息蒸发现场）**：
  1. 文本按块切完后丢掉了“3.2 砂岩孔隙度标准”的上下文，且 30 行大表被硬截断，后半张表没有表头，LLM 根本不知道第 25 行的数字属于哪一列；
  2. 抽取模型被逼着只输出二元边：`(细砂岩, 属于, Ⅰ类有效储层)`——**温度 >120℃、含水饱和度 <40%、有效孔隙度 ≥12%、核磁共振测井** 这 4 个最核心的工程定量前提全部蒸发！遇到倒装句还可能抽出 `(孔隙度, 属于, 细砂岩)` 这种主宾倒置的错边；
  3. 50 个切片纯串行抽取，等得人心焦；OCR 报错退出还会把 PDF 文件死死锁在 Windows 磁盘上删不掉。
- **改造后（精准保真现场）**：
  1. 分块器自动给每个子块和父块挂上 `[文档: 测井规范.md | 章节: 3.2 砂岩孔隙度标准]` 面包屑，大表按行拆分并在每一片顶部自动复制 `| 岩性 | 孔隙度 | 结论 |` 表头，**所有分片严格不超过 token 上限**；
  2. 抽取出的 `:Fact` 节点完整保留了整句陈述与 `qualifiers: {"温度": ">120℃", "含水饱和度": "<40%", "孔隙度": ">=12%"}`，同时连向 `[细砂岩, 核磁共振测井, 有效孔隙度, Ⅰ类有效储层]` 4 个实体；违反主宾类型约束的错边在入库前当场被代码拦截；
  3. 多线程并发抽取同时推进并安全落盘断点，高频新词进入 `candidate_terms.json` 静候审核，OCR 无论成功或超时都会在 `finally` 中安全释放 PDF 句柄。

---

## 4. 实现效果与验收结论

- **编译与全量单元测试**：
  - `.\.venv\Scripts\python.exe -m compileall -q src main.py tests`：**通过**
  - `.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v`：**59 个测试全部通过（OK，耗时 31.718s）**
- **模块 3 新增专项验证**（[test_module3_contracts.py](../../tests/test_module3_contracts.py)）：
  - **真实 Tokenizer 与零超限**：无标点超长中文与超限 Markdown 表格切分均严格 `<= target_tokens`，大表每片自动保留表头；
  - **父子分块与偏移精确对齐**：`doc[char_start:char_end] == chunk.text` 100% 成立，正确注入 `section_path` 与 `contextual_text`；
  - **Span 双向还原**：NFKC 全半角 + 最长匹配视图渲染后可 **0 字符误差** 还原原文；
  - **HyperFact + EDC 校验**：验证多元事实 `qualifiers` 保留、`allow_free_relations=False` 硬拦截、`relation_schemas` 主宾类型约束、旧格式自动合成 `Fact` 与待审词池生成；
  - **并发抽取与超图 Cypher**：验证 `max_concurrent=3` 真实多线程并发执行且安全生成 `:Fact`、`[:FROM_CHUNK]`、`[:INVOLVES]`、`[:CHILD_OF]` 语句；
  - **OCR 句柄与质量统计**：验证超时异常时 `doc.close()` 必然执行，并在 `output.json` 准确记录 `empty_pages` 与 `empty_page_rate`。
