# GraphRAG-Neo4j 全链路架构与资深工程技术手册

> **读者定位**：资深 RAG / 检索架构工程师、知识图谱后端工程师、技术评审专家  
> **文档范围**：覆盖一份工程技术文档从 **PDF 版面识别 → Contextual 父子分块 → AC 自动机边界防御与 HyperFact/EDC 抽取 → 非破坏性同义消歧与超图入库 → 多轮改写与门禁 → HippoRAG 2 多路混合召回与局部稀疏 PPR → 中文 Cross-Encoder CPU 微批重排 → 上下文重组、真流式 SSE 与忠实度拦截** 的全链路实现细节、关键参数依据与架构级技术追问。  
> **基准代码与实测版本**：2026-11-27 部门级 Gate B 验收定稿（本地 Neo4j Community 5.26 + CPU `paraphrase-multilingual-MiniLM-L12-v2` + CPU INT8 `BAAI/bge-reranker-base` + `tesseract.exe v5.5.3`）

---

## 第 1 章：总体架构与设计范式

### 1.1 为什么纯向量 RAG 在工业/测井技术文档上会系统性失效？

在测井分析、油藏工程与设备规范类非结构化文档中，纯 Dense Embedding + 固定长度滑窗切片的经典 Naive RAG 存在四类结构性短板：

1. **表格与定量阈值切碎**：工程判定准则往往集中在跨行表格与前置条件句中（如“温度 > 120℃ 且矿化度正常时，细砂岩有效孔隙度 ≥ 12% 且渗透率 ≥ 1.0 mD 判定为Ⅰ类有效储层”）。固定 token 切分会剥离表头与前序工况条件，导致检索结果只剩孤立数字。
2. **缩写与专业术语语义割裂**：工程现场同时混用中文全称与英文缩写（`核磁共振测井` vs `NMR`、`自然伽马测井` vs `GR`、`潜油电泵` vs `ESP`、`防喷器` vs `BOP`）。多语言通用句向量模型对未见缩写与中文长全称的跨文档向量距离往往不集中，且传统实体消歧采用“物理合并节点”会在误判时永久污染图谱。
3. **多跳因果与跨段推理断裂**：单块只写“NMR 通过 T2 谱反演有效孔隙度”，另一块才写“有效孔隙度 ≥ 12% 判定为Ⅰ类有效储层”。纯向量 Top-K 难以跨越多个物理隔离段落聚合证据链。
4. **一词多义与同名异类串台**：同一个词在不同段落可能是不同实体类型（如`岩石`与`储层类型`、油层/水层中的不同饱和度口径），缺乏上下文隔离与实体主键约束会导致检索答案张冠李戴。

### 1.2 系统六层总体架构与读写隔离原则

本系统采用 **“离线结构化超图入库 + 在线只读 HippoRAG 2 混合检索 + 双阶段后置核验”** 的双通道隔离架构，**严禁在任何在线查询路径执行写库或向量回填副作用**（已在 [query.py](../src/pipeline/query.py) 中通过 `_ensure_embeddings()` 废弃与只读断言强约束）。

```mermaid
flowchart TD
    subgraph Offline["离线入库链路 IngestionPipeline (写入隔离与断点可恢复)"]
        PDF["PDF/Markdown/HTML/TXT 输入"] --> OCR["PDF OCR 与版面表格重建\npdf_ocr_extract.py"]
        OCR --> Chunk["Contextual 父子分块与表头续写\nSmartChunker"]
        Chunk --> AC["AC 自动机术语边界防御\nBoundaryDefender"]
        AC --> Extract["HyperFact + EDC Schema 抽取\nSchemaConstrainedExtractor"]
        Extract --> Disambig["非破坏性同义边与多义告警\nSynonymEdgeEngine"]
        Disambig --> NeoWrite["Neo4j 超图写入与版本化向量索引\nGraphBuilder + VectorIndexManager"]
        NeoWrite --> Lifecycle["V1->V2 原子切换与 GC\nDocumentLifecycleManager"]
    end

    subgraph Online["在线问答链路 QueryPipeline (严格只读与低延迟)"]
        UserQ["用户多轮提问\nWeb /api/ask/stream 或 CLI"] --> Gate0["Step 0 前置门禁\n3索引 ONLINE + 维度一致检查"]
        UserQ --> Conv["指代消解与 LLM Query 改写\nConversationManager + local/global 路由"]
        Gate0 --> Recall["HippoRAG 2 多路粗召回\nDense + 中英BM25 + RRF"]
        Conv --> Recall
        Recall --> RecMem["识别记忆过滤与局部稀疏 PPR\nscipy.sparse csr_matrix"]
        RecMem --> S2B["Small-to-Big 父块回填\n精确映射 parent_chunk_id"]
        S2B --> Rerank["中文 Cross-Encoder 微批精排\nbge-reranker-base INT8 + 阈值拒答"]
        Rerank --> Gen["Prompt 上下文重组与真流式 SSE\nDeepSeekAdapter.stream_answer"]
        Gen --> Guard["引用校验与忠实度双门禁\n_verify_citations + _verify_faithfulness"]
    end

    NeoWrite -. "只读图谱与向量索引" .-> Gate0
    NeoWrite -. "bump_graph_version 事件驱动缓存失效" .-> Recall
```

### 1.3 核心默认生效配置（[config.yaml](../config.yaml) & [petroleum.yaml](../domain_config/petroleum.yaml)）

| 分层 | 配置项 | 当前默认值 | 工程设计依据 |
| --- | --- | --- | --- |
| 模型层 | `embedding.model_name` | `models/paraphrase-multilingual-MiniLM-L12-v2` (384 维) | 本地 CPU 可离线运行的多语言稠密编码器，窗口上限 `128` tokens |
| 模型层 | `embedding.versioned_index` | `true` | 按模型名指纹与维度隔离 Neo4j 索引（`entity_vec_*` / `chunk_vec_*` / `fact_vec_*`） |
| 模型层 | `reranker.model_name` | `models/bge-reranker-base` (中文 Cross-Encoder) | 替代纯英文 `ms-marco-MiniLM-L-6-v2`，支持中英联合打分与内置 `Sigmoid` 校准 |
| 分块层 | `extraction.chunk_target_tokens` / `chunk_min_tokens` | `1500` / `512` | 父块保留完整章节语义与表格上下文，供 LLM 生成与事实验证 |
| 分块层 | `extraction.child_target_tokens` / `child_overlap_tokens` | `100` / `20` | 扣除面包屑前缀后保证 `contextual_text <= 128` tokens，彻底消除无声截断 |
| 并发层 | `extraction.max_concurrent` | `4` | 主链路已启用 `ThreadPoolExecutor(max_workers=4)` 并发抽取 + 线程局部统计隔离 |
| 检索层 | `retrieval.top_n_paths` / `reranker_threshold` | `10` / `0.25` | `HybridSearch` 申请 `max(top_n * 3, 30)` 宽粗召回池，中文精排后按 `0.25` 执行域外拒答 |
| 生成层 | `retrieval.enable_query_rewrite` / `faithfulness_check` | `true` / `true` | 打通 Web & CLI 多轮追问重写、`local`/`global` 路由及数值/语义忠实度校验 |
| 领域层 | `domain_config/petroleum.yaml` | 60+ 术语、14 类实体、11 强制关系、4 类 `relation_schemas`、6 组高频缩写 | 通过配置注入领域知识，保持引擎代码完全领域无关（Domain-Agnostic） |

### 1.4 资深技术追问

**Q1：为什么坚持使用“固定参数化 Cypher 原子模板（Atomic Tools）+ 本地 PPR”，而不是流行的 Text-to-Cypher？**
- **安全性与可控性**：Text-to-Cypher 一旦让 LLM 自由生成图查询语句，极易出现未带 `graph = $graph` 隔离条件导致的跨库穿透、全图笛卡尔积慢查询、或写操作注入风险。在本项目 [atomic_tools.py](../src/retrieval/atomic_tools.py) 中，全部图查询均以硬编码模板函数暴露，所有入口锚定 `entity_id` 与 `$graph`，并在 `find_shortest_path()` 中强制约束 `all(n IN nodes(path) WHERE n.graph = $graph)`，Agent 与上层管线仅能传递实体与深度参数。
- **推理能力边界**：Text-to-Cypher 是单次刚性查询，遇到缩写词未精确命中或一词多义歧义时直接返回空集；而 HippoRAG 2 的 RRF + 同义边 + 局部稀疏 PPR 属于软概率扩散，能够在图拓扑残缺时平滑补全多跳关联。

**Q2：本系统采用的 HippoRAG 2（HyperFact + 本地稀疏 PPR）与 Microsoft GraphRAG（社区摘要）有何架构取舍？**
- Microsoft GraphRAG 的层次化 Leiden 社区摘要擅长“宏观语料总结”，但在精确定位具体技术参数（如“35MPa 防喷器胶芯耐温上限”）时建图 Token 成本极高、局部细节容易在摘要中被平滑掉，且严重依赖 Neo4j GDS 插件或离线的海量 Map-Reduce。
- 本项目面向部门级单机部署（Neo4j Community 版无 GDS 插件），采用 **HyperFact 多元原子事实节点 + 非破坏性 `:SYNONYM_OF` 边 + `scipy.sparse.csr_matrix` 内存级 PPR**，既保留了原生定量细节，又将多跳图游走压缩在毫秒级本地矩阵乘法中完成。

---

## 第 2 章：文档识别与版面还原（`pdf_ocr_extract.py`）

源码入口：[src/utils/pdf_ocr_extract.py](../src/utils/pdf_ocr_extract.py)（大文件拆分辅助：[src/utils/pdf_to_200pages.py](../src/utils/pdf_to_200pages.py)）

### 2.1 输入防线、DPI 渲染与内嵌图片分离

在调用 `process_pdf(pdf_path, out_dir, dpi, lang, tesseract_cmd, extract_embedded, ocr_timeout)` 时，前置校验与解析依次完成以下动作：

1. **参数与文件强校验**：校验 `dpi ∈ [72, 600]`、文件非空存在，否则立即抛出规范的 `InputError`（[errors.py](../src/errors.py)）；打开 PDF 失败统一映射为 `OCRError`。
2. **加密文档显式拦截**：检查 `doc.is_encrypted`，若加密直接拒绝并抛出 `InputError("encrypted PDF is not supported")`，避免静默产出空白页或误传密码错误。
3. **固定缩放渲染与并发超限保护**：按 `scale = dpi / 72.0` 通过 PyMuPDF（`fitz`）生成无透明通道 RGB 图像（`page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)`）并保存至 `out_dir/images/`；同时调用 `_extract_embedded_images()` 按 `xref` 提取原生内嵌插图至 `out_dir/embedded/`。

### 2.2 基于坐标聚类的 TSV 版面表格还原算法

早期原型仅调用 `pytesseract.image_to_string()`，导致多列参数对照表在 OCR 文本中被拆散成杂乱行文本。重构后引入 `_run_ocr_with_layout()` 与 `_reconstruct_page_text_with_tables()`：

1. **词块坐标采样**：优先调用 `pytesseract.image_to_data(..., output_type=pytesseract.Output.DICT)` 获取每个识别词块的包围盒 `(left, top, width, height, text)`。若接口不可用或结果为空，优雅退回 `image_to_string()`。
2. **垂直行聚类（Row Clustering）**：
   - 计算全页词块高度中位数 `median_h = max(10, median(heights))`。
   - 设置动态行容差 `y_tol = max(6, int(median_h * 0.65))`，按 `(top, left)` 排序后合并同一物理基线上的词块，并采用滑动平均更新当前行中心 `cur_y`。
3. **水平列切分（Column Segmentation）**：
   - 设定列间距门限 `col_gap = max(24, int(median_h * 2.0))`。
   - 对同一行内按 `x` 排序的相邻词块：若横向间隙 `x1 - prev_x2 >= col_gap`，则切换新单元格；否则同一单元格内依据 ASCII/中文字符邻接决定是否插入空格拼接。
4. **连续表格块检测与 Markdown 管道表合成**：
   - 扫描行序列，若连续 `>= 2` 行的列数均 `>= 2` 且列数差 `<= 1`，判定为表格区域；取首行为表头、自动生成 `| --- | ... |` 分隔行、填充右侧缺列单元格并输出标准 Markdown 管道表；其余普通行按空格串联还原正文段落。

```mermaid
flowchart LR
    Page["PDF 单页图像 (DPI 200-300)"] --> Data["pytesseract.image_to_data\n输出词块 (x, y, w, h, text)"]
    Data --> RowCluster["计算 median_h\n按 y_tol = 0.65 * median_h 聚类成行"]
    RowCluster --> ColSplit["按 col_gap = 2.0 * median_h\n划分水平单元格"]
    ColSplit --> TableDetect{"连续 >=2 行\n且列数 >=2 ?"}
    TableDetect -- "是" --> MDTable["合成 Markdown 管道表\n首行表头 + 分隔线 + 补齐缺列"]
    TableDetect -- "否" --> PlainLine["合并为普通正文行"]
```

### 2.3 资深技术追问

**Q1：为什么采用基于 `image_to_data` 的坐标聚类的轻量方案，而不直接引入 PaddleOCR PP-Structure / MinerU 等重型深度学习版面模型？**
- 本系统定位于部门级单机 CPU 交付环境，重型文档解析微服务（GPU/大模型版面检测+表格识别）会显著拉高内存占用与部署复杂度（已归入 Gate C 独立推理微服务演进边界）。通过 PyMuPDF 渲染 + `pytesseract` 词块 TSV 坐标启发式重建，零新增重型权重即可解决规则网格表格（如储层分级表、防喷器试压标准表）的 Markdown 还原，并在 `real_pdf_ocr_table_acceptance.py` 中以 `2.154s` 完成 2 页全栅格扫描表格重建。

**Q2：面对多栏混排或合并单元格（Merged Cells）的复杂扫图表格，坐标聚类算法的边界在哪里？**
- 当前算法假设全页以单栏阅读顺序为主，且同表相邻行列数方差 `<= 1`。如果遇到复杂跨栏学术论文或大量跨行合并单元格，同一水平线可能将左栏末尾与右栏开头聚进同一表格。工程演进路径为：① 先基于空白竖向投影（X-projection）切割多栏区域；② 对无框线复杂合并表格在 Gate C 引入专用 Table Transformer / VLM 解析路由。

**Q3：遇到数百页的超大型测井行业规范 PDF 时如何处理内存与长尾超时？**
- 工程上先通过 [pdf_to_200pages.py](../src/utils/pdf_to_200pages.py) 按页窗口拆分，避免单进程 `fitz` 长期持有数百张高分辨率 `Pixmap` 引发 OOM；单页识别传入 `ocr_timeout`（默认 120s）防止异常大图导致 Tesseract 进程死挂。

---

## 第 3 章：Contextual 父子分块与表格防破坏（`chunker.py`）

源码入口：[src/extraction/chunker.py](../src/extraction/chunker.py)

### 3.1 真实 Tokenizer 预算控制与 128-Token 窗口防截断

**历史缺陷回溯**：项目采用的嵌入模型 `paraphrase-multilingual-MiniLM-L12-v2` 最大上下文窗口为 `128` tokens，但旧版代码在入库主链路硬编码 `child_target_tokens = 300`。当叠加 `[文档: xxx | 章节: x.x ...]` 面包屑后，子块前 128 tokens 以外的内容（往往是关键数据指标）在向量编码时被模型静默丢弃。

当前实现通过以下机制彻底根治：
1. **Rust 本地真实分词器计数**：`_load_tokenizer()` 加载与编码模型完全一致的 `models/paraphrase-multilingual-MiniLM-L12-v2/tokenizer.json`（由 `tokenizers` 库驱动并进程级缓存，缺文件时回退至中英混合启发式公式 `chinese_chars + other_chars / 3.5`）。
2. **动态扣除面包屑预算**：在 `SmartChunker.chunk_hierarchical()` 中（L525-L528）：
   ```text
   prefix_tokens = count_tokens("[文档: source_doc | 章节: section_path]\n")
   effective_budget = max(32, child_limit - prefix_tokens)
   ```
   配合 `config.yaml` 默认值 `child_target_tokens: 100`、`child_overlap_tokens: 20`，确保任意超长章节标题下生成的 `child.contextual_text` 真实 token 数均严格 `<= 128`（已在单元测试 `test_p1_02_child_contextual_chunks_fit_within_128_token_budget` 中验证）。

### 3.2 多格式表格统一识别、原子保护与超限自动续表头

`_split_segments_with_offsets()` 按如下优先级解析原文，同时严格保留相对于原文的字节/字符精确偏移 `(char_start, char_end)`：

1. **三类表格统一识别与规范化**：
   - **Markdown 管道表**：正则匹配连续多行 `|...|` 块。
   - **HTML `<table>...</table>`**：由 `_html_table_to_markdown()` 解析 `<tr>`/`<th>`/`<td>` 提取清洗后文本并自动补齐分隔线转为标准 Markdown 管道表。
   - **空白/制表符对齐纯文本表**：由 `_is_aligned_table_lines()` 检查连续 `>= 2` 非标题行是否按 `\t` 或 `>= 2` 连续空格稳定分列（列数 `>= 2` 且波动 `<= 1`），并由 `_aligned_table_to_markdown()` 统一转写为 Markdown 管道表。
2. **超长表格切分与表头自动续写**：
   - 正常大小的表格作为一个不可分割原子段（`is_table=True`）尽量保留在同一父块中；
   - 若单个表格本身已超过单块 `target_tokens` 上限，`_expand_oversized_segments()` 按行切片并在每一个后续切片顶部**强制自动续写 `header_lines`（表头行 + `| --- |` 分隔行）**，保证每一块数据行都自带列名语境。
3. **无标点长文本二分硬切防爆**：针对无换行无标点的极端噪声长串，`_hard_split_text()` 采用字符二分查找精确找到 `<= max_tokens` 的最大切分右边界。

### 3.3 Markdown 标题栈与 Parent-Child 双层块结构

`SmartChunker` 维护一个 `heading_stack`（支持 `#` 至 `######` 多级标题回退弹出），为每个分块生成形如 `3 测井方法 > 3.2 核磁共振测井` 的 `section_path`，并生成双层块结构：

- **Parent Chunk（父块，`target=1500, min=512`）**：承载完整段落与多行表格，作为 `LLM 抽取` 与 `最终问答 Prompt 原文来源` 的完整上下文容器（避免碎片上下文误导 LLM 断章取义）。
- **Child Chunk（子块，`target=100, overlap=20`）**：注入 `[文档: ... | 章节: ...]` 上下文面包屑（Contextual Retrieval 思想），作为高密度稠密向量与 BM25 的精确召回入口，并通过 `[:CHILD_OF]` 边精准归并回所属父块（Small-to-Big）。
- **确定性 `chunk_id`**：彻底剔除了早期用数组下标 `i` 拼接 ID 的脆弱做法，父子块 `chunk_id` 基于 `{source_id}:{doc_version}:{chunk_version}:{level}:{char_start}:{char_end}:{text_sha256}` 计算，具备天然跨次重跑幂等性。

```mermaid
flowchart TD
    Raw["原始 Markdown / OCR 文本"] --> Seg["按表格优先 + 双空行切分语义段\n维护 heading_stack 生成 section_path"]
    Seg --> TableNorm["HTML <table> 与对齐纯文本表\n统一规范化为 Markdown 管道表"]
    TableNorm --> Parent["Parent Chunk 聚合 (512-1500 tokens)\n超长表格切片自动续写表头"]
    Parent --> Budget["计算面包屑占用 prefix_tokens\n扣除得 effective_budget = max(32, 100 - prefix)"]
    Budget --> Child["Child Chunk 滑窗切分 (overlap <= 20 tokens)\n确保 contextual_text <= 128 tokens"]
```

### 3.4 资深技术追问

**Q1：为什么不能直接对 `child.text` 计 token，而必须对带面包屑前缀的 `child.contextual_text` 计 token？**
- 向量编码与 BM25 索引的对象都是带面包屑的 `contextual_text`。一份 5 级章节结构的文件，面包屑本身可能长达 25–35 tokens；如果不从正文预算里扣除这部分开销，正文的末尾 25–35 tokens 就会溢出 MiniLM 的 128 窗口并被 Tokenizer 无声截断（Truncation）。这在参数数值恰好处于段尾的场景会造成 100% 语义漏召回。

**Q2：Parent-Child（Small-to-Big）中，父块设 1500 tokens、子块设 100 tokens 的配比是如何权衡的？**
- **子块极小（~100 tokens）**：稠密句向量的信息密度会随着句子数量增多而被严重稀释（Pooling 坍塌）。将子块精准压缩在单个命题或 2–3 句话内，可以让 MiniLM 表征聚焦于特定概念，极大提升 Top-K 精确召回。
- **父块较大（512–1500 tokens）**：但单句召回会丢失前后文边界（如“上述条件下”、“仅适用于含气层”）。通过父块回填，LLM 最终阅读到的是完整章节语境与全量表格，大幅降低理解断层。对于特别密集的领域手册，可通过 `config.yaml` 将 `chunk_target_tokens` 下调至 `800` 以避免单一父块堆砌过多章节造成 LLM “目录式穷举（Directory Dump）”。

**Q3：为什么必须用原文偏移量+哈希生成 `chunk_id`，而禁止使用枚举下标 `chunk_index`？**
- 在多文档批处理、增量替换或中途改写分块策略时，若以 `doc_0`、`chunk_1` 等数组下标命名 ID，只要文档开头增删一个段落，后续所有段落的 `chunk_id` 全部漂移，不仅会导致断点续传检查点错乱，还会让历史引用失效。基于原文字符跨度与内容哈希生成确定性 ID，才能保证任意局部变动或断电重跑下的稳定幂等。

---

## 第 4 章：AC 自动机边界防御与 HyperFact + EDC 抽取（`boundary_defender.py`, `llm_extractor.py`, `deepseek.py`）

源码入口：[src/extraction/boundary_defender.py](../src/extraction/boundary_defender.py)、[src/extraction/llm_extractor.py](../src/extraction/llm_extractor.py)、[src/llm/deepseek.py](../src/llm/deepseek.py)

### 4.1 AC 自动机无损边界防御机制

在大模型 BPE/SentencePiece 分词中，专业复合词（如 `离心机内部轴承`、`高分辨率阵列感应`）常被切碎或抽成局部片段。`BoundaryDefender` 基于 `pyahocorasick` 构造多模匹配自动机：

1. **Unicode NFKC 与字符偏移双映射**：`_normalize_with_map()` 对输入文本逐字符做 NFKC 归一化与小写映射，同时构建 `index_map` 记录归一化下标到原始字符串下标的精确单调映射，从根本上解决全角半角数字与英文混排引发的偏移漂移。
2. **最长匹配不重叠选择**：`find_spans()` 按 `(start 升序, span_length 降序)` 排序，优先选择最长专业复合词（例如存在 `高速离心机轴承` 与 `离心机轴承` 时严格保留前者），跳过区间冲突项与原文已有 `【】` 括号包裹的片段。
3. **可逆渲染视图**：`render_view()` 仅在送给 LLM 的提示词临时副本中将白名单术语包裹为 `【术语】`（并在 `IngestionPipeline._build_extractor()` 中根据 `use_boundary_markers=bool(terminology)` 控制启停），**绝不污染原始分块正文 `Chunk.text` 与偏移记录**，`restore_text()` 可 0 误差还原原文。

### 4.2 HyperFact + EDC 结构化知识抽取流水线

相比旧版仅输出 `(head, relation, tail)` 丢失工况条件的脆弱三元组，`SchemaConstrainedExtractor` 融合了 **HyperFact（多元原子事实）** 与 **EDC（Extract–Define–Canonicalize）**：

1. **三元联合 Prompt 构造（`_build_prompt`）**：
   - **EDC 语境定义**：要求模型为每个实体产出 `context_definition`（一句话阐明它在当前段落中的精确指代，例如区分不同上下文下的“砂岩”或“截止值”）。
   - **HyperFact 多元原子事实**：要求在 `facts[]` 中抽取完整的原子陈述 `statement`，列出全部关联实体 `entities[]`，并将定量数值、工况与前置条件结构化放入 `qualifiers{}` 字典与 `evidence` 原句。
   - **Schema 主宾约束与 Few-shot 引导**：自动注入域配置中的 `entity_types`、`relation_types.mandatory`、`relation_schemas`（主宾类型校验规则）与 `few_shot_examples`。
2. **Schema 校验、1-shot 修复重试与 EDC 后置规范化（`_validate_and_canonicalize`）**：
   - 若大模型返回缺 `entities`/`relations` 列表的非法载荷，抛出携带 `ErrorCode.LLM_SCHEMA_ERROR` 的 `LLMError`；`extract()` 捕获后**自动携带精确失败原因发起 1 次自修复重试**（L61-L77）。
   - 对每个抽取实体的类型，`_canonicalize_type()` 依次执行 **精确小写匹配 → 同义类型词簇映射 → 允许表子串双向最长匹配**，将模型自由生成的近似类型（如 `岩石类型`、`logging`、`测井项目`）收敛规范至 `domain_config.entity_types` 内的标准标签。
   - 对关系类型与主宾实体类型进行对齐校验：按 `allow_free` 拦截非白名单编造关系，按 `relation_schemas` 过滤违背主宾类型约束的错误关系，并将同一名称多义实体的引用通过 `entity_types_by_name` 进行作用域检查。

### 4.3 `DeepSeekAdapter` 生产级高并发与容错设计

由于主链路开启 `max_concurrent: 4` 多线程并发抽取（且 Web 端支持多任务并存），[deepseek.py](../src/llm/deepseek.py) 强化了四重生产级保护：

1. **线程局部统计隔离（`threading.local`）**：将 `last_request_id`、`last_latency_ms` 与 `last_usage` 从实例共享属性升级为 `self._local` 线程局部存储（保留同名 `@property` 兼容读写），消除多线程并发抽取下的指标串台。
2. **有界信号量限流（`BoundedSemaphore`）**：构造时支持传入 `max_inflight`，在 `_post()` 内用 `with self._semaphore:` 控制全进程在途 HTTP 请求上限，防止多文档并发掀起 Rate Limit 风暴。
3. **带随机 Jitter 指数退避与官方推理隔离**：针对 `429` 和 `5xx` / 网络超时执行 `backoff = min(0.25 * 2^attempt, 1.0) + random.uniform(0, ...)` 错峰重试；若配置为 `api.deepseek.com` 官方端口，强制注入 `"thinking": {"type": "disabled"}` 并在检测到异常 `reasoning_content` 时严禁将其误用作答案输出。
4. **连续失败熔断与备援节点切换**：通过线程安全的连续失败计数器（默认阈值 `circuit_breaker_threshold=5`，冷却 `30s`），触发熔断后可暴露 `is_circuit_open()` 给 `/readyz` 探针，或在配置了 `backup_base_url`/`backup_model` 时自动路由至备用节点。
5. **3 级 JSON 鲁棒修复解析（`_parse_json_response`）**：依次执行 ① 去 Markdown fence 直接解析 → ② 正则剥离非法尾逗号 `,]` / `,}` → ③ 未闭合括号截断自动补全 `}` / `]`，仍失败时精确抛出 `LLM_SCHEMA_ERROR`。

### 4.4 资深技术追问

**Q1：HyperFact 与传统二元关系三元组 `(S, P, O)` 相比，在工程知识库中到底解决了什么核心痛点？**
- 二元三元组面对超过两个变量或带前提条件的规则会发散成无意义甚至错误的边。例如“温度 > 120℃ 且细砂岩有效孔隙度 ≥ 12% 时判定为Ⅰ类有效储层”，拆成 `(温度, >, 120℃)` 与 `(有效孔隙度, 判定, Ⅰ类有效储层)` 后条件与对象脱离。HyperFact 将整条完整工程事实冻结为超边节点 `Fact`，同时连向所有涉事 `Entity` 和溯源 `Chunk`，既不破坏图连通性，又无损保留全部定量前提条件。

**Q2：领域术语白名单被外界质疑“维护太原始”，本系统是如何结合“白名单”与“LLM 自举发现”的？**
- **边界防御与开放抽取分离**：`BoundaryDefender` 仅负责“明确不允许切坏的已知高频复合专有名词”，即便 `terminology: []`（如通用模板 `general.yaml`）系统也只是关闭 `【】` 渲染，主链路照常运行；同时 `SchemaConstrainedExtractor` 不受白名单限制地通过开放域抽取 + EDC 后置规范化发现新实体，并由 `collect_candidate_terms()` 基于全局统计频次自动挖掘候选新词供领域专家审阅追加进 YAML 白名单，形成人机协同闭环而非死板硬编码。

**Q3：遇到官方模型返回“思考链泄露”或 JSON 格式偶尔缺括号时，系统如何保证不污染入库图谱？**
- 任何入库写入都必须先通过 `LLMError` 检测（显式拒绝 `reasoning_content` 当答案）→ 三级 `_parse_json_response()` 修复 → Pydantic 数据模型校验（[models.py](../src/extraction/models.py)）→ `_canonicalize_type()` 类型收敛。如果结构依然破损，`extract()` 触发一次携带错误堆栈提示的 LLM 修复重试，彻底失败则报错中止当前 chunk 并保留断点进度，决不将半截或幻觉 JSON 写入 Neo4j。

---

## 第 5 章：超图建模、非破坏性同义边消歧与状态机入库（`graph_builder.py`, `synonym_engine.py`, `vector_index.py`, `ingestion.py`, `lifecycle.py`）

### 5.1 Neo4j 超图（Hypergraph）拓扑设计

本系统在 Neo4j 中摒弃了单一“实体-实体关系网”的扁平图模型，构造了 **4 类节点 + 6 类关系** 的混合超图架构，并以节点与关系的 `graph` 属性在社区版 Neo4j 中实现多知识库逻辑隔离：

```mermaid
flowchart LR
    PC["Parent Chunk\nlevel='parent', doc_version, is_active"]
    CC["Child Chunk\nlevel='child', contextual_text, embedding"]
    Fact["HyperFact 原子事实\nstatement, qualifiers_json, embedding, is_active"]
    EntA["Entity A\nentity_id = sha256(type+name)[:16]\ncanonical_type, context_definition"]
    EntB["Entity B\nentity_id, name='NMR'\ncanonical_type='测井方法'"]

    CC -- "CHILD_OF" --> PC
    Fact -- "FROM_CHUNK" --> PC
    Fact -- "INVOLVES" --> EntA
    Fact -- "INVOLVES" --> EntB
    EntA -- "APPEARS_IN" --> PC
    EntA -- "RELATES (chunk_ids, evidence)" --> EntB
    EntA -. "SYNONYM_OF (weight, run_id)\n或 IS_A" .-> EntB
```

**关键数据约束与索引（[neo4j_client.py](../src/storage/neo4j_client.py) & [graph_builder.py](../src/storage/graph_builder.py)）**：
- **复合唯一键防覆盖**：自动从早期遗留的 `(e.name, e.graph)` 约束迁移升级为 `(c.chunk_id, c.graph)`、`(f.fact_id, f.graph)` 与 **`(e.entity_id, e.graph)`**。其中 `entity_id = make_entity_id(entity_type, name)`，彻底解决同名异类实体（如 `砂岩(岩石)` 与 `砂岩(储层)`）在同一图谱内的主键碰撞覆盖问题。
- **同名消歧精准绑定**：`GraphBuilder.write_document()` 建边时优先按 `(source_type, source_name)` 锚定 `entity_id`；若缺失类型则按同一 `chunk_id` 内局部共现实体精确消歧，若仍存在多义且无类型限定则显式跳过防误连。
- **全文索引兜底**：`Neo4jClient.init_schema()` 幂等创建 `chunk_text_fulltext` 与 `fact_text_fulltext` 原生全文索引，支持大图回退查询。

### 5.2 非破坏性三路同义边引擎（`SynonymEdgeEngine`）

源码入口：[src/resolution/synonym_engine.py](../src/resolution/synonym_engine.py) & [src/resolution/llm_disambiguator.py](../src/resolution/llm_disambiguator.py)

旧版图谱消歧直接合并同名/近义节点（`MERGE` 删除旧节点并重写全图边），一旦误判“砂岩 = 细砂岩”或“高孔 = 低渗”，图谱结构遭到永久破坏且无法回滚。模块 5 对其进行彻底重构：

1. **严格按规范类型分桶**：`by_type` 绝对禁止不同类型实体（例如`设备` vs `参数`）互相建立同义连接。
2. **三路递增置信度对齐（阈值受控于 `domain_config/petroleum.yaml` `disambiguation`）**：
   - **路 1（零成本词典精确匹配）**：基于领域 `abbreviations`（如 `NMR ↔ 核磁共振测井`）归一化分组，直接生成 `method="dict", weight=0.98` 的 `[:SYNONYM_OF]` 边。
   - **路 2（语境向量高置信直连 + 上下位防御）**：对 `实体名 + context_definition` 做向量余弦对比；仅当 `vec_sim >= auto_vector_threshold (0.88)` **且未命中 `_is_modifier_subsumption()`** 时直接建边。`_is_modifier_subsumption()` 专门拦截“短词 >= 2 字且作为长词严格后缀”的修饰上下位陷阱（如 `砂岩` vs `细砂岩`、`离心机轴承` vs `高速离心机轴承`），强迫将其打入 LLM 精判队列，杜绝“上下位误等同”。
   - **路 3（灰区 LLM 上下文精判）**：命中向量灰区（`>= review_vector_threshold 0.72`）、词法 2-gram Jaccard 相似（`>= lexical_threshold 0.45`）或疑似上下位修饰对时，由 `IngestionPipeline` 真实注入提取的 **`evidence_by_eid`（实体所属代表原文句）与 `neighbors_by_eid`（当前与库内 1-hop 邻域关系列表）** 传给 `LLMDisambiguator.decide_pair()`，输出三态裁决：`same_entity`（建 `:SYNONYM_OF`）、`is_a`（通过 `create_is_a_relation` 锚定 `entity_id` 建有向 `:IS_A` 上下位边）或 `abstain`（进入 `review_queue`）。
3. **一词多义预警与可逆回滚**：`detect_polysemy_conflicts()` 对同名实体不同块上的 `context_definition` 计算余弦相似度，若 `< polysemy_sim_threshold (0.55)` 则发出预警并保持独立上下文隔离不强并；每次增量入库建立同义边均绑定全局唯一 `run_id`，调用 `rollback_run(run_id)` 可秒级删除该批次错误边并调用 `bump_graph_version()` 立即刷新在线缓存。

### 5.3 版本化向量索引与 Neo4j 5.x 同 Schema 兼容修复

源码入口：[src/storage/vector_index.py](../src/storage/vector_index.py)

当配置 `embedding.versioned_index: true` 时，系统分别对 `Entity`、`Chunk`、`Fact` 生成带模型名指纹与维度的版本化索引名：
- `entity_vec_<model_slug>_<dim>`（如 `entity_vec_paraphrase_multilingual_minilm_l12_v2_384`）
- `chunk_vec_<model_slug>_<dim>`
- `fact_vec_<model_slug>_<dim>`

**关键实战修复**：Neo4j 5.x 数据库级 Schema 禁止在同一个 `(Label, property)` 上同时存在两个不同名字的向量索引（报错 `EquivalentSchemaRuleAlreadyExists`）。若存量库已存在旧固定名索引 `entity_description_vector`，直接开启 `versioned_index: true` 建新索引会静默失败导致查询门禁报 `INDEX_NOT_READY`。本系统在 `VectorIndexManager` 中补齐了两项机制：
1. **等价 Schema 透明发现与维度硬校验**：`_find_existing_schema_index()` 通过 `SHOW VECTOR INDEXES` 按 `(labelsOrTypes, properties)` 兜底检索已有等价索引，维度一致时绑定至 `_resolved_index_names` 供查询安全复用，维度不一致时仍精确触发 `INDEX_DIMENSION_MISMATCH`。
2. **先删旧再重建迁移工具**：`migrate_legacy_indexes(drop_legacy=True)` 与 CLI `main.py migrate-indexes --drop-legacy` 优先扫描并安全 `DROP` 阻断同 Schema 的旧名索引，再原子重建全部三类版本化向量索引并等待其进入 `ONLINE`。

### 5.4 Manifest 2.0 断点状态机、原子替换与零残留 GC

源码入口：[src/pipeline/ingestion.py](../src/pipeline/ingestion.py) & [src/storage/lifecycle.py](../src/storage/lifecycle.py)

入库全流程由 Manifest 2.0 严格状态机驱动，所有检查点均通过 `atomic_json()`（写 `.tmp` → `flush()` + `os.fsync()` → `os.replace()`）原子持久化至 `extracted/documents/{document_id}/`：

```mermaid
stateDiagram-v2
    [*] --> extracting : "SmartChunker 生成确定性 parent/child"
    extracting --> validating : "ThreadPoolExecutor(4) 并发 HyperFact/EDC 抽取\n逐块原子落盘 _progress.json"
    validating --> building : "校验 outputs_checksum / config_hash /\nchunk_version / embedding_dimension"
    building --> embedding : "GraphBuilder 单事务批次写库\n(Entity/Chunk/Fact/Relations)"
    embedding --> resolution_review : "VectorIndexManager 计算并写入向量\n等待 3 类版本化向量索引 ONLINE"
    resolution_review --> publishing : "SynonymEdgeEngine 增量消歧建边\n输出 polysemy_alerts 与 review_queue"
    publishing --> completed : "bump_graph_version() 失效缓存\n标记 status=completed"
    completed --> [*]
```

**高可靠特性**：
- **防配置漂移断点续跑**：重跑时若发现配置哈希 `config_hash`、模型 `embedding_model`/`embedding_dim`、`chunk_version` 或已落盘产物哈希 `outputs_checksum` 与当前运行不一致，拒绝盲目复用旧提取中间态，抛出 `ConflictVersionError`。
- **原子 V1 → V2 增量文档替换**：`DocumentLifecycleManager.replace_document()`（对接 `PUT /api/documents/{job_id}` 与 CLI `ingest --replace`）**绝不先删 V1 再抽 V2**（防止 V2 中途失败导致线上知识真空）。系统先以 `doc_version = old + 1, is_active = False` 预写完整 V2 节点及向量；确认 V2 全部就绪后，在单批写事务内原子翻转 V1 (`is_active=false`) 与 V2 (`is_active=true`) 并刷新图版本，最后才对 V1 执行零残留垃圾回收。
- **零残留 GC 与图健康巡检**：`delete_document()` 在同一批事务内原子清理该文档专属 `Fact`、`Chunk`、剥离共享边 `RELATES.chunk_ids`（仅当 `size(chunk_ids) == 0` 时删除边），并对已无任何 `APPEARS_IN` 或 `INVOLVES` 指向的孤立 `Entity` 执行清除（保留与其他正常文档共享的实体），随后 `audit_graph_integrity()` 验证悬空事实、孤立实体与空证据边全部为 `0`。

### 5.5 资深技术追问

**Q1：为什么要用非破坏性 `:SYNONYM_OF` 加权边替代实体融合（Entity Resolution Merge）？**
- 实体合并是单向有损操作：一旦在某个领域版本里把 `高压防喷器` 和 `环形防喷器` 误并成一个节点，不仅两个设备的固有耐压/胶芯属性混在一起，而且当后续发现误判或更新词典时无法精准拆回。通过 `:SYNONYM_OF {weight, run_id}` 保持各自实体及所属 `context_definition` 与 `Fact` 独立，既能让 PPR 在检索时沿高权同义边顺畅穿透跨文档实体，又支持按 `run_id` 一键无损回滚。

**Q2：强杀进程 20 次（覆盖抽取、校验、建图、嵌入、消歧、发布全阶段）凭什么能保证最终图谱 SHA256 与正常入库 100% 一致？**
- 因为整条入库具备三个幂等支柱：① `chunk_id` 与 `fact_id` 全部基于内容哈希而非自增序号或下标；② `GraphBuilder` 全部 Cypher 语句使用 `MERGE` 按 `(id, graph)` 幂等收敛并刷新属性；③ `atomic_json` 的 `fsync + os.replace` 确保 `chunks.json`、`_progress.json` 与 `manifest.json` 要么保持上一一致态、要么进入下一完整态，不存在半截损坏 JSON。

**Q3：如果共享实体（如`砂岩`）被 5 篇文档共同引用，删除第 1 篇文档时会误删`砂岩`或把属于第 2 篇文档的关系删掉吗？**
- 不会。`delete_document()` 删除 `RELATES` 边采用集合剔除策略：`SET r.chunk_ids = [cid IN coalesce(r.chunk_ids, []) WHERE NOT cid IN $cids]`，仅当边再无任何存留引用时才 `DELETE r`；删除 `Entity` 时显式检验 `NOT EXISTS (e)-[:APPEARS_IN]->(:Chunk)` 且 `NOT EXISTS (:Fact)-[:INVOLVES]->(e)`，只有彻底失去所有文档与事实支撑的专属实体才会被回收。

---

## 第 6 章：线上问答入口、多轮改写与只读前置门禁（`app.py`, `conversation.py`, `query.py`）

源码入口：[src/web/app.py](../src/web/app.py)、[src/pipeline/conversation.py](../src/pipeline/conversation.py)、[src/pipeline/query.py](../src/pipeline/query.py)

### 6.1 多轮对话管理与 `local` / `global` 双路意图识别

在多轮对话中，用户经常追问“它的截止值是多少？”或“那如果换成Ⅱ类储层呢？”。[conversation.py](../src/pipeline/conversation.py) 承担指代消解与查询改写，已在 Web 端（`_execute_ask` / `/api/ask/stream`）和 CLI（`cmd_query`）双线贯通：

1. **边界安全规则兜底（`resolve_pronouns`）**：
   - 旧版原型直接用 `str.replace("它", entity)` 或子串替换 `"其"`，会把正常词汇 `"其它"` 错改为 `"砂岩他"`、把 `"其中"` 改成 `"砂岩中"`。新版先对 `"其它"`、`"其余"`、`"其中"` 等固定词组做占位符保护（`__KEEP_...__`），仅对独立指代词（`"它"`、`"该"`、`"上述"` 等）替换为最近实体并完整还原占位词。
2. **LLM 多轮 Query 改写与意图分类（`rewrite_query`）**：
   - 当配置 `retrieval.enable_query_rewrite: true` 且存在 `self.history`（截取最近 3 轮摘要 `recent_context`）时，调用轻量 `llm.chat(..., temperature=0.0, max_tokens=256)` 要求输出严格 JSON：`{"rewritten_query": "...", "intent": "local|global"}`；若 LLM 失败或未启用，自动降级至上述安全规则改写与关键词 `detect_intent()`（识别如`"总结"`、`"梳理"`、`"对比"`、`"全貌"`等全局综述问法）。
   - 当识别出 `intent == "global"` 时，下游 `QueryPipeline` 自动拓宽粗召回池、增加 Fact 种子池并在重排阶段启动跨文档轮询多样化。

### 6.2 Query Step 0 只读前置门禁与 Web `/readyz` 探针

`QueryPipeline.prepare_ask()` 在发起任何图谱检索前强制执行 `_check_index_readiness()`：

1. **冷启动强制维度读取（`_resolve_expected_dimension`）**：修正了早期首次查询 `vector_index._dim is None` 导致维度比对直接跳过的问题，通过访问 `vector_index.dim` 强制加载已知向量维度。
2. **三类索引联合 ONLINE 检查**：通过 `vector_index.get_all_index_infos()` 一次性核查 `entity`、`chunk`、`fact` 三个向量索引是否均存在、`state == 'ONLINE'` 且 Neo4j 索引维度与本地 Embedding 模型维度完全一致。任一缺失、未就绪或维度不匹配立即 fail-closed 返回 `INDEX_NOT_READY` 或 `INDEX_DIMENSION_MISMATCH`。

### 6.3 Web 并发锁瘦身、单例全配置签名与对话轮次外置

[src/web/app.py](../src/web/app.py) 针对多用户高并发场景做了四项核心改造：

1. **单例配置指纹全覆盖**：`get_query_pipeline()` 与 `get_neo4j_client()` 缓存签名纳入完整 `settings.config_hash()` 及关键 LLM/模型/图库参数，配置变更时自动重建实例而不留陈旧句柄。
2. **极窄作用域会话锁与零泄漏**：`_get_session_lock(session_id)` 仅锁定【读取历史 + 创建/更新会话元数据】及【后置追加落盘】两个毫秒级短事务段，耗时的检索与 LLM 生成全程在无锁态并发执行；`delete_session()` 同步从 `_session_locks` 字典弹出释放锁对象，防止长期运行内存泄漏。
3. **`chat_turns.result` 外置轻量化**：SQLite `chat_turns` 表不再塞入包含数十 KB 溯源原文的巨大 JSON，完整回答与 `sources` 结构化落盘至 `DATA/turns/{session_id}/{turn_uuid}.json`，SQLite 仅存轻量索引指针与摘要（兼容历史内联 JSON 读取），删除会话时连带清理磁盘目录。
4. **`/readyz` 进程模型缓存零重载**：`src/embedding.py`（`_MODEL_CACHE`）与 `src/retrieval/reranker.py`（`_RERANKER_MODEL_CACHE`）均实现了线程安全进程级单例缓存。`/readyz` 实检 ① Neo4j 连通；② 3 类向量索引状态与维度；③ Embedding + Reranker 模型加载与设备兼容；④ LLM Key 与熔断器状态（`is_circuit_open()`）。首次暖机后第 2 次 `/readyz` 探测仅耗时 **`11.84 ms`**（远低于 50 ms 阈值）。

### 6.4 资深技术追问

**Q1：既然已经把历史对话传给了最终 `answer()` Prompt，为什么多轮检索前还要先单独做一次 LLM `rewrite_query()`？**
- 因为向量检索和 BM25 并不看系统上下文历史，它们只对传进 `HybridSearchEngine.search(query)` 的单条字符串做编码与词法匹配。若用户第二轮只问“它的耐温上限是多少？”，直接拿这句话去搜 Neo4j 只能匹配到大量无关设备。通过 `rewrite_query()` 将指代显式还原为“35MPa 高压环形防喷器的耐温上限是多少？”，才能准确命中对应实体的向量与倒排索引。

**Q2：为什么 `local` 问题与 `global` 问题不能共用完全相同的检索配额与排序策略？**
- `local` 问题追求精准点杀（如特定条款、阈值），Top-1~2 篇核心段落聚焦即可；而 `global` 综述问题如果只按相关性分数 Top-N 截断，前 10 条候选极大概率全部挤在同一篇最长或匹配词最密集的文档内，失去宏观总结价值。`intent == "global"` 时不仅将粗召回扩大至 `max(top_n * 4, 40)`、Fact 种子扩至 12 条，还会使用 `_diversify_for_global()` 按 `source_doc` 轮询抽样（Round-Robin），保证最终注入 LLM 上下文覆盖多文档视角。

---

## 第 7 章：HippoRAG 2 多路混合召回与局部稀疏 PPR（`hybrid_search.py`, `ppr_engine.py`, `bm25.py`）

源码入口：[src/retrieval/hybrid_search.py](../src/retrieval/hybrid_search.py)、[src/retrieval/ppr_engine.py](../src/retrieval/ppr_engine.py)、[src/retrieval/bm25.py](../src/retrieval/bm25.py)

### 7.1 事件驱动增量快照与超大库回退设计

早期方案每次查询需执行高延迟 Cypher 多跳路径拼接，且曾经错误设置“5 秒无条件快照过期”，导致高并发下频繁全量拉库重训内存 BM25，引发性能抖动。新版快照机制（`_get_graph_snapshot`）实现为：

- **事件驱动失效 + 300s 安全兜底 TTL**：快照键锚定全局图版本号 `get_graph_version(graph)` 与 300 秒安全 TTL。只有当 `GraphBuilder.write_document()`、`DocumentLifecycleManager.delete_document()` / `replace_document()` 或 `SynonymEdgeEngine.rollback_run()` / `apply_to_neo4j()` 执行完写库后调用 `bump_graph_version()`，才会在下次查询瞬间触发热更新；稳态只读查询下直接命中内存快照与预归一化的 `float32` 稠密矩阵（0 次 Neo4j 矩阵构建 IO，注意查询均严格过滤 `coalesce(properties(node)['is_active'], true) = true`）。
- **单次查询向量编码复用**：在一次 `search_hipporag2()` 内，先通过 `vector_index._encode_query(query)` 编码 1 次 query 向量（且带 256 条 LRU 线程安全缓存），并行完成 Chunk、Fact、Entity 三路局部矩阵点积 `matrix @ query_vec`，避免 3 路分别重复调用 MiniLM 模型推理。
- **超过 20,000 节点的大图优雅回退**：当 `_build_dense_matrix(..., max_rows=20000)` 发现图谱规模超过内存保护门限并返回 `None` 时，自动路由至 Neo4j 原生向量索引 `search_similar_*` 与原生全文索引 `_search_neo4j_fulltext()`（查询 `chunk_text_fulltext` / `fact_text_fulltext`），平滑支撑规模扩张。

### 7.2 三路双通道检索 → RRF → 识别记忆 → 稀疏 PPR → Small-to-Big

```mermaid
flowchart LR
    Q["改写后的 Query"] --> Enc["单次 MiniLM 编码\n+ 中英混合分词 tokenize_mixed_zh_en"]

    Enc --> CD["Chunk 稠密余弦\nChild + Parent"]
    Enc --> CB["Chunk Okapi BM25\nk1=1.5, b=0.75"]
    CD & CB --> CRRF["Chunk RRF (k=60, w=1:1)"]

    Enc --> FD["Fact 稠密余弦"]
    Enc --> FB["Fact Okapi BM25"]
    FD & FB --> FRRF["Fact RRF (k=60)"] --> RM["RecognitionMemoryFilter\n识别记忆过滤保留高信种子"]

    Enc --> ED["Entity 稠密余弦"]
    Enc --> EB["Entity BM25"]
    ED & EB --> ERRF["Entity RRF (w=0.9:1.0)"]

    CRRF & RM & ERRF --> Seeds["多源个性化重启动分布向量 v\nFact/Entity/Chunk 加权归一化"]
    Seeds --> PPR["scipy.sparse.csr_matrix\n局部稀疏 PPR 幂迭代 (damping=0.55)"]
    PPR --> Agg["Small-to-Big 父块汇聚打分\n合并 child->parent 与 Fact 支撑"]
    Agg --> Pool["输出 top_k >= 30 宽精排候选池"]
```

**各核心模块工程算法细节**：

1. **零外部重型依赖的中英混合工程分词（[bm25.py](../src/retrieval/bm25.py)）**：
   - 正则 `_TECH_TOKEN_RE` 完整提取含 `-._/` 及百分数的英文/数字技术编号（如 `nmr`、`api-16a`、`35mpa`、`12%`），并按分隔符拆出子词提升部分匹配召回；
   - 正则 `_ZH_RUN_RE` 对连续中文片段提取 **2-gram（核心词干）+ 单字（兜底）**；
   - 索引端计算标准 Okapi BM25（`k1=1.5, b=0.75`），支持对工程参数与型号缩写的精确词法锚定。
2. **倒数排名融合（RRF, `k=60`）**：
   - 将异构尺度的稠密余弦（`[0, 1]`）与无界 BM25 分数统一转化为排名倒数和 $\sum \frac{w_i}{60 + \text{rank}_i}$，避免某一通道极端值掩盖另一通道信号。
3. **识别记忆过滤（`RecognitionMemoryFilter`）**：
   - 对 RRF 选出的 Top 原子事实执行自适配置信门槛筛选（`floor = max(min_score * best, best * relative_ratio)`），剔除误命中的长尾噪声 Fact，阻止噪声通过 PPR 边污染整个邻域。注：直接调用或 GPU 环境支持使用 Cross-Encoder 对候选事实打分；在 CPU 在线检索主路径中为消除双重 Cross-Encoder 串行阻塞，自动以 `< 1ms` 的 RRF 自适配门禁筛选并由下游单阶段全量 Cross-Encoder 精排兜底。
4. **本地稀疏个性化 PageRank（`PersonalizedPageRankEngine`）**：
   - 将 Neo4j 当前图全部有效拓扑（5 类双向加权边）加载构造成归一化列转移稀疏矩阵 $M \in \mathbb{R}^{N \times N}$（`scipy.sparse.csr_matrix`）：
     - `Fact ↔ Chunk` (`FROM_CHUNK`)：权重 `1.2`（事实与原文溯源强绑定）
     - `Fact ↔ Entity` (`INVOLVES`)：权重 `1.0`
     - `ChildChunk ↔ ParentChunk` (`CHILD_OF`)：权重 `1.0`
     - `Entity ↔ Entity` (`SYNONYM_OF`)：取边属性 `weight`（例如词典 `0.98`、高向量 `>=0.88`）
     - `Entity ↔ Entity` (`RELATES` / `IS_A`)：权重 `0.85`
     - `Entity ↔ Chunk` (`APPEARS_IN`)：权重 `0.6`（较低权重防止仅名词共现却无事实支撑的块过度扩散）
   - 构造归一化重启动种子分布 $v$（头部 Fact 种子赋予 `1.2x` 倾斜权重，叠加 Entity 与 Chunk 种子），执行阻尼系数 `damping = 0.55`、最多 `30` 步幂迭代（收敛容差 `1e-6`）：
     $$p^{(t+1)} = \alpha M p^{(t)} + (1 - \| \alpha M p^{(t)} \|_1) v$$
     显式将悬空节点流失概率 mass 全部回流至重启动分布 $v$，保持全图概率严格守恒为 1。
5. **Small-to-Big 父块汇聚**：将分散于 `child_chunk` 和 `fact` 的稀疏游走稳态得分统一折算映射至所属父块 `parent_chunk_id`：`score(parent) = max_child(chunk_rrf * 4.0 + ppr_chunk * 3.0) + sum(ppr_fact * 3.0 + recognition * 0.5)`，并保留支撑事实文本以辅助下游 Reranker 联合打分。

### 7.3 资深技术追问

**Q1：PPR 为什么要把边权设计为 `Fact↔Chunk (1.2) > Fact↔Entity (1.0) > RELATES (0.85) > Entity↔Chunk (0.6)`？**
- 这是防止 **“泛化高频词枢纽劫持（Hub Hijacking）”** 的核心权重配比。例如`砂岩`、`孔隙度`这种高频词出现在文档 80% 的段落里（大量 `APPEARS_IN` 边）。如果将 `Entity↔Chunk` 权重设高，一提及`砂岩`，能量就会瞬间扩散淹没全库几十个无关段落。提高 `Fact↔Chunk` 与 `Fact↔Entity` 权重、压低纯共现的 `Entity↔Chunk`，才能逼着游走能量优先沿着**“精确原子事实超边”**穿梭并精准落回产出该事实的原文母块。

**Q2：阻尼系数为什么设成 `0.55`（即每步 45% 概率跳回查询种子），而不是经典的网页 PageRank `0.85`？**
- 经典全网 PageRank 旨在衡量全局权威度（需要走得很远）；而知识图谱问答讲究 **“以我为中心的局部邻域聚焦（Locality）”**。经测算 `damping=0.55` 下，1 跳高相关邻居保持高能量，2 跳同义/因果桥（如 `NMR ↔ 核磁共振测井 → 有效孔隙度 → Ⅰ类有效储层`）能有效穿透，但到 3–4 跳以后能量呈指数衰减，天然抑制远端跨主题噪声与一词多义污染扩散。

**Q3：如果未来数据增长到单图谱超过 20,000 个 Chunk 节点，当前架构会崩吗？**
- 不会崩，架构已内建透明降级路径：`_build_dense_matrix(..., max_rows=20000)` 超过阈值后自动返回 `None`，检索主路径无缝切回调用 Neo4j 服务端原生的 HNSW 向量索引（`CALL db.index.vector.queryNodes`）与原生 Lucene 全文索引（`CALL db.index.fulltext.queryNodes`）召回种子，依然只拉取局部活跃节点进入下游精排，但超大企业级集群上全图 PPR 构建也应在 Gate C 改为 Neo4j 子图局部抽取（2-hop 邻域抽取构建局部 PPR 矩阵）而非全图拉边。

---

## 第 8 章：中文 Cross-Encoder 重排序与 CPU 极致性能工程（`reranker.py`）

源码入口：[src/retrieval/reranker.py](../src/retrieval/reranker.py)

### 8.1 模型替换、语种护栏与“双重 Sigmoid 压缩”隐蔽陷阱修复

- **从纯英文迁移至真实中文大模型**：早期默认模型 `ms-marco-MiniLM-L-6-v2` 词表仅 30,522 个英文词条，面对中文输入几乎全部映射为 `[UNK]`。现全链路已预置并切换为 **`models/bge-reranker-base`**（基于 `XLMRobertaForSequenceClassification` 架构的多语言/中文联合打分模型），并补充 `supports_text()` 语种护栏：若人为配置为纯英文 `ms-marco-*` 处理包含汉字的输入，显式告警降级而非吐出垃圾乱序分。
- **修复“双重 Sigmoid”打分失真问题**：在真机测试中发现，新版 `sentence_transformers.CrossEncoder('models/bge-reranker-base')` 内部已原生挂载 `activation_fn = torch.nn.Sigmoid()`，直接输出 `[0.0, 1.0]` 空间概率（实测中文正样本 `0.999964`、无关负样本 `0.000037`）。若重排代码再对其套用一层 `_sigmoid(val)`，会把负样本 `0.000037` 压缩抬升为 $\frac{1}{1 + e^{-0.000037}} \approx 0.5000$，导致 `reranker_threshold = 0.25` 拒答门禁彻底失效！
  - 修复方案：`Reranker.rerank()` 直接保留并透传 `CrossEncoder` 原始校准概率分（仅按 `min_score=0.25` 门禁过滤）；封装静态方法 `Reranker.normalize_scores()` 通过反射 `type(cross_encoder.activation_fn).__name__ == "Sigmoid"` 智能判别是否需要追加 Sigmoid（兼顾返回原始未激活 logits 的测试替身）。

### 8.2 CPU 上将 20 并发 P95 从 10,108ms 压降至 2,433.5ms 的工程实践

在部门级纯 CPU 环境启用真机 `BAAI/bge-reranker-base`（2.78 亿参数 XLM-R 模型）压测 20 并发请求时，最初实测 **`P95 = 10,108.87 ms`**（远超 `2,500 ms` SLO）。通过逐层剖析定位了四重瓶颈并依次根除：

| 演进阶段 | 瓶颈定位实测数据 | 实施的工程优化措施 | 20 并发实测 `P95` |
| --- | --- | --- | --- |
| 基线版本 | 20 并发全部 Thread 挤进未经限流的 `RecognitionMemoryFilter`（无锁并发引发 `20×14` OpenMP 线程核间震荡）+ 全并发阻塞单推理锁 + 400 字符 `max_length=512` FP32 推理 | 复现定位基准，单条未命中耗时高达 `~4.36 s` | **`10,108.87 ms`** |
| 优化阶段 1 | 将 `RecognitionMemoryFilter` 路由到线程安全锁与缓存、开启 PyTorch `onednn` 动态 INT8 量化 (`torch.ao.quantization.quantize_dynamic`)、读写分离缓存锁（命中缓存线程毫秒放行） | 4 个未命中请求仍在单个 `_predict_lock` 后排队串行（`4 × ~630ms + 1.4s 队列`） | **`4,255.94 ms`** |
| 优化阶段 2 | 取消 CPU 检索端 Stage-1 重复 Cross-Encoder 阻塞（PPR 后再单阶段全量精排）、`max_seq_length=128`、150 字符紧凑截断、实现 `predict_pairs()` **15ms 单飞动态微批聚合** | 并发请求被合并批处理，仅剩少许长短不一文本的 Padding 浪费与批量尾部争抢 | **`2,716.59 ms`** |
| **终版定稿** | 微批窗口调优为 **25ms 并发合并** + **按 `(query + text)` 长度分桶排序后小批 (`batch_size=8`) 推理** + CPU 短表精排上限 `max(top_n + 4, 12)` | 全并发总壁钟耗时 **`2,444.0 ms`**，命中+并发混合 100% 真 Cross-Encoder 零错率 | **`2,433.5 ms` (< 2500ms 达标)** |

**实测精度保真对比（`task-1105`）**：开启 `onednn` 动态 INT8 与 `max_seq_length` 收紧前，正负样本测试得分 `pos=0.99990, neg=0.00004`；开启后正负样本得分依然完全保持 **`pos=0.99990, neg=0.00004`**，实现零精度损失下近 4.2 倍的端到端并发吞吐跃升。

### 8.3 资深技术追问

**Q1：为什么长度分桶 + `batch_size=8` 比 `batch_size=32` 在并发微批下反而更快？**
- Transformer 注意力层计算复杂度与 Batch 内最大长度的平方成正比，且 CPU AVX2/VNNI 指令受制于 L2/L3 缓存容量。如果一个 24 条的并发微批中只要有 1 条长路径为 150 字符、其余 23 条只有 40 字符，直接 `batch_size=32` 推理会导致另外 23 条全部被 Pad 到最长长度做无效矩阵乘。按字符串长度升序排好序再按每批 8 条切片推理，短候选群可在 `< 150 ms` 内算完，大幅降低整体 FLOPs。

**Q2：对 CPU 端送入 `CrossEncoder` 的候选做 `max(top_n + 4, 12)` 截断，会破坏前端申请 `coarse_k >= 30` 宽粗召回池的意义吗？**
- 不会。`HybridSearchEngine.search(top_k=30)` 申请 `>= 30` 候选用在两件事上：① 足够宽的双路 Dense+BM25 RRF 交汇面与 PPR 图扩散种子池；② 经过 PPR 拓扑重加权和 Small-to-Big 父块汇聚后输出本身已经高度有序（Top 12–16 已经几乎囊括正确父块，实测 100 题 `answerable_recall = 1.0`, `overall_recall_at_10 = 0.9739`）。只将最值得精排的头部候选送给昂贵的 CPU 交互编码器，是在部门级单机 CPU 算力下“高召回率”与“亚两秒响应”之间的最优工程平衡点（GPU 或 TEI 服务部署下只需开启非 CPU 分支即可无损扩展）。

---

## 第 9 章：上下文重组织、真流式 SSE 与引用/忠实度双门禁（`query.py`, `deepseek.py`）

### 9.1 有效原文校验、全球视野多样化与 Prompt 防幻觉装配

`QueryPipeline.prepare_ask()` 在 Cross-Encoder 打分之后执行以下组装步骤：

1. **活跃版本溯源回查**：按重排后路径所携带的 `evidence_ids` 批量从 Neo4j 查询对应 `Chunk`，强制过滤 `coalesce(properties(c)['is_active'], true) = true`（确保 V1 已被逻辑停用的老旧内容绝不出现在引用源中），并剔除找不到活跃支撑块的路径。
2. **Global 路由轮询分散（`_diversify_for_global`）**：当 `intent == "global"` 时，按路径首溯源文档 `source_doc` 建桶做 Round-Robin 交替取数，防止单一高命中文档垄断整个上下文窗口。
3. **三段式结构化上下文拼装**：
   - 若为多轮对话，首段标注【对话上下文（仅用于消解指代，不作为证据）】防止模型把前轮助手猜测当成原文证据；
   - 若为综合题，插入【综合问题路由提示】引导对比多文档来源；
   - 拼接精排推理链摘要（`事实依据` / `图谱路径` + 对应 `[chunk_id]`）以及完整 `原文来源：`（截取 `context[:12000]` 注入 Prompt）。
4. **System Prompt 严谨语义约束（`DeepSeekAdapter._build_answer_messages`）**：明确要求“每条事实后必须引用完整 `[块ID]`”、“禁止引用路径序号或编造 ID”，且显式引入 **“开放世界假设提醒”**：`原文没有提到某种关系，不代表该关系不存在；不能将未说明的内容断言为否定事实`。

### 9.2 真 Token 级增量 SSE 流式通信架构

源码入口：[src/llm/deepseek.py](../src/llm/deepseek.py) `stream_answer()`、[src/pipeline/query.py](../src/pipeline/query.py) `stream_ask()`、[src/web/app.py](../src/web/app.py) `/api/ask/stream`

```mermaid
sequenceDiagram
    autonumber
    participant Client as "Web 前端 (SSE Reader)"
    participant Web as "FastAPI /api/ask/stream"
    participant QP as "QueryPipeline.stream_ask"
    participant LLM as "DeepSeekAdapter.stream_answer"

    Client->>Web: POST /api/ask/stream (question, session_id)
    Web->>Web: 短锁读取历史 + Rewrite Query (无锁释放)
    Web->>QP: stream_ask(rewritten_q, intent)
    QP->>QP: Step0 门禁 + HippoRAG 2 + Reranker
    QP-->>Web: yield ("sources", paths & active sources)
    Web-->>Client: event: meta & event: sources (LLM 未首字输出前即达前端)
    Web->>LLM: requests.post(..., stream=True)
    loop OpenAI chunk data stream
        LLM-->>QP: 解析 delta.content 并立即 yield piece
        QP-->>Web: yield ("delta", {text})
        Web-->>Client: event: delta (真实逐字逐片渲染)
    end
    QP->>QP: 流结束后运行 _verify_citations() & _verify_faithfulness()
    Web->>Web: 短锁保存轻量索引至 SQLite + 完整 JSON 落盘 DATA/turns/
    Web-->>Client: event: done (含最终校验结果 / claims / metrics)
```

### 9.3 引用校验与核心 Claim 语义忠实度双门禁（Fail-Closed）

所有问答输出在最终交付前，必须通过 `QueryPipeline._finalize_answer()` 内置的两道后置护栏（可配置 `retrieval.faithfulness_check: true`）：

1. **段落级宽容引用核查（`_verify_citations`）**：
   - 将回答按段落和句末标点切分抽取每句陈述的显式 `[id]`。
   - **零容忍红线**：出现任何不在本次检索 `sources` 集合内的未知 ID（`fake_id`），或存在完全没有任何合法引用的正文段落，立即 fail-closed 拦截返回 `ErrorCode.CITATION_MISSING`。
   - **段落尾部集中引用宽容**：若一段末尾集中标注了合法 `[chunk_id]` 且本段无任何非法伪造 ID，同段前导铺垫短句可合理继承该段引用集合（避免传统按逐句严格卡死误杀流畅写作）。
2. **忠实度与数值矛盾门禁（`_verify_faithfulness`）**：
   - **第一关（定量数值/单位一致性检验）**：使用正则提取声明中的所有带单位物理数值（`\d+(?:\.\d+)?\s*(?:ms|mpa|kpa|%|℃|mv|api|md|g/cm3)`），逐个强制校验其是否在对应引用源原文中真实存在（例如原文是 `33ms`，若模型幻觉生成了带着正确 `[c_nmr]` 的 `99ms`，立即拦截为 `"数值阈值与引用原文不一致"`）。
   - **第二关（实质长句语义重合门禁）**：跳过长度为 12 字以内且不含标点的纯过渡短句（如`"首先看岩性条件。"`），对实质陈述抽取 ASCII 技术词、带单位数值及**连续汉字 2-gram 词元**（避免整句被当作单长中文 token 逃避检测），若与引用原文重合词元为 `0` 或覆盖率 `< 8%`（且 token `>= 8`），判定 `"陈述关键术语与引用原文依据不符"` 并 fail-closed 拒答。

### 9.4 资深技术追问

**Q1：真流式输出 `delta` 已经实时吐给前端了，如果最后 `done` 阶段触发了忠实度或引用拦截怎么办？**
- 流式体验的目标是把首字响应（TTFT）从几秒压到百毫秒级并提前显示溯源参考区（`event: sources` 在模型吐字前已抵达前端）；而严谨核验必须在完整回答闭合后才能对齐全部段落引用关系与数字阈值。本系统采取“前吐增量 + 尾包权威判决”模式：`event: done` 事件中明确附带 `retrieval_status`（`ok` / `citation_missing` / `faithfulness_failed`）、覆盖后安全文案以及逐条 `claims` 核查数组；前端收到拦截状态的 `done` 包后，将消息气泡刷新为安全提示并亮出失败原因告警，既兼顾流畅交互又守住零无据幻觉底线。

**Q2：为什么只靠正则 2-gram 与数值检测就能拦截典型幻觉，而不调用第二遍 NLI/LLM Critic 模型打分？**
- 这也是部门级纯 CPU 与成本约束下的精准权衡：若在每条问答尾部再额外阻塞调用一次大模型做 NLI Judge，会让原本 1–2 秒的响应延迟直接翻倍，并消耗双倍 API 成本。规则级 **单位数值硬校验 + 中文 2-gram 关键词重合并集检测** 能在 `< 1 ms` 内存开销内 100% 精准拦截工程领域最致命的两类高发幻觉（带真引用号篡改参数值 + 完全脱离引用原文编造跨行业胡言），已在 16 条对抗性黄金集 `test_claim_golden_set` 上验证通过；更高语义隐喻级 NLI 裁判留待 Gate C 异步或 GPU 微服务拓展。

---

## 第 10 章：Gate B 实测验收基线与 Gate C 企业级演进边界

### 10.1 部门级 Gate B 全量实测汇总（2026-11-27 最后一次改动后实跑）

详尽冻结标准与全部原始日志见 [待补全项严格验收标准与修复归档.md](./待补全项严格验收标准与修复归档.md)。

| 验证维度 | 验收脚本 / 工具 | 实测核心指标 | 验证环境真实性说明 |
| --- | --- | --- | --- |
| 全模块单元测试 | `python -m unittest discover -s tests -p "test_*.py"` | **`85 / 85` 全部通过（`39.753s`）** | 覆盖配置校验、OCR、Chunker、EDC、Web 锁与忠实度全合约 |
| 100 题端到端基准 | [eval_gate_b_100q.py](../tests/eval_gate_b_100q.py) + [golden_dataset_100.json](../tests/golden_dataset_100.json) | 140 次查询耗时 `138.69s`：**`Recall@10 = 0.9739`**（单/多/表 `1.0`，多轮 `0.95`）、**`Abstain Accuracy = 1.0`**（25/25 域外全拒答）、**`Citation Precision = 1.0`**、**`Faithfulness = 1.0`** | 真实 Neo4j 5.26 + 真实 MiniLM-L12-v2 + 真实 `BAAI/bge-reranker-base`；为保证无外网波动可复现，末端答句合成使用受控只读原文的确定性 `GroundedEvalLLM` |
| Web 20 并发与全功能集成 | [gate_b_final_acceptance.py](../tests/gate_b_final_acceptance.py) | 2nd `/readyz = 11.84 ms`；真流式 SSE `['meta', 'sources', 'delta', 'delta', 'done']`；20 并发 **`wall_ms=2444.0, P95=2433.5ms < 2500ms`**、`pipeline_inits=1`、`error_rate=0.0%`；原子 `PUT` V1→V2 + `DELETE` 零残留 GC PASS | 真实 FastAPI + SQLite + Neo4j + 真实 `BAAI/bge-reranker-base` (`cross_encoder`) |
| 20 次进程强杀恢复 | [real_ingestion_kill_recovery.py](../tests/real_ingestion_kill_recovery.py) | 20 次覆盖全 6 阶段强杀后续跑图谱 SHA256 与基线 100% 一致 (`hash=5e31009a860f`) | 真实子进程 `proc.kill()` 强杀 + Neo4j 实际入库恢复 |
| 检索与生命周期对比 | [benchmark_module4_retrieval.py](../tests/benchmark_module4_retrieval.py) & [real_module5_neo4j_acceptance.py](../tests/real_module5_neo4j_acceptance.py) | Module 4 HippoRAG 2 `Recall@5=1.0`, `Recall@10=1.0`, `MRR@10=0.8917`（基线 `Recall@10=0.75`）；Module 5 跨文档同义召回 PASS，删档巡检悬空/孤立均为 `0` | 真实 Neo4j 5.26 + 真实本地 MiniLM 模型 |
| PDF OCR 表格端到端 | [real_pdf_ocr_table_acceptance.py](../tests/real_pdf_ocr_table_acceptance.py) | 2 页全栅格表格 PDF `elapsed_sec=2.154`，重建 Markdown 表；30 个 HTML 切分块 100% 续表头；加密 PDF 抛 `InputError` | 本机真实 `C:\Program Files\Tesseract-OCR\tesseract.exe` (`v5.5.3`, `eng`) |
| 前端产物构建 | `npm.cmd --prefix web run build` | `15.70s` 零报错生成 `web/dist/` | Vite + React + ECharts/GraphNetwork |

### 10.2 当前部门级（Gate B）vs 远期企业级（Gate C）演进边界

| 维度 | 当前部门级实现（Gate B 已交付） | 远期企业级规划（Gate C 边界） |
| --- | --- | --- |
| **身份与数据权限** | 单租户/项目级通过 Neo4j `graph` 字段做逻辑隔离；Manifest 预留 `tenant_id` | OIDC / JWT 统一认证、RBAC 角色权限、**检索前 Pre-filtering ACL 权限下推**与敏感 PII 自动脱敏 |
| **任务队列与存储** | FastAPI 进程内线程池 + 本地 SQLite WAL + `DATA/turns/` 外部文件仓 | Redis + Arq/Celery 分布式多 Worker 任务队列与 PostgreSQL 共享状态库 |
| **模型推理架构** | 同进程线程安全单例缓存 + CPU INT8 动态微批聚合 | 独立 **TEI（Text Embeddings Inference）/ vLLM** 推理微服务集群 + GPU 加速（支持零延迟全量 `bge-reranker-v2-m3` 8k 长窗口重排） |
| **可观测与运维** | 结构化 JSON Trace 日志 + `/readyz` 四项实时探针 + LLM 连续失败熔断 | OpenTelemetry 全链路分布式追踪、Prometheus `/metrics` 大盘与 KMS 密钥自动轮换 |

---

## 第 11 章：资深 RAG 工程师架构评审高频追问速查表

1. **为什么不做纯 Vector RAG，也不把所有内容都抽成二元 SPO 三元组？**
   - 纯 Vector RAG 丢跨文档多跳与缩写同义联通；纯 SPO 三元组丢定量门槛与前提条件。本项目用 **`Child Chunk` 管语义精准匹配 + `HyperFact` 锁死条件阈值与共现关系 + `Parent Chunk` 保全完整原文 + `PPR` 游走补全多跳**，各司其职。
2. **子块窗口明明只有 128 tokens，加了章节面包屑怎么防信息被静默截断？**
   - 通过 `tokenizers` 真实加载模型 `tokenizer.json` 精确扣除面包屑占用的 `prefix_tokens`，动态下压正文预算（`100 - prefix`），确保 100% 子块含前缀不超过 128 tokens。
3. **遇到同名异类实体（如 `砂岩(岩石)` 与 `砂岩(储层)`）或词面相似上下位词（如 `砂岩` vs `细砂岩`），怎么避免图谱合并污染？**
   - 实体主键使用 `entity_id = sha256(type + name)[:16]` 隔离；`SynonymEdgeEngine` 按 `canonical_type` 严格分桶；用 `_is_modifier_subsumption()` 拦截后缀上下位词不准高向量直连，强交带原文/邻域上下文的 LLM 区分 `same_entity` 与 `is_a`；同义边采用**非破坏性 `[:SYNONYM_OF {run_id}]`**，随时可撤回。
4. **如果在库已有旧固定名向量索引时开启了 `versioned_index: true`，为什么查询没直接报 `INDEX_NOT_READY`？**
   - 因为 Neo4j 5.x 同 `(Label, property)` 只能建 1 个向量索引。`VectorIndexManager` 既兼容复用同 Schema 且维度匹配的已有索引，又提供 `migrate-indexes --drop-legacy` 先删旧名索引再原生重建版本化索引的平滑迁移路径。
5. **文档更新 V2 如果抽取到一半崩溃，用户在线查询会中断吗？**
   - 不会。`replace_document()` 先写 `is_active=False` 的 V2 并在全部向量索引就绪后单事务原子翻转 V1/V2 标记；如果 V2 任一环节抛出异常，V1 仍保持 `is_active=True` 对外提供 100% 完好服务。
6. **并发 20 个用户同时提问，CPU 上跑 2.78 亿参数的 `BAAI/bge-reranker-base` 怎么做到 `P95 < 2.5s`？**
   - 四重组合拳：① 避免 Stage-1 事实滤波与 Stage-2 精排重复在 CPU 上阻塞运行 Cross-Encoder；② 开启 `onednn` 动态 INT8 量化与 `max_seq_length=128`；③ 读写锁分离 LRU 缓存（热缓存请求毫秒放行不排队）；④ 25ms 动态并发微批聚合 + 长度分桶 `batch_size=8` + 跨线程单飞去重。
7. **遇到知识库外的问题（例如问“2025年东京米其林三星餐厅榜单”），系统怎么确保不胡说？**
   - 校准后的 `reranker_threshold = 0.25` 依托 `bge-reranker-base` 原生 Sigmoid 概率（无关负样本得分低至 `~0.00004`）会在进入 LLM 前直接触发 `RETRIEVAL_FILTERED` 拒答保护（实测 25 题域外拒答率 `100%`）。
8. **就算召回了真片段，大模型强行“挂着合法 `[chunk_id]` 却把 33ms 改成 99ms”怎么拦截？**
   - `_finalize_answer()` 尾门中的 `_verify_faithfulness()` 会逐一抽取回答中的所有带单位物理量，校验是否真实存在于对应的引用源块原文里，同时对非短过渡句校验中文 2-gram 术语覆盖率，发现矛盾立即 fail-closed 拦截。
