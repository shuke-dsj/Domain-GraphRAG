# 领域GraphRAG

**领域GraphRAG** 是一个面向工程与石油测井等垂直领域文档的部门级知识图谱增强问答（GraphRAG）系统。系统融合 **Contextual 父子分块 + HyperFact 多元事实超边 + EDC 规范化 + HippoRAG 2 双路检索与本地稀疏 PPR + 中文 Cross-Encoder 精排 + 非破坏性 `[:SYNONYM_OF]` 同义边**，并提供支持实时 SSE 流式问答、`/healthz`/`/readyz` 就绪探针与文档原子 GC 的前后端工作台。

---

## 核心架构与工程能力

![领域GraphRAG 系统架构](docs/architecture.png)

- **文档分块、OCR 公式清理与表格保护**：基于真实本地 Tokenizer 计数，构建带 `[文档 | 章节]` 面包屑的 Contextual 父块与子块（子块默认 100 token 对齐 128 窗口模型）；支持 Markdown 管道表、HTML `<table>` 与空白对齐纯文本表的表头自动续写；`pdf_ocr_extract.py` 支持扫描件坐标版面分析自动重建表格、加密 PDF 拦截及入库前 OCR 数学定界符/符号规整（`_normalize_ocr_math_and_symbols`）。
- **并发受控抽取与符号噪声防御**：`IngestionPipeline` 已启用 `max_concurrent` 多线程抽取（`DeepSeekAdapter` 采用线程隔离指标、限流信号量、Jitter 退避、401/403 精准鉴权映射与连续失败熔断），结合 `pyahocorasick` 术语边界标记、HyperFact（`:Fact` + `qualifiers`）、EDC 后置规范化、孤立公式符号/图号噪声实体过滤（`_is_noise_symbol_entity`）与 1 次 `LLM_SCHEMA_ERROR` 自动修复重试。
- **Manifest 2.0 与生命周期原子管理**：基于字符偏移哈希生成父子 `chunk_id`（无数组下标依赖），落盘含 `tenant_id / doc_version / reranker_model / outputs_checksum` 的 `manifest.json` 支持全阶段断点续跑；支持 V1→V2 `is_active` 单事务原子替换与一键 `DELETE /api/documents/{job_id}` 零残留图谱 GC。
- **HippoRAG 2 双路检索 + 滑窗重排 + 双门禁**：Contextual Chunk + Fact 双路向量与中英混合 BM25 融合（版本化向量索引默认开启），经 `RecognitionMemoryFilter` 去噪与 `scipy.sparse` 内存稀疏 PPR 多跳扩散后，汇入宽粗召回池并由本地中文 `BAAI/bge-reranker-base`（`max_seq_length=256` + 基于 query 词元的证据滑窗精排）打分，随后结合上下文扩展配额与原文引用 + 数值/语义忠实度双门禁完成可信生成。
- **高并发 Web 服务与模块化工程工作台**：按 `session_id` 分片会话锁（锁外并发推理）、配置指纹感知单例、SQLite WAL + 对话/上传载荷外置、`POST /api/ask/stream` 真 token 级 SSE、多轮 `rewrite_query` + `local/global` 意图路由；前端重构为五模块 React + Vite 工作台（文档管理 / 知识问答 / 知识图谱与路径探索 / 同义治理回滚 / 系统状态探针），对话工作台支持左右栏独立收起展开、拖拽动态调节分栏比例、点击 `[chunk_id]` 胶囊直达定位，以及 KaTeX 公式与 HTML `rowspan`/`colspan` 表格渲染。

---

## 快速开始

### 1. 准备运行环境
- Python 3.10+、Node.js / npm、Neo4j 5.x（本地已验证 Neo4j Community 5.26.34）
- 本地 CUDA 可选，默认使用 CPU PyTorch

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
npm --prefix web install
```

### 2. 配置密钥与预下载模型

```powershell
Copy-Item .env.example .env
# 在 .env 中填写 LLM_API_KEY、NEO4J_USER、NEO4J_PASSWORD 等敏感凭据
.\.venv\Scripts\python src/download_model.py
```

默认下载模型至 `models/`：
- 嵌入模型：`models/paraphrase-multilingual-MiniLM-L12-v2`（128 窗口，配合默认 100 token Contextual 子块）
- 中文重排序模型：`models/bge-reranker-base`（`BAAI/bge-reranker-base`）

### 3. 启动 Web 工作台与命令行

```powershell
# 构建前端并启动 FastAPI
npm --prefix web run build
.\.venv\Scripts\python -m uvicorn src.web.app:app --host 127.0.0.1 --port 8000

# 命令行入库（单文件 / 批量目录含 batch_manifest.json / --replace 原子替换）
.\.venv\Scripts\python main.py ingest -f "examples/工程知识示例.md" --skip-resolution
.\.venv\Scripts\python main.py ingest --text_dir output/text --source "document_name"
.\.venv\Scripts\python main.py ingest -f "examples/工程知识示例.md" --replace

# 命令行问答 / 版本化索引迁移 / 同义边回滚
.\.venv\Scripts\python main.py query -q "砂岩为什么可以作为储层岩石？" -v
.\.venv\Scripts\python main.py migrate-indexes
.\.venv\Scripts\python main.py rollback-synonyms --run-id <run_id>
```

---

## 测试与门禁验收

```powershell
# 全量契约单测与前端单测 / 类型检查 / 构建验证
.\.venv\Scripts\python -m unittest discover -s tests -p "test_*.py" -v
npm --prefix web test
npm --prefix web run typecheck
npm --prefix web run build

# 真实 Neo4j 5.26 + 真实中文 Reranker 综合验收
.\.venv\Scripts\python tests/eval_gate_b_100q.py
.\.venv\Scripts\python tests/gate_b_final_acceptance.py
.\.venv\Scripts\python tests/real_ingestion_kill_recovery.py
.\.venv\Scripts\python tests/real_pdf_ocr_table_acceptance.py
```

> 安全边界：当前系统面向**部门级可信内网部署（Gate B）**；多租户 OIDC/JWT + Neo4j Pre-filtering ACL + Redis/Celery 分布式队列归属 Gate C 远期规划。
