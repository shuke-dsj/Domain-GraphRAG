# Batch 2（P1：`FE-07` ~ `FE-10`）前端改造金标准验收归档报告

> **归档时间**：2026-11-28  
> **验收结论**：**全部通过（G1 构建静态 + G2 14 项后端契约 + G3 9 文件 13 项 Vitest 单测 + G4 Batch 1 & Batch 2 双套 Playwright 真实浏览器 E2E 全绿，退出码 `0`）**

---

## 一、核心改造清单与文件映射

### 1.1 后端图谱与同义治理薄封装扩展（[`src/web/app.py`](file:///d:/GraphRAG-neo4j-main/src/web/app.py)）
- **升级 `GET /api/graph/overview`**：节点补充 `canonical_type` 与 `context_definition`；边补充 `edge_kind`（`RELATES`/`IS_A`/`SYNONYM_OF`）、`weight`、`confidence`、`run_id`。
- **升级 `GET /api/graph/node`**：补充 `canonical_type`、`context_definition` 及关联活跃 `HyperFact`（解析 `qualifiers_json` 为结构化工况键值对表 `hyperfacts`）。
- **升级 `GET /api/graph`**：支持 `depth=1..3` 跳数与 `entity_type` 按类型检索。
- **新增 `GET /api/graph/path`**：封装 [`AtomicTools.find_shortest_path`](file:///d:/GraphRAG-neo4j-main/src/retrieval/atomic_tools.py#L47-L77) 提供 1~4 跳双实体最短路径推理及路径证据 Chunk 召回。
- **新增 `GET /api/governance/overview`**：聚合激活领域术语配置、`resolution_review_queue.json`、`polysemy_alerts.json`、`candidate_terms.json` 与 Neo4j 按 `run_id` 分组的生效 `SYNONYM_OF`/`IS_A` 批次。
- **新增 `POST /api/governance/review`**：支持灰区候选批准写入（生成独立可回滚 `manual_*` `run_id`）或驳回保持独立。

### 1.2 前端模块升级（`FE-07` ~ `FE-10`）
- **FE-07 异构超图画布零重建与检查器升级**（[`graphStyle.js`](file:///d:/GraphRAG-neo4j-main/web/src/features/graph/graphStyle.js) + [`GraphNetwork.jsx`](file:///d:/GraphRAG-neo4j-main/web/src/features/graph/GraphNetwork.jsx) + [`GraphWorkspace.jsx`](file:///d:/GraphRAG-neo4j-main/web/src/features/graph/GraphWorkspace.jsx)）：
  - `VisNetwork` 实例挂载期创建一次，后续过滤、点选、路径高亮与增量展开均通过 `DataSet.update/remove` 差量同步，`<canvas>` DOM 实例恒定不重建（验收过程中同时顺带定位并修复了 `GraphWorkspace` 因依赖整个 `details` 对象导致选节点重拉概览的隐藏 Bug）。
  - 实体按 `canonical_type` 映射调色板着色并配类型筛选 Chips；三类边视觉分层（`RELATES` 实线、`SYNONYM_OF` 琥珀虚线、`IS_A` 靛蓝点划线）；检查器展示 `entity_id`、`context_definition` 与 `HyperFact.qualifiers` 表格。
- **FE-08 渐进展开与 A↔B 最短路径推理器**（[`GraphWorkspace.jsx`](file:///d:/GraphRAG-neo4j-main/web/src/features/graph/GraphWorkspace.jsx)）：
  - 支持 `1/2/3` 跳搜索、邻域增量合并展开，以及 A↔B 最短路径探查（高亮路径链并逐跳展示关系与原文，无连通路径给出明确提示）。
- **FE-09 本体与同义治理工作室**（[`GovernancePage.jsx`](file:///d:/GraphRAG-neo4j-main/web/src/features/governance/GovernancePage.jsx) + [`App.jsx`](file:///d:/GraphRAG-neo4j-main/web/src/App.jsx)）：
  - 上线独立「同义治理」工作台：按 `run_id` 撤回（对接 `POST /api/synonyms/rollback`）、灰区人工复核、一词多义冲突雷达、以及 AC 自动机候选新词勾选导出合法 `terminology:` YAML。
- **FE-10 分级探针矩阵**（[`StatusPage.jsx`](file:///d:/GraphRAG-neo4j-main/web/src/features/status/StatusPage.jsx)）：
  - 上线 `entity` / `chunk` / `fact` 三类版本化向量索引矩阵表及 `503 INDEX_DIMENSION_MISMATCH` / `INDEX_NOT_READY` 故障警示与修复引导。

---

## 二、四层金标准全量验收结果（于最终代码定稿后实测通过）

| 门禁 | 执行内容 | 实测输出摘要 | 状态 |
|---|---|---|---|
| **G4-Batch2** | `node web/e2e/batch2.spec.mjs`（Edge + Real Vite Dev Server） | **`G4 Batch 2 Playwright E2E PASSED (Canvas preserved, Path Finder, Governance, /readyz 503 all green)!`** | **PASS** |
| **G4-Batch1 回归** | `node web/e2e/batch1.spec.mjs` | **`G4 Playwright E2E Gold-Standard PASSED (All assertions green, 0 console/page errors)!`** | **PASS** |
| **G3 Vitest 单测** | `npm.cmd test` | **`Test Files 9 passed (9), Tests 13 passed (13)`**，耗时 `2.38s`（新增 `graphStyle`、`GovernancePage`、`StatusPage` 测试） | **PASS** |
| **G1 构建与静态** | `npm.cmd run build` + Python 扫描 | `1860 modules transformed`，产物含独立分包 `vis-network-BKI5HHhI.js` (`691.54 kB`) 与 `index-DOFL9mfI.js` (`402.15 kB`)，耗时 `3.09s`；`window.confirm`/`alert` = `0`，单行 >140 字符 = `0` | **PASS** |
| **G2 后端契约** | `.venv\Scripts\python.exe -m unittest`（`test_api` + `test_module6` + `batch1` + `batch2`） | **`Ran 14 tests in 7.271s - OK`** | **PASS** |

---

## 三、下一步建议（Batch 3 收口）

Batch 1（P0）与 Batch 2（P1）已完成全部落地与回归。剩余 **Batch 3（P2）**：
- `FE-06`：后端新增 `POST /api/documents/upload`（`multipart/form-data` 支持 `.pdf` 上传并调度后台 OCR + 表格抽取入库流水线）与前端拖拽 Dropzone + 客户端前置校验；
- 全量 TypeScript 严格模式（`tsconfig.json` + `tsc --noEmit`）与端到端收口归档。
