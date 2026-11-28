# Batch 1（P0：`FE-01` ~ `FE-05`）前端改造金标准验收归档报告

> **归档时间**：2026-11-28  
> **验收结论**：**全部通过（G1 构建静态门禁 + G2 后端契约门禁 + G3 Vitest 单测门禁 + G4 Playwright 真实浏览器 E2E 金标准全绿）**

---

## 一、核心改造清单与文件映射

### 1.1 后端契约加固与薄封装接口（[`src/web/app.py`](file:///d:/GraphRAG-neo4j-main/src/web/app.py)）
- **CORS 与 Trace 透传**：`CORSMiddleware` 新增 `PATCH` 方法并暴露 `X-Trace-ID` 响应头；请求上下文自动绑定 `request.state.trace_id`。
- **统一结构化异常**：新增 `@app.exception_handler(GraphRAGError)`，统一输出 `error_code`、`detail`、`message`、`retryable`、`trace_id`。
- **新增会话重命名接口**：`PATCH /api/sessions/{session_id}`（支持标题校验与 404/422 边界）。
- **新增文档 Manifest 质检接口**：`GET /api/documents/{job_id}/manifest`（返回 `manifest.json`、活跃 `Chunks`/`Facts` 计数及含 `section_path`/`contains_table` 的分块预览）。
- **文档 V1→V2 原子替换异步扩展**：`PUT /api/documents/{job_id}` 新增 `async_mode=true` 参数返回 `202 Accepted` 后台执行切换与清理；保持默认同步 `200 OK` 向后兼容现有验收测试。
- **SSE 流式协议加固**：`POST /api/ask/stream` 补充 `Cache-Control: no-cache` 与 `X-Accel-Buffering: no` 响应头；`done` 载荷补传 `raw_answer` 与 `reranker_error`；`event_iter()` 捕获流中途异常并下发标准 `event: error` 帧。

### 1.2 模块化前端架构（[`web/src/`](file:///d:/GraphRAG-neo4j-main/web/src/)）
已彻底移除旧版压缩版 `Workspaces.jsx`、`GraphNetwork.jsx`、`style.css`，按职责拆分为：
- **开发代理与打包配置**（[`web/vite.config.js`](file:///d:/GraphRAG-neo4j-main/web/vite.config.js)）：补齐 `/readyz` 与 `/healthz` 代理；`manualChunks` 独立拆分 `vis-network`；集成 Vitest `jsdom` 测试配置。
- **FE-01 通信与错误底座**（[`web/src/api/`](file:///d:/GraphRAG-neo4j-main/web/src/api/) + [`ErrorBoundary.jsx`](file:///d:/GraphRAG-neo4j-main/web/src/components/ErrorBoundary.jsx) + [`ConfirmDialog.jsx`](file:///d:/GraphRAG-neo4j-main/web/src/components/ConfirmDialog.jsx) + [`Toast.jsx`](file:///d:/GraphRAG-neo4j-main/web/src/components/Toast.jsx)）：16 类 `ErrorCode` 中文诊断引导与差异化重试、16 位 hex `X-Trace-ID` 复制、全站去除 `window.confirm/alert`、顶栏 `/readyz` 健康指示灯（[`App.jsx`](file:///d:/GraphRAG-neo4j-main/web/src/App.jsx)）。
- **FE-02 可中断真流式状态机与会话管理**（[`sse.js`](file:///d:/GraphRAG-neo4j-main/web/src/api/sse.js) + [`ChatWorkspace.jsx`](file:///d:/GraphRAG-neo4j-main/web/src/features/chat/ChatWorkspace.jsx) + [`useAutoScroll.js`](file:///d:/GraphRAG-neo4j-main/web/src/hooks/useAutoScroll.js) + [`SessionList.jsx`](file:///d:/GraphRAG-neo4j-main/web/src/features/chat/SessionList.jsx)）：跨 UTF-8 字节边界拆包重组、`AbortController` 停止生成与切会话隔离、上滑保护不抢焦点、会话过滤与重命名。
- **FE-03 GFM Markdown 与行内引用跳源**（[`MarkdownAnswer.jsx`](file:///d:/GraphRAG-neo4j-main/web/src/components/MarkdownAnswer.jsx) + [`EvidencePanel.jsx`](file:///d:/GraphRAG-neo4j-main/web/src/features/chat/EvidencePanel.jsx)）：GFM 表格渲染、合法 `[chunk_id]` 胶囊悬停预览与点击定位高亮（伪造 `[fake_xx]` 不渲染胶囊）、`section_path` 与 `contains_table` 来源卡片。
- **FE-04 双门禁可信度审计视图**（[`ClaimsAuditPanel.jsx`](file:///d:/GraphRAG-neo4j-main/web/src/features/chat/ClaimsAuditPanel.jsx)）：覆盖 6 类 `retrieval_status` 徽章、逐条 `claims` 核查清单、`raw_answer` 默认折叠警示对比、以及 `resolved_query`/`intent`/`reranker_degraded`/`metrics` 耗时条。
- **FE-05 文档生命周期中心**（[`DocumentsPage.jsx`](file:///d:/GraphRAG-neo4j-main/web/src/features/documents/DocumentsPage.jsx) + [`ReplaceVersionModal.jsx`](file:///d:/GraphRAG-neo4j-main/web/src/features/documents/ReplaceVersionModal.jsx) + [`ManifestDrawer.jsx`](file:///d:/GraphRAG-neo4j-main/web/src/features/documents/ManifestDrawer.jsx) + [`useDocumentPolling.js`](file:///d:/GraphRAG-neo4j-main/web/src/hooks/useDocumentPolling.js)）：严格条件轮询、6 步流水线进度、V1→V2 原子替换弹窗、5 项 `gc_report` 精确展示与 Manifest 2.0 抽检抽屉。

---

## 二、四层金标准验收实测结果

以下结果全部在最终代码落盘后执行统一验证流水线取得（命令退出码均为 `0`）：

| 门禁 | 执行命令 / 脚本 | 实测输出摘要 | 状态 |
|---|---|---|---|
| **G1 构建与静态规范** | `npm.cmd run build` + Python 源码扫描 | `1858 modules transformed`；独立分包 `vis-network-BKI5HHhI.js` (`691.54 kB`) 与 `index-DXOOj-sI.js` (`380.38 kB`)，耗时 `11.73s`；`window.confirm`/`alert` 残留 = `0`；单行 > 140 字符违规 = `0` | **PASS** |
| **G2 后端契约与回归** | `.venv\Scripts\python.exe -m unittest tests/test_api.py tests/test_module6_contracts.py tests/test_web_batch1_contracts.py` | **`Ran 11 tests in 8.278s - OK`**，覆盖既有 API 回归及全部 Batch 1 新增/加固契约 | **PASS** |
| **G3 Vitest 组件与状态机单测** | `npm.cmd test`（`web/src/test/*.test.*`） | **`Test Files 6 passed (6), Tests 9 passed (9)`**，覆盖 16/16 `ErrorCode`、1/3 字节拆包 UTF-8 SSE 重组、Abort、`[chunk_id]` 胶囊、6 态门禁与条件轮询 Fake Timers | **PASS** |
| **G4 Playwright 真实浏览器 E2E** | `node web/e2e/batch1.spec.mjs`（Edge + Real Vite Dev Server） | **`G4 Playwright E2E Gold-Standard PASSED (All assertions green, 0 console/page errors)`** | **PASS** |

### G4 逐项硬指标核销表

| 项目 | 实测金标准断言 | 结果 |
|---|---|---|
| `FE-01` | Vite `/readyz`、`/healthz` 返回 `application/json`；503 携带 `INDEX_DIMENSION_MISMATCH` 与 `X-Trace-ID: abcd1234ef567890`，无无效重试按钮且点击复制写入剪贴板一致 | PASS |
| `FE-02` | 中途点击「停止生成」中止流并显示 `已手动中止` 且恢复输入；切换会话零串台；用户上滑距底 `>80px` 后 8 次 `delta` 增量期间 `scrollTop` 变化为 `0px` | PASS |
| `FE-03` | GFM 表格正常渲染；合法 `[c_02]` 点击切换右侧 Tab 并高亮入视口；伪造 `[fake_99]` 未渲染为可点击胶囊 | PASS |
| `FE-04` | `faithfulness_failed` 展示 3 条论断（1 条 `failed`）、`raw_answer` 默认折叠点开含警示声明、`metrics` 显示 `总计 58.7ms` | PASS |
| `FE-05` | 进行中任务触发 `>=2` 次轮询，全部 `completed` 后静置 **10.2 秒** 内 `/api/documents` 请求数为 `0`；Manifest 抽屉、V1→V2 `PUT` 替换及 `gc_report` 5 项数字准确显示 | PASS |

---

## 三、下一步建议

Batch 1（P0）已全部按金标准验收通过并归档。可继续推进 **Batch 2（P1：`FE-07` ~ `FE-10`）**：
- `FE-07` / `FE-08`：超图画布 `DataSet` 无闪烁增量更新、实体类型分面筛选、三类边视觉分层、`HyperFact`/EDC 详情与 `A↔B` 最短路径推理器；
- `FE-09`：本体与同义治理工作室（批次同义回滚 `POST /api/synonyms/rollback`、灰区复核、一词多义冲突雷达、新词 YAML 导出）；
- `FE-10`：分级就绪探针三索引深度矩阵与全量 TypeScript 校验加固。
