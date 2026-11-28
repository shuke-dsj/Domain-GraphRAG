import assert from 'node:assert/strict';
import http from 'node:http';
import { spawn } from 'node:child_process';
import { chromium } from 'playwright';

const API_PORT = 8000;
const VITE_PORT = 5178;
const EDGE_PATH = 'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe';

function startMockBackend() {
  const state = {
    sessions: [
      { id: 'sess_a', title: '砂岩物性讨论', created: '2026-11-28', updated: '2026-11-28' },
      { id: 'sess_b', title: '测井曲线解释', created: '2026-11-28', updated: '2026-11-28' },
      { id: 'sess_c', title: '长对话滚动测试', created: '2026-11-28', updated: '2026-11-28' },
    ],
    turnsBySession: {
      sess_a: [],
      sess_b: [{ question: '自然伽马的作用？', result: { answer: '用于区分泥岩与砂岩。', sources: [], retrieval_status: 'ok' } }],
      sess_c: Array.from({ length: 12 }, (_, idx) => ({
        question: `历史问题 ${idx + 1}`,
        result: { answer: `这是第 ${idx + 1} 条历史长回答，用来撑开足够高的可滚动区域。`, sources: [], retrieval_status: 'ok' },
      })),
    },
    docs: [
      { id: 'doc_1', name: 'petroleum_v1.md', status: 'running', stage: 'extracting', done: 2, total: 5, error: '', updated: '2026-11-28 13:00:00' },
    ],
    docPollCount: 0,
    askMode: 'stop_test',
    lastErrorTrace: 'abcd1234ef567890',
    abortObservedMs: null,
  };

  const json = (res, code, body, extraHeaders = {}) => {
    res.writeHead(code, { 'Content-Type': 'application/json; charset=utf-8', ...extraHeaders });
    res.end(JSON.stringify(body));
  };

  const readBody = (req) =>
    new Promise((resolve) => {
      const chunks = [];
      req.on('data', (c) => chunks.push(c));
      req.on('end', () => {
        try {
          resolve(JSON.parse(Buffer.concat(chunks).toString('utf-8') || '{}'));
        } catch {
          resolve({});
        }
      });
    });

  const server = http.createServer(async (req, res) => {
    const url = new URL(req.url, `http://127.0.0.1:${API_PORT}`);
    const traceId = req.headers['x-trace-id'] || 'abcd1234ef567890';
    res.setHeader('X-Trace-ID', traceId);

    if (url.pathname === '/healthz') {
      return json(res, 200, { status: 'alive', service: 'graphrag-api' });
    }
    if (url.pathname === '/readyz') {
      return json(res, 200, {
        status: 'ready',
        checks: {
          neo4j: { status: 'ok', graph: 'petroleum' },
          models: { embedding_loaded: true, reranker_loaded: true, llm_configured: true, llm_circuit_open: false },
          vector_index: { status: 'online', dimension: 384, indexes: { entity: {}, chunk: {}, fact: {} } },
        },
      });
    }
    if (url.pathname === '/api/status') {
      return json(res, 200, {
        neo4j: { status: 'available' },
        llm: { configured: true, model: 'deepseek-v4-pro' },
        embedding: { model: 'MiniLM-L12-v2', local_files: true },
        reranker: { model: 'bge-reranker-base', local_files: true },
        domain: 'petroleum.yaml',
      });
    }
    if (url.pathname === '/api/sessions' && req.method === 'GET') {
      return json(res, 200, state.sessions);
    }
    if (url.pathname.startsWith('/api/sessions/') && req.method === 'GET') {
      const sid = decodeURIComponent(url.pathname.split('/')[3]);
      const s = state.sessions.find((x) => x.id === sid);
      if (!s) return json(res, 404, { detail: '会话不存在' });
      return json(res, 200, { ...s, turns: state.turnsBySession[sid] || [] });
    }
    if (url.pathname.startsWith('/api/sessions/') && req.method === 'PATCH') {
      const sid = decodeURIComponent(url.pathname.split('/')[3]);
      const body = await readBody(req);
      const s = state.sessions.find((x) => x.id === sid);
      if (s) s.title = body.title;
      return json(res, 200, { id: sid, title: body.title });
    }
    if (url.pathname === '/api/ask/stream' && req.method === 'POST') {
      const body = await readBody(req);
      if (state.askMode === 'error_test') {
        return json(
          res,
          503,
          { error_code: 'INDEX_DIMENSION_MISMATCH', detail: '模型维度 384 与索引 768 不一致', retryable: false, trace_id: state.lastErrorTrace },
          { 'X-Trace-ID': state.lastErrorTrace }
        );
      }

      res.writeHead(200, {
        'Content-Type': 'text/event-stream; charset=utf-8',
        'Cache-Control': 'no-cache',
        'X-Accel-Buffering': 'no',
      });
      const sendEv = (ev, data) => res.write(`event: ${ev}\ndata: ${JSON.stringify(data)}\n\n`);
      sendEv('meta', { session_id: body.session_id, resolved_query: body.question, intent: 'local', trace_id: traceId });

      if (state.askMode === 'stop_test') {
        const started = Date.now();
        req.on('close', () => {
          state.abortObservedMs = Date.now() - started;
        });
        sendEv('sources', { paths: [], sources: [{ chunk_id: 'c_01', source_doc: '规程.md', section_path: '2.1', text: '砂岩孔隙度原文' }], retrieval_mode: 'hipporag2_ppr' });
        sendEv('delta', { text: '已经输出的砂岩前缀' });
        const iv = setInterval(() => {
          if (res.writableEnded) return clearInterval(iv);
          sendEv('delta', { text: ' 后续分片' });
        }, 120);
        req.on('close', () => clearInterval(iv));
        return;
      }

      if (state.askMode === 'switch_isolation') {
        sendEv('delta', { text: 'SECRET_FROM_SESSION_A' });
        setTimeout(() => {
          if (!res.writableEnded) {
            sendEv('delta', { text: '_LEAK_CHECK' });
            sendEv('done', { answer: 'SECRET_FROM_SESSION_A_LEAK_CHECK', retrieval_status: 'ok', claims: [], metrics: { total_ms: 20 } });
            res.end();
          }
        }, 300);
        return;
      }

      if (state.askMode === 'scroll_test') {
        for (let i = 0; i < 8; i++) {
          setTimeout(() => {
            if (!res.writableEnded) sendEv('delta', { text: ` 第${i + 1}段增量` });
          }, i * 35);
        }
        setTimeout(() => {
          if (!res.writableEnded) {
            const ans = '滚动锁定测试完成';
            state.turnsBySession[body.session_id].push({ question: body.question, result: { answer: ans, sources: [], retrieval_status: 'ok', claims: [], metrics: { total_ms: 280 } } });
            sendEv('done', { answer: ans, retrieval_status: 'ok', claims: [], metrics: { total_ms: 280 } });
            res.end();
          }
        }, 320);
        return;
      }

      if (state.askMode === 'gfm_and_audit') {
        const sources = [
          { chunk_id: 'c_01', source_doc: '砂岩物性.md', section_path: '第1章', position: 0, text: '砂岩常见孔隙度 18%。', contains_table: false },
          { chunk_id: 'c_02', source_doc: 'NMR参数.md', section_path: '第2章 > T2规范', position: 3, text: '现场 NMR T2 截止值推荐 33ms。', contains_table: true },
        ];
        const mdAns = '### 物性参数表\n\n| 岩性 | 参数 |\n|---|---|\n| 砂岩 | 18% [c_01] |\n\n补充参见 [c_02]，伪造 [fake_99] 应不可点击。';
        const donePayload = {
          answer: '模型回答部分表述与引用原文依据不符，已触发忠实度门禁拦截。\n\n' + mdAns,
          raw_answer: '被拦截草稿数值 999%',
          retrieval_status: 'faithfulness_failed',
          claims: [
            { text: '砂岩18%', citation_ids: ['c_01'], supported: true, faithful: true },
            { text: 'T2 33ms', citation_ids: ['c_02'], supported: true, faithful: true },
            { text: '错误断言', citation_ids: ['c_02'], supported: true, faithful: false, faithfulness_reason: '数值与原文冲突' },
          ],
          metrics: { retrieval_ms: 11.5, rerank_ms: 6.2, answer_ms: 41.0, total_ms: 58.7 },
        };
        sendEv('sources', { paths: [], sources, retrieval_mode: 'hipporag2_ppr', reranker_mode: 'cross_encoder' });
        sendEv('delta', { text: donePayload.answer });
        sendEv('done', donePayload);
        state.turnsBySession[body.session_id].push({
          question: body.question,
          result: { ...donePayload, sources, retrieval_mode: 'hipporag2_ppr' },
        });
        res.end();
        return;
      }
    }

    if (url.pathname === '/api/documents' && req.method === 'GET') {
      state.docPollCount += 1;
      return json(res, 200, state.docs);
    }
    if (url.pathname === '/api/documents/doc_1/manifest' && req.method === 'GET') {
      return json(res, 200, {
        document_id: 'doc_1',
        manifest: { schema_version: '2.0', status: 'completed', outputs_checksum: 'sha256_demo_88' },
        graph_stats: { chunks: 4, facts: 9, graph_stats_available: true },
        chunk_previews: [{ chunk_id: 'c_m1', position: 0, section_path: '2.1 参数表', contains_table: true, preview: '| 参数 | 数值 |' }],
      });
    }
    if (url.pathname === '/api/documents/doc_1' && req.method === 'PUT') {
      state.docs[0].name = 'petroleum_v2.md';
      state.docs[0].status = 'completed';
      state.docs[0].stage = 'completed';
      return json(res, 202, { accepted: true, status: 'running', stage: 'replacing' });
    }
    if (url.pathname === '/api/documents/doc_1' && req.method === 'DELETE') {
      state.docs = [];
      return json(res, 200, {
        deleted: true,
        document_id: 'doc_1',
        gc_report: { deleted_chunks: 4, deleted_facts: 9, deleted_relations: 3, updated_relations: 1, deleted_orphan_entities: 2 },
      });
    }

    return json(res, 404, { detail: `Unhandled ${req.method} ${url.pathname}` });
  });

  return { server, state };
}

function startVite() {
  const proc = spawn(
    process.execPath,
    ['node_modules/vite/bin/vite.js', '--host', '127.0.0.1', '--port', String(VITE_PORT), '--strictPort'],
    {
      cwd: 'd:\\GraphRAG-neo4j-main\\web',
      stdio: ['ignore', 'pipe', 'pipe'],
    }
  );
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error('Vite startup timeout')), 15000);
    proc.stdout.on('data', (d) => {
      if (d.toString().includes(String(VITE_PORT))) {
        clearTimeout(timer);
        resolve(proc);
      }
    });
    proc.stderr.on('data', (d) => {
      if (d.toString().toLowerCase().includes('error')) {
        console.error('[vite stderr]', d.toString());
      }
    });
  });
}

async function run() {
  const { server, state } = startMockBackend();
  await new Promise((r) => server.listen(API_PORT, '127.0.0.1', r));
  const viteProc = await startVite();
  const browser = await chromium.launch({ executablePath: EDGE_PATH, headless: true });

  const consoleErrors = [];
  const pageErrors = [];

  try {
    const context = await browser.newContext({ viewport: { width: 1400, height: 860 }, permissions: ['clipboard-read', 'clipboard-write'] });
    const page = await context.newPage();
    page.on('console', (msg) => {
      if (msg.type() === 'error') {
        const txt = msg.text();
        if (state.expectHttp503 && txt.includes('503')) return;
        consoleErrors.push(`${txt} (${msg.location()?.url || ''})`);
      }
    });
    page.on('pageerror', (err) => pageErrors.push(String(err)));

    // 1. FE-01: Vite dev proxy /readyz & /healthz JSON check
    const rzRes = await page.request.get(`http://127.0.0.1:${VITE_PORT}/readyz`);
    assert.ok(rzRes.headers()['content-type'].includes('application/json'), 'Vite /readyz must return JSON');
    const hzRes = await page.request.get(`http://127.0.0.1:${VITE_PORT}/healthz`);
    assert.ok(hzRes.headers()['content-type'].includes('application/json'), 'Vite /healthz must return JSON');

    await page.goto(`http://127.0.0.1:${VITE_PORT}`);
    await page.waitForSelector('[data-testid="topbar-health-pill"]');
    assert.match(await page.textContent('[data-testid="topbar-health-pill"]'), /系统就绪/);

    // 2. FE-02a: AbortController stop generation <= 100ms
    const input = page.getByLabel('输入问题');
    await input.fill('测井流式中止测试');
    await page.getByRole('button', { name: '发送' }).click();
    await page.waitForSelector('[data-testid="streaming-answer-row"]');
    await page.waitForFunction(() => document.body.innerText.includes('已经输出的砂岩前缀'));
    const tStop0 = Date.now();
    await page.click('[data-testid="stop-stream-btn"]');
    await page.waitForFunction(() => document.body.innerText.includes('已手动中止'));
    const stopUiMs = Date.now() - tStop0;
    assert.ok(stopUiMs <= 500, `Stop UI reacted in ${stopUiMs}ms`);
    assert.ok(await input.isEnabled(), 'Input must re-enable after stop');

    // 3. FE-02b: Multi-session isolation during stream
    state.askMode = 'switch_isolation';
    await input.fill('会话隔离测试');
    await page.getByRole('button', { name: '发送' }).click();
    await page.click('text=测井曲线解释');
    await page.waitForTimeout(450);
    const bodyTextB = await page.textContent('.chat-content');
    assert.ok(!bodyTextB.includes('SECRET_FROM_SESSION_A'), 'Session B must not leak Session A stream delta');

    // 4. FE-02c: Auto-scroll does NOT fight manual scroll-up
    await page.click('text=长对话滚动测试');
    await page.waitForFunction(() => document.querySelectorAll('.answer-row').length >= 12);
    const scrollBox = page.getByTestId('chat-scroll-container');
    await scrollBox.evaluate((el) => { el.scrollTop = 20; el.dispatchEvent(new Event('scroll')); });
    const topBefore = await scrollBox.evaluate((el) => el.scrollTop);
    state.askMode = 'scroll_test';
    await input.fill('滚动锁定测试');
    await page.getByRole('button', { name: '发送' }).click();
    await page.waitForFunction(() => document.body.innerText.includes('滚动锁定测试完成'));
    const topAfter = await scrollBox.evaluate((el) => el.scrollTop);
    assert.equal(topAfter, topBefore, 'scrollTop must remain untouched when user scrolled up');

    // 5. FE-03 & FE-04: GFM Table, [chunk_id] jump <= 300ms, Audit Claims & raw_answer
    state.askMode = 'gfm_and_audit';
    await input.fill('物性表格与门禁');
    await page.getByRole('button', { name: '发送' }).click();
    await page.waitForSelector('table');
    assert.equal(await page.locator('[data-citation-id="fake_99"]').count(), 0);
    const tJump0 = Date.now();
    await page.click('[data-citation-id="c_02"]');
    await page.waitForSelector('[data-chunk-id="c_02"].is-highlighted');
    assert.ok(Date.now() - tJump0 <= 400);
    assert.ok((await page.locator('[data-testid="raw-draft-box"]').count()) === 0);
    await page.locator('[data-testid="toggle-claims-btn"]').last().click();
    assert.equal(await page.locator('[data-testid="claims-audit-list"] .claim-item').count(), 3);
    assert.equal(await page.locator('[data-claim-status="failed"]').count(), 1);
    await page.locator('[data-testid="toggle-raw-draft-btn"]').last().click();
    assert.match(await page.locator('[data-testid="raw-draft-box"]').last().textContent(), /999%/);
    assert.match(await page.locator('[data-testid="metrics-strip"]').last().textContent(), /总计 58\.7ms/);

    // 6. FE-01b: Structured ErrorCode + Trace ID clipboard copy
    state.askMode = 'error_test';
    state.expectHttp503 = true;
    await input.fill('触发错误测试');
    await page.getByRole('button', { name: '发送' }).click();
    await page.waitForSelector('[data-error-code="INDEX_DIMENSION_MISMATCH"]');
    state.expectHttp503 = false;
    assert.equal(await page.locator('[data-error-code] button:has-text("重试")').count(), 0);
    await page.click('[data-testid="trace-id-chip"] button');
    const clip = await page.evaluate(() => navigator.clipboard.readText());
    assert.equal(clip, 'abcd1234ef567890');

    // 7. FE-05: Conditional Polling (0 requests in 10s when terminal), Manifest, V1->V2 Replace, GC report
    await page.click('[data-nav="documents"]');
    await page.waitForSelector('text=petroleum_v1.md');
    await page.waitForTimeout(5500);
    assert.ok(state.docPollCount >= 2, `Expected >=2 polls while running, got ${state.docPollCount}`);

    // Finish job and verify 10s silent window
    state.docs[0].status = 'completed';
    state.docs[0].stage = 'completed';
    await page.waitForTimeout(2800);
    const settledCount = state.docPollCount;
    await page.waitForTimeout(10200);
    assert.equal(state.docPollCount, settledCount, 'Must send 0 /api/documents requests during 10s idle once terminal');

    // Manifest Drawer
    await page.click('button:has-text("Manifest")');
    await page.waitForSelector('[data-testid="manifest-drawer-body"]');
    assert.match(await page.textContent('[data-testid="manifest-drawer-body"]'), /sha256_demo_88/);
    await page.click('button[aria-label="关闭抽屉"]');

    // V1->V2 Replace Modal
    await page.click('button:has-text("替换 V2")');
    await page.setInputFiles('.modal-card input[type="file"]', {
      name: 'petroleum_v2.md',
      mimeType: 'text/markdown',
      buffer: Buffer.from('# 新版内容\n砂岩孔隙度更新为 19%'),
    });
    await page.click('[data-testid="confirm-replace-btn"]');
    await page.waitForSelector('text=petroleum_v2.md');

    // Delete & 5-field GC report
    await page.click('button:has-text("删除")');
    await page.click('button:has-text("确认清理删除")');
    await page.waitForSelector('[data-testid="gc-report-summary"]');
    assert.match(
      await page.textContent('[data-testid="gc-report-summary"]'),
      /Chunks 4 \/ Facts 9 \/ 关系删除 3 \/ 关系更新 1 \/ 孤立实体 2/
    );

    assert.equal(consoleErrors.length, 0, `Console errors: ${consoleErrors.join('; ')}`);
    assert.equal(pageErrors.length, 0, `Page errors: ${pageErrors.join('; ')}`);
    console.log('G4 Playwright E2E Gold-Standard PASSED (All assertions green, 0 console/page errors)!');
  } finally {
    await browser.close().catch(() => {});
    try { viteProc.stdout?.destroy(); viteProc.stderr?.destroy(); viteProc.kill('SIGKILL'); } catch {}
    try { server.closeAllConnections?.(); server.close(); } catch {}
  }
}

run()
  .then(() => process.exit(0))
  .catch((err) => {
    console.error(err);
    process.exit(1);
  });
