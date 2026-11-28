import assert from 'node:assert/strict';
import http from 'node:http';
import { spawn } from 'node:child_process';
import { chromium } from 'playwright';

const API_PORT = 8000;
const VITE_PORT = 5180;
const EDGE_PATH = 'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe';

function startMockBackend() {
  const state = {
    uploadCalls: 0,
    docs: [],
    pollsAfterUpload: 0,
  };

  const json = (res, code, body) => {
    res.writeHead(code, { 'Content-Type': 'application/json; charset=utf-8' });
    res.end(JSON.stringify(body));
  };

  const server = http.createServer((req, res) => {
    const url = new URL(req.url, `http://127.0.0.1:${API_PORT}`);
    res.setHeader('X-Trace-ID', req.headers['x-trace-id'] || 'batch3trace123456');

    if (url.pathname === '/healthz') return json(res, 200, { status: 'alive' });
    if (url.pathname === '/readyz') {
      return json(res, 200, {
        status: 'ready',
        checks: {
          neo4j: { status: 'ok', graph: 'petroleum' },
          models: { embedding_loaded: true, reranker_loaded: true, llm_circuit_open: false },
          vector_index: { status: 'online', dimension: 384, indexes: { entity: {}, chunk: {}, fact: {} } },
        },
      });
    }
    if (url.pathname === '/api/sessions') return json(res, 200, []);
    if (url.pathname === '/api/documents' && req.method === 'GET') {
      if (state.docs.length) {
        state.pollsAfterUpload += 1;
        if (state.pollsAfterUpload >= 2) {
          state.docs[0].status = 'completed';
          state.docs[0].stage = 'completed';
          state.docs[0].done = 2;
          state.docs[0].total = 2;
        }
      }
      return json(res, 200, state.docs);
    }
    if (url.pathname === '/api/documents/upload' && req.method === 'POST') {
      state.uploadCalls += 1;
      req.resume();
      req.on('end', () => {
        state.docs = [
          {
            id: 'pdf_job_01',
            name: 'well_log_table.pdf',
            status: 'running',
            stage: 'ocr_extracting',
            done: 0,
            total: 2,
            error: '',
            updated: '2026-11-28',
          },
        ];
        json(res, 200, {
          id: 'pdf_job_01',
          name: 'well_log_table.pdf',
          status: 'queued',
          stage: 'ocr_extracting',
          existing: false,
        });
      });
      return;
    }
    if (url.pathname === '/api/documents/pdf_job_01/manifest' && req.method === 'GET') {
      return json(res, 200, {
        document_id: 'pdf_job_01',
        manifest: { schema_version: '2.0', status: 'completed', outputs_checksum: 'pdf_chk_01' },
        graph_stats: { chunks: 2, facts: 4, graph_stats_available: true },
        chunk_previews: [
          {
            chunk_id: 'c_pdf_1',
            position: 0,
            section_path: '第1章 参数表',
            contains_table: true,
            preview: '| 岩性 | T2截止值 |\n|---|---|\n| 砂岩 | 33ms |',
          },
        ],
      });
    }
    return json(res, 404, { detail: 'not found' });
  });
  return { server, state };
}

function startVite() {
  const proc = spawn(
    process.execPath,
    ['node_modules/vite/bin/vite.js', '--host', '127.0.0.1', '--port', String(VITE_PORT), '--strictPort'],
    { cwd: 'd:\\GraphRAG-neo4j-main\\web', stdio: ['ignore', 'pipe', 'pipe'] }
  );
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error('Vite timeout')), 15000);
    proc.stdout.on('data', (d) => {
      if (d.toString().includes(String(VITE_PORT))) {
        clearTimeout(timer);
        resolve(proc);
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
    const context = await browser.newContext({ viewport: { width: 1400, height: 860 } });
    const page = await context.newPage();
    page.on('console', (msg) => {
      if (msg.type() === 'error') consoleErrors.push(msg.text());
    });
    page.on('pageerror', (err) => pageErrors.push(String(err)));

    await page.goto(`http://127.0.0.1:${VITE_PORT}`);
    await page.click('[data-nav="documents"]');
    await page.waitForSelector('[data-testid="upload-dropzone"]');

    // 1. 0KB empty file -> 0 upload requests
    await page.setInputFiles('[data-testid="dropzone-file-input"]', {
      name: 'empty.txt',
      mimeType: 'text/plain',
      buffer: Buffer.alloc(0),
    });
    await page.waitForSelector('[data-error-code="INPUT_ERROR"]');
    assert.equal(state.uploadCalls, 0);

    // 2. Oversized 2.5MB .txt -> 0 upload requests
    await page.setInputFiles('[data-testid="dropzone-file-input"]', {
      name: 'oversized.txt',
      mimeType: 'text/plain',
      buffer: Buffer.alloc(2_500_000, 0x61),
    });
    await page.waitForFunction(() => document.body.innerText.includes('2MB'));
    assert.equal(state.uploadCalls, 0);

    // 3. Valid PDF -> POST /api/documents/upload -> ocr_extracting -> completed -> Manifest shows 含表格
    await page.setInputFiles('[data-testid="dropzone-file-input"]', {
      name: 'well_log_table.pdf',
      mimeType: 'application/pdf',
      buffer: Buffer.from('%PDF-1.4\n1 0 obj\n<<>>\nendobj\ntrailer\n<<>>\n%%EOF'),
    });
    await page.waitForFunction(() => document.body.innerText.includes('PDF 解析与 OCR 提取中'));
    assert.equal(state.uploadCalls, 1);

    await page.waitForFunction(() => document.body.innerText.includes('已完成'), { timeout: 10000 });
    await page.click('button:has-text("Manifest")');
    await page.waitForSelector('[data-testid="manifest-drawer-body"]');
    assert.match(await page.textContent('[data-testid="manifest-drawer-body"]'), /含表格/);

    assert.equal(consoleErrors.length, 0, `Console errors: ${consoleErrors.join('; ')}`);
    assert.equal(pageErrors.length, 0, `Page errors: ${pageErrors.join('; ')}`);
    console.log('G4 Batch 3 Playwright E2E PASSED (Client preflight 0 calls, PDF upload + Manifest table verified)!');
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
