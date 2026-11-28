import assert from 'node:assert/strict';
import http from 'node:http';
import { spawn } from 'node:child_process';
import { chromium } from 'playwright';

const API_PORT = 8000;
const VITE_PORT = 5179;
const EDGE_PATH = 'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe';

function startMockBackend() {
  const state = {
    readyMode: 'ok',
    batches: [
      {
        run_id: 'run_test_01',
        count: 2,
        edges: [
          {
            source_entity_id: 'e_nmr',
            source_name: 'NMR',
            target_entity_id: 'e_nmr_cn',
            target_name: '核磁共振测井',
            relation_kind: 'SYNONYM_OF',
            score: 0.93,
            run_id: 'run_test_01',
          },
          {
            source_entity_id: 'e_t2',
            source_name: 'T2截止值',
            target_entity_id: 'e_t2_alias',
            target_name: '弛豫分界门限',
            relation_kind: 'SYNONYM_OF',
            score: 0.89,
            run_id: 'run_test_01',
          },
        ],
      },
    ],
    reviewQueue: [
      {
        doc_id: 'doc_1',
        entity_a: '砂岩',
        entity_b: '细砂岩',
        entity_type: '岩性',
        vec_sim: 0.79,
        lex_sim: 0.62,
        reason: '灰区候选',
      },
    ],
    polysemyAlerts: [
      {
        doc_id: 'doc_1',
        name: 'GR',
        type_a: '测井曲线',
        type_b: '参数',
        def_a: '自然伽马测井',
        def_b: '气油比简称',
        similarity: 0.31,
      },
    ],
    candidateTerms: [
      { term: '孔隙度下限', count: 5 },
      { term: '渗透率下限', count: 4 },
    ],
  };

  const json = (res, code, body) => {
    res.writeHead(code, { 'Content-Type': 'application/json; charset=utf-8' });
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
    res.setHeader('X-Trace-ID', req.headers['x-trace-id'] || 'batch2trace123456');

    if (url.pathname === '/healthz') {
      return json(res, 200, { status: 'alive', service: 'graphrag-api' });
    }
    if (url.pathname === '/readyz') {
      if (state.readyMode === 'mismatch') {
        return json(res, 503, {
          status: 'not_ready',
          error_code: 'INDEX_DIMENSION_MISMATCH',
          checks: {
            neo4j: { status: 'ok', graph: 'petroleum' },
            models: { embedding_loaded: true, reranker_loaded: true, llm_circuit_open: false },
            vector_index: {
              status: 'dimension_mismatch',
              failed_role: 'chunk',
              index_dimension: 768,
              model_dimension: 384,
            },
          },
        });
      }
      return json(res, 200, {
        status: 'ready',
        checks: {
          neo4j: { status: 'ok', graph: 'petroleum' },
          models: { embedding_loaded: true, reranker_loaded: true, llm_circuit_open: false },
          vector_index: {
            status: 'online',
            dimension: 384,
            indexes: {
              entity: { name: 'entity_v1_384', dimension: 384 },
              chunk: { name: 'chunk_v1_384', dimension: 384 },
              fact: { name: 'fact_v1_384', dimension: 384 },
            },
          },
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
    if (url.pathname === '/api/sessions') {
      return json(res, 200, []);
    }
    if (url.pathname === '/api/graph/overview') {
      return json(res, 200, {
        nodes: [
          { entity_id: 'e_nmr', name: 'NMR', type: '测井曲线', canonical_type: '测井曲线', description: '核磁共振' },
          { entity_id: 'e_t2', name: 'T2截止值', type: '参数', canonical_type: '参数', description: '弛豫时间阈值' },
          { entity_id: 'e_sand', name: '砂岩', type: '岩性', canonical_type: '岩性', description: '碎屑储层' },
        ],
        edges: [
          { source_entity_id: 'e_nmr', target_entity_id: 'e_t2', label: 'MEASURES', edge_kind: 'RELATES' },
          { source_entity_id: 'e_t2', target_entity_id: 'e_sand', label: 'SYNONYM_OF', edge_kind: 'SYNONYM_OF', weight: 0.92 },
        ],
        limited: false,
      });
    }
    if (url.pathname === '/api/graph/node') {
      return json(res, 200, {
        entity_id: 'e_nmr',
        name: 'NMR',
        type: '测井曲线',
        canonical_type: '测井曲线',
        context_definition: '区分束缚与可动流体的核磁共振测井',
        description: '核磁测井技术',
        aliases: ['核磁测井'],
        hyperfacts: [
          {
            fact_id: 'f_nmr_1',
            statement: '砂岩样本设定 T2 截止值 33ms 区分可动流体',
            qualifiers: { T2截止值: '33ms', 岩性: '砂岩' },
            chunk_id: 'c_01',
          },
        ],
        sources: [{ chunk_id: 'c_01', source_doc: '测井规程.md', position: 1, text: 'NMR T2 截止值推荐 33ms' }],
      });
    }
    if (url.pathname === '/api/graph') {
      return json(res, 200, {
        entities: [{ entity_id: 'e_nmr', name: 'NMR', type: '测井曲线' }],
        paths: [
          {
            node_chain: ['NMR', '致密砂岩'],
            entity_id_chain: ['e_nmr', 'e_tight'],
            edge_types: ['指示'],
            directions: [true],
            evidence_ids: [['c_02']],
          },
        ],
        sources: [],
      });
    }
    if (url.pathname === '/api/graph/path') {
      const src = url.searchParams.get('source_name');
      if (src === '孤立点') {
        return json(res, 200, { found: false, path: null, sources: [] });
      }
      return json(res, 200, {
        found: true,
        path: {
          path_nodes: ['NMR', 'T2截止值', '砂岩'],
          path_entity_ids: ['e_nmr', 'e_t2', 'e_sand'],
          edge_types: ['MEASURES', 'APPLIES_TO'],
          path_length: 2,
        },
        sources: [{ chunk_id: 'c_01', source_doc: '规程.md', text: 'NMR 与砂岩关联路径原文' }],
      });
    }
    if (url.pathname === '/api/governance/overview') {
      return json(res, 200, {
        neo4j_available: true,
        domain: { domain_file: 'petroleum.yaml', terminology_count: 42, entity_types: ['岩性', '测井曲线'] },
        batches: state.batches,
        review_queue: state.reviewQueue,
        polysemy_alerts: state.polysemyAlerts,
        candidate_terms: state.candidateTerms,
      });
    }
    if (url.pathname === '/api/synonyms/rollback' && req.method === 'POST') {
      const body = await readBody(req);
      const hit = state.batches.find((b) => b.run_id === body.run_id);
      const count = hit ? hit.count : 0;
      state.batches = state.batches.filter((b) => b.run_id !== body.run_id);
      return json(res, 200, { rolled_back: true, run_id: body.run_id, deleted_edges: count });
    }
    if (url.pathname === '/api/governance/review' && req.method === 'POST') {
      const body = await readBody(req);
      const runId = 'manual_demo001';
      state.reviewQueue = [];
      state.batches.push({
        run_id: runId,
        count: 1,
        edges: [
          {
            source_entity_id: body.source_entity_id,
            source_name: body.source_entity_id,
            target_entity_id: body.target_entity_id,
            target_name: body.target_entity_id,
            relation_kind: 'SYNONYM_OF',
            score: 0.79,
            run_id: runId,
          },
        ],
      });
      return json(res, 200, { status: 'approved', run_id: runId });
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
  let expect503 = false;

  try {
    const context = await browser.newContext({
      viewport: { width: 1440, height: 900 },
      permissions: ['clipboard-read', 'clipboard-write'],
    });
    const page = await context.newPage();
    page.on('console', (msg) => {
      if (msg.type() === 'error') {
        const t = msg.text();
        if (expect503 && t.includes('503')) return;
        consoleErrors.push(t);
      }
    });
    page.on('pageerror', (err) => pageErrors.push(String(err)));

    await page.goto(`http://127.0.0.1:${VITE_PORT}`);
    await page.click('[data-nav="graph"]');
    await page.waitForSelector('.network-canvas canvas');

    // FE-07: Zero canvas DOM recreation across filtering, search & selection
    await page.evaluate(() => {
      window.__initialCanvas = document.querySelector('.network-canvas canvas');
    });
    assert.match(await page.textContent('[data-testid="visible-node-counter"]'), /3 个可见节点/);
    await page.click('[data-type-chip="参数"]');
    assert.match(await page.textContent('[data-testid="visible-node-counter"]'), /2 个可见节点/);
    await page.click('[data-type-chip="参数"]');
    assert.match(await page.textContent('[data-testid="visible-node-counter"]'), /3 个可见节点/);

    // Search NMR -> check EDC context_definition + HyperFact qualifiers + incremental expand
    await page.fill('input[aria-label="搜索实体名称"]', 'NMR');
    await page.click('form button:has-text("搜索")');
    await page.waitForSelector('[data-testid="edc-context-def"]');
    assert.match(await page.textContent('[data-testid="edc-context-def"]'), /核磁共振测井/);
    assert.match(await page.textContent('[data-testid="hyperfact-qualifiers-table"]'), /33ms/);
    await page.click('[data-testid="expand-neighbors-btn"]');
    await page.waitForTimeout(200);

    const sameCanvas = await page.evaluate(
      () => window.__initialCanvas === document.querySelector('.network-canvas canvas')
    );
    assert.equal(sameCanvas, true, 'VisNetwork <canvas> DOM node must NEVER be recreated');

    // FE-08: A<->B shortest path finder
    await page.fill('input[aria-label="起点实体 A"]', 'NMR');
    await page.fill('input[aria-label="终点实体 B"]', '砂岩');
    await page.click('[data-testid="find-path-btn"]');
    await page.waitForSelector('[data-testid="path-finder-result"]');
    const pathText = await page.textContent('[data-testid="path-finder-result"]');
    assert.match(pathText, /最短路径 \(2 跳\)/);
    assert.match(pathText, /第 1 跳/);
    assert.match(pathText, /第 2 跳/);

    await page.fill('input[aria-label="起点实体 A"]', '孤立点');
    await page.click('[data-testid="find-path-btn"]');
    await page.waitForFunction(() => document.body.innerText.includes('4 跳内未发现直接关联路径'));

    // FE-09: Governance studio (rollback + gray review + polysemy + YAML export)
    await page.click('[data-nav="governance"]');
    await page.waitForSelector('[data-run-id="run_test_01"]');
    await page.click('[data-testid="rollback-btn-run_test_01"]');
    await page.click('button:has-text("确认回滚")');
    await page.waitForFunction(() => !document.querySelector('[data-run-id="run_test_01"]'));

    await page.click('[data-gov-tab="review"]');
    await page.click('[data-testid="approve-review-0"]');
    await page.click('[data-gov-tab="batches"]');
    await page.waitForSelector('[data-run-id="manual_demo001"]');

    await page.click('[data-gov-tab="polysemy"]');
    await page.waitForSelector('[data-testid="polysemy-alerts-list"]');
    assert.match(await page.textContent('[data-testid="polysemy-alerts-list"]'), /GR/);

    await page.click('[data-gov-tab="terms"]');
    await page.click('label:has-text("孔隙度下限")');
    await page.click('label:has-text("渗透率下限")');
    await page.click('[data-testid="copy-yaml-btn"]');
    const clipYaml = await page.evaluate(() => navigator.clipboard.readText());
    assert.equal(
      clipYaml.replace(/\r\n/g, '\n'),
      'terminology:\n  - 孔隙度下限\n  - 渗透率下限'
    );

    // FE-10: /readyz 503 INDEX_DIMENSION_MISMATCH + vector index matrix
    state.readyMode = 'mismatch';
    expect503 = true;
    await page.click('[data-nav="status"]');
    await page.waitForSelector('[data-testid="readyz-fault-alert"]');
    expect503 = false;
    assert.match(await page.textContent('[data-testid="topbar-health-pill"]'), /INDEX_DIMENSION_MISMATCH/);
    const matrix = page.locator('[data-testid="vector-index-matrix"]');
    assert.equal(await matrix.locator('[data-index-role="entity"]').count(), 1);
    assert.equal(await matrix.locator('[data-index-role="chunk"]').count(), 1);
    assert.equal(await matrix.locator('[data-index-role="fact"]').count(), 1);

    assert.equal(consoleErrors.length, 0, `Console errors: ${consoleErrors.join('; ')}`);
    assert.equal(pageErrors.length, 0, `Page errors: ${pageErrors.join('; ')}`);
    console.log('G4 Batch 2 Playwright E2E PASSED (Canvas preserved, Path Finder, Governance, /readyz 503 all green)!');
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
