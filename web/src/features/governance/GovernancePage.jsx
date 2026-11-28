import React, { useCallback, useEffect, useState } from 'react';
import { AlertTriangle, Check, Copy, GitBranch, RefreshCw, RotateCcw, Sparkles, X } from 'lucide-react';
import { endpoints } from '../../api/endpoints';
import { useConfirm } from '../../components/ConfirmDialog';
import { useToast } from '../../components/Toast';
import { ErrorBanner } from '../../components/ErrorBanner';
import { StatusBadge } from '../../components/StatusBadge';

export function GovernancePage({ onNavigate }) {
  const [tab, setTab] = useState('batches');
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  const [manualRunId, setManualRunId] = useState('');
  const [selectedTerms, setSelectedTerms] = useState([]);
  const [yamlPreview, setYamlPreview] = useState('');

  const confirm = useConfirm();
  const { pushToast } = useToast();

  const load = useCallback(async () => {
    setError(null);
    try {
      const res = await endpoints.governanceOverview();
      setData(res);
    } catch (e) {
      setError(e);
    }
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  const handleRollback = async (runId) => {
    const trimmed = (runId || '').trim();
    if (!trimmed) return;
    const ok = await confirm({
      title: '确认撤回同义/上下位批次',
      message: `确定从图谱中撤回 run_id="${trimmed}" 的全部 SYNONYM_OF / IS_A 边？原始实体与原文不会受影响。`,
      confirmText: '确认回滚',
      danger: true,
    });
    if (!ok) return;
    try {
      const res = await endpoints.rollbackSynonyms(trimmed);
      pushToast({
        title: '同义边批次已撤回',
        message: `run_id=${res.run_id} · 共删除 ${res.deleted_edges} 条边`,
      });
      setManualRunId('');
      await load();
    } catch (e) {
      setError(e);
    }
  };

  const handleReview = async (item, action) => {
    const srcId = item.source_entity_id || item.entity_a;
    const tgtId = item.target_entity_id || item.entity_b;
    try {
      const res = await endpoints.governanceReview({
        source_entity_id: srcId,
        target_entity_id: tgtId,
        action,
        relation_kind: 'SYNONYM_OF',
        confidence: Number(item.vec_sim || 0.9),
      });
      pushToast({
        title: action === 'approve' ? '已批准写入同义边' : '已标记保持独立',
        message:
          action === 'approve' ? `${item.entity_a} ↔ ${item.entity_b} (run_id=${res.run_id})` : `${item.entity_a}`,
      });
      await load();
    } catch (e) {
      setError(e);
    }
  };

  const toggleTerm = (term) => {
    setSelectedTerms((prev) =>
      prev.includes(term) ? prev.filter((t) => t !== term) : [...prev, term]
    );
  };

  const copyYaml = async () => {
    const snippet = 'terminology:\n' + selectedTerms.map((t) => `  - ${t}`).join('\n');
    setYamlPreview(snippet);
    try {
      await navigator.clipboard?.writeText(snippet);
      pushToast({ title: '已复制 YAML 白名单片段', message: `共 ${selectedTerms.length} 条术语` });
    } catch {
      pushToast({ title: '已生成 YAML 片段', message: '请从下方预览框复制', tone: 'warn' });
    }
  };

  const batches = data?.batches || [];
  const reviewQueue = data?.review_queue || [];
  const polysemyAlerts = data?.polysemy_alerts || [];
  const candidateTerms = data?.candidate_terms || [];

  return (
    <div className="page">
      <div className="page-heading">
        <div>
          <h1>领域本体与同义治理工作室</h1>
          <p>管理非破坏性 SYNONYM_OF / IS_A 批次撤回、灰区人工复核、一词多义预警与 AC 词典导出。</p>
        </div>
        <button type="button" className="button secondary" onClick={load}>
          <RefreshCw size={15} /> 刷新治理视图
        </button>
      </div>

      {data?.domain && (
        <div className="notice">
          <Sparkles size={16} />
          <span>
            当前领域：{data.domain.domain_file || '—'} · AC 自动机白名单术语{' '}
            {data.domain.terminology_count ?? 0} 个 · 实体类型{' '}
            {(data.domain.entity_types || []).length} 类
          </span>
        </div>
      )}

      {error && <ErrorBanner error={error} onNavigate={onNavigate} onRetry={load} />}

      <div style={{ display: 'flex', gap: 8, marginBottom: 14, flexWrap: 'wrap' }}>
        <button
          type="button"
          className={`button ${tab === 'batches' ? 'primary' : 'secondary'} compact`}
          data-gov-tab="batches"
          onClick={() => setTab('batches')}
        >
          <GitBranch size={14} /> 同义边批次与回滚 ({batches.length})
        </button>
        <button
          type="button"
          className={`button ${tab === 'review' ? 'primary' : 'secondary'} compact`}
          data-gov-tab="review"
          onClick={() => setTab('review')}
        >
          灰区人工复核 ({reviewQueue.length})
        </button>
        <button
          type="button"
          className={`button ${tab === 'polysemy' ? 'primary' : 'secondary'} compact`}
          data-gov-tab="polysemy"
          onClick={() => setTab('polysemy')}
        >
          <AlertTriangle size={14} /> 一词多义预警 ({polysemyAlerts.length})
        </button>
        <button
          type="button"
          className={`button ${tab === 'terms' ? 'primary' : 'secondary'} compact`}
          data-gov-tab="terms"
          onClick={() => setTab('terms')}
        >
          新词候选导出 ({candidateTerms.length})
        </button>
      </div>

      {tab === 'batches' && (
        <section className="panel" style={{ padding: 18 }}>
          <form
            onSubmit={(e) => {
              e.preventDefault();
              handleRollback(manualRunId);
            }}
            style={{ display: 'flex', gap: 8, marginBottom: 16 }}
          >
            <input
              className="search-box"
              style={{ maxWidth: 320, width: '100%' }}
              value={manualRunId}
              onChange={(e) => setManualRunId(e.target.value)}
              placeholder="输入 run_id 执行精确撤回"
              aria-label="输入 run_id"
            />
            <button
              type="submit"
              className="button danger compact"
              disabled={!manualRunId.trim()}
            >
              <RotateCcw size={13} /> 按 run_id 回滚
            </button>
          </form>

          {batches.length === 0 ? (
            <div className="muted">当前图谱暂无可展示的 SYNONYM_OF / IS_A 治理批次</div>
          ) : (
            <div style={{ display: 'grid', gap: 12 }} data-testid="synonym-batches-list">
              {batches.map((b) => (
                <div
                  key={b.run_id}
                  data-run-id={b.run_id}
                  style={{ border: '1px solid #e2eaf0', borderRadius: 8, padding: 12 }}
                >
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                    <div>
                      <strong>批次 run_id: {b.run_id}</strong>{' '}
                      <StatusBadge tone="info" label={`${b.count} 条治理边`} />
                    </div>
                    <button
                      type="button"
                      className="button danger compact"
                      data-testid={`rollback-btn-${b.run_id}`}
                      onClick={() => handleRollback(b.run_id)}
                    >
                      <RotateCcw size={13} /> 撤回该批次
                    </button>
                  </div>
                  <div style={{ marginTop: 8, fontSize: 12.5, color: '#4c6270' }}>
                    {b.edges.slice(0, 6).map((ed, idx) => (
                      <div key={idx}>
                        {ed.source_name} —[{ed.relation_kind} · {Number(ed.score || 1).toFixed(2)}]→{' '}
                        {ed.target_name}
                      </div>
                    ))}
                  </div>
                </div>
              ))}
            </div>
          )}
        </section>
      )}

      {tab === 'review' && (
        <section className="panel" style={{ padding: 18 }}>
          {reviewQueue.length === 0 ? (
            <div className="muted">暂无落在灰区的待复核同义候选对</div>
          ) : (
            <div style={{ display: 'grid', gap: 12 }} data-testid="review-queue-list">
              {reviewQueue.map((item, idx) => (
                <div
                  key={idx}
                  style={{ border: '1px solid #e2eaf0', borderRadius: 8, padding: 14 }}
                >
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 10 }}>
                    <div>
                      <strong>
                        {item.entity_a} ↔ {item.entity_b}
                      </strong>
                      <div className="muted" style={{ fontSize: 12, marginTop: 4 }}>
                        类型：{item.entity_type || '—'} · 向量相似度 {item.vec_sim ?? '—'} · 词法{' '}
                        {item.lex_sim ?? '—'} · {item.reason || ''}
                      </div>
                    </div>
                    <div style={{ display: 'flex', gap: 8 }}>
                      <button
                        type="button"
                        className="button primary compact"
                        data-testid={`approve-review-${idx}`}
                        onClick={() => handleReview(item, 'approve')}
                      >
                        <Check size={13} /> 批准关联
                      </button>
                      <button
                        type="button"
                        className="button secondary compact"
                        onClick={() => handleReview(item, 'reject')}
                      >
                        <X size={13} /> 保持独立
                      </button>
                    </div>
                  </div>
                </div>
              ))}
            </div>
          )}
        </section>
      )}

      {tab === 'polysemy' && (
        <section className="panel" style={{ padding: 18 }}>
          {polysemyAlerts.length === 0 ? (
            <div className="muted">暂无跨文档一词多义定义冲突预警</div>
          ) : (
            <div style={{ display: 'grid', gap: 10 }} data-testid="polysemy-alerts-list">
              {polysemyAlerts.map((a, idx) => (
                <div
                  key={idx}
                  style={{
                    border: '1px solid #f3d2ce',
                    background: '#fff8f7',
                    borderRadius: 8,
                    padding: 12,
                    fontSize: 13,
                  }}
                >
                  <strong>
                    冲突词条：{a.name}（定义相似度 {a.similarity ?? '—'}）
                  </strong>
                  <div style={{ marginTop: 6 }}>
                    <div>A ({a.type_a})：{a.def_a || '—'}</div>
                    <div>B ({a.type_b})：{a.def_b || '—'}</div>
                  </div>
                </div>
              ))}
            </div>
          )}
        </section>
      )}

      {tab === 'terms' && (
        <section className="panel" style={{ padding: 18 }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 12 }}>
            <span className="muted">勾选高频领域术语，导出为 domain_config/*.yaml 白名单格式</span>
            <button
              type="button"
              className="button primary compact"
              data-testid="copy-yaml-btn"
              disabled={selectedTerms.length === 0}
              onClick={copyYaml}
            >
              <Copy size={13} /> 复制 YAML ({selectedTerms.length})
            </button>
          </div>
          {candidateTerms.length === 0 ? (
            <div className="muted">暂无新词候选产出</div>
          ) : (
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }} data-testid="candidate-terms-list">
              {candidateTerms.map((item) => {
                const checked = selectedTerms.includes(item.term);
                return (
                  <label
                    key={item.term}
                    style={{
                      display: 'inline-flex',
                      alignItems: 'center',
                      gap: 6,
                      border: `1px solid ${checked ? '#118878' : '#dce6ee'}`,
                      background: checked ? '#e8f6f2' : '#fff',
                      padding: '6px 10px',
                      borderRadius: 8,
                      cursor: 'pointer',
                      fontSize: 13,
                    }}
                  >
                    <input
                      type="checkbox"
                      checked={checked}
                      onChange={() => toggleTerm(item.term)}
                    />
                    <span>{item.term}</span>
                    <small className="muted">×{item.count}</small>
                  </label>
                );
              })}
            </div>
          )}
          {yamlPreview && (
            <pre
              data-testid="yaml-preview-box"
              style={{
                marginTop: 14,
                background: '#162235',
                color: '#e2e8f0',
                padding: 12,
                borderRadius: 8,
                fontSize: 12,
              }}
            >
              {yamlPreview}
            </pre>
          )}
        </section>
      )}
    </div>
  );
}
