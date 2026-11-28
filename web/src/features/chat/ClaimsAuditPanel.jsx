import React, { useState } from 'react';
import { ChevronDown, ChevronRight, ShieldAlert, ShieldCheck, Timer } from 'lucide-react';
import { StatusBadge } from '../../components/StatusBadge';
import { RichTechnicalContent } from '../../components/RichTechnicalContent';

export const RETRIEVAL_STATUS_META = {
  ok: { tone: 'ok', label: '引用与忠实度通过' },
  no_paths: { tone: 'warn', label: '图谱无匹配路径拒答' },
  no_evidence: { tone: 'warn', label: '无原文依据拒答' },
  filtered: { tone: 'warn', label: '相关性不足保护拒答' },
  citation_missing: { tone: 'error', label: '引用门禁拦截' },
  faithfulness_failed: { tone: 'error', label: '忠实度门禁拦截' },
  aborted: { tone: 'info', label: '已手动中止' },
};

const RETRIEVAL_MODE_LABELS = {
  hipporag2_ppr: 'HippoRAG 2 (PPR+双路)',
  neo4j_vector: 'Neo4j 向量',
  memory_vector: '内存向量回退',
  keyword_fallback: '关键词回退',
};

export function ClaimsAuditPanel({ result }) {
  const [showClaims, setShowClaims] = useState(false);
  const [showRawDraft, setShowRawDraft] = useState(false);

  if (!result) return null;
  const statusKey = result.retrieval_status || 'ok';
  const meta = RETRIEVAL_STATUS_META[statusKey] || { tone: 'info', label: statusKey };
  const claims = Array.isArray(result.claims) ? result.claims : [];
  const verifiedCount = claims.filter(
    (c) => c.supported !== false && c.faithful !== false
  ).length;
  const metrics = result.metrics || {};
  const hasMetrics =
    metrics.total_ms !== undefined ||
    metrics.retrieval_ms !== undefined ||
    metrics.rerank_ms !== undefined ||
    metrics.answer_ms !== undefined;

  return (
    <div className="audit-panel" data-status={statusKey}>
      <div className="audit-actions">
        <StatusBadge tone={meta.tone} label={meta.label} />
        {claims.length > 0 && (
          <button
            type="button"
            className="textbtn"
            data-testid="toggle-claims-btn"
            onClick={() => setShowClaims((v) => !v)}
          >
            {showClaims ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
            可信度审计 ({verifiedCount}/{claims.length})
          </button>
        )}
        {result.raw_answer && (
          <button
            type="button"
            className="textbtn danger-link"
            data-testid="toggle-raw-draft-btn"
            onClick={() => setShowRawDraft((v) => !v)}
          >
            {showRawDraft ? '收起被拦截草稿' : '查看被拦截草稿'}
          </button>
        )}
      </div>

      {showClaims && claims.length > 0 && (
        <div className="claims-list" data-testid="claims-audit-list">
          {claims.map((c, idx) => {
            const passed = c.supported !== false && c.faithful !== false;
            return (
              <div
                key={idx}
                className={`claim-item ${passed ? 'claim-passed' : 'claim-failed'}`}
                data-claim-status={passed ? 'passed' : 'failed'}
              >
                <div style={{ display: 'flex', gap: 6, alignItems: 'flex-start' }}>
                  {passed ? (
                    <ShieldCheck size={14} color="#159277" style={{ flexShrink: 0, marginTop: 2 }} />
                  ) : (
                    <ShieldAlert size={14} color="#bd5a55" style={{ flexShrink: 0, marginTop: 2 }} />
                  )}
                  <span>{c.text}</span>
                </div>
                <div className="claim-meta">
                  <span>引用: {c.citation_ids?.length ? c.citation_ids.join(', ') : '无'}</span>
                  {c.faithfulness_reason && <span>原因: {c.faithfulness_reason}</span>}
                </div>
              </div>
            );
          })}
        </div>
      )}

      {showRawDraft && result.raw_answer && (
        <div className="raw-draft-box" data-testid="raw-draft-box">
          <div className="raw-draft-warning">
            警告：以下原始生成草稿未通过门禁核验，仅供排查参考，请勿直接作为工程结论。
          </div>
          <RichTechnicalContent content={result.raw_answer} />
        </div>
      )}

      {(hasMetrics || result.resolved_query || result.retrieval_mode || result.reranker_degraded) && (
        <div className="metrics-strip" data-testid="metrics-strip">
          <span>
            检索: {RETRIEVAL_MODE_LABELS[result.retrieval_mode] || result.retrieval_mode || '—'}
          </span>
          {result.reranker_degraded && (
            <span style={{ color: '#b47917', fontWeight: 700 }}>重排已降级</span>
          )}
          {result.intent && <span>路由: {result.intent}</span>}
          {result.resolved_query && <span>改写: {result.resolved_query}</span>}
          {hasMetrics && (
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}>
              <Timer size={12} />
              {[
                metrics.retrieval_ms !== undefined ? `检索 ${metrics.retrieval_ms}ms` : null,
                metrics.rerank_ms !== undefined ? `重排 ${metrics.rerank_ms}ms` : null,
                metrics.answer_ms !== undefined ? `生成 ${metrics.answer_ms}ms` : null,
                metrics.total_ms !== undefined ? `总计 ${metrics.total_ms}ms` : null,
              ]
                .filter(Boolean)
                .join(' · ')}
            </span>
          )}
        </div>
      )}
    </div>
  );
}
