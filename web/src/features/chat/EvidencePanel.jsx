import React, { useEffect, useMemo, useRef, useState } from 'react';
import { BookOpen, FileText, Network, PanelRightClose, Table2 } from 'lucide-react';
import { GraphNetwork, NodeDetails, fromPaths } from '../graph/GraphNetwork';
import { useNodeDetails } from '../../hooks/useNodeDetails';
import { ErrorBanner } from '../../components/ErrorBanner';
import { RichTechnicalContent } from '../../components/RichTechnicalContent';

export function SourceList({ sources = [], highlightedChunkId = '' }) {
  const refs = useRef({});

  useEffect(() => {
    if (!highlightedChunkId) return;
    const el = refs.current[highlightedChunkId];
    if (el && typeof el.scrollIntoView === 'function') {
      el.scrollIntoView({ behavior: 'smooth', block: 'center' });
    }
  }, [highlightedChunkId]);

  if (!sources.length) {
    return <p className="muted">暂无原文来源</p>;
  }

  return (
    <div className="source-list">
      {sources.map((s) => {
        const isHighlighted = highlightedChunkId === s.chunk_id;
        return (
          <div
            key={s.chunk_id}
            ref={(el) => {
              if (el) refs.current[s.chunk_id] = el;
            }}
            data-chunk-id={s.chunk_id}
            className={`source ${isHighlighted ? 'is-highlighted' : ''}`}
          >
            <div className="source-head">
              <FileText size={15} />
              <strong>{s.source_doc || '未命名文档'}</strong>
              {s.contains_table && (
                <span className="status-badge tone-info">
                  <Table2 size={11} /> 含表格
                </span>
              )}
            </div>
            <span className="source-breadcrumb">
              {s.section_path ? `${s.section_path} · ` : ''}
              片段 {s.position ?? '—'} · {s.chunk_id}
            </span>
            <div className="source-rich-box">
              <RichTechnicalContent content={s.text || ''} />
            </div>
          </div>
        );
      })}
    </div>
  );
}

export function EvidencePanel({
  result,
  activeTab,
  onTabChange,
  highlightedChunkId,
  onCollapse = undefined,
}) {
  const [internalTab, setInternalTab] = useState('graph');
  const tab = activeTab || internalTab;
  const setTab = onTabChange || setInternalTab;

  const { node, setNode, select, loading, error } = useNodeDetails();
  const graph = useMemo(() => fromPaths(result?.paths || []), [result]);

  useEffect(() => {
    setNode(null);
  }, [result, setNode]);

  return (
    <aside className="evidence-workspace" data-testid="evidence-panel">
      <div className="evidence-tabs">
        <button
          type="button"
          className={tab === 'graph' ? 'active' : ''}
          data-tab="graph"
          onClick={() => setTab('graph')}
        >
          <Network size={16} /> 关联知识图谱
        </button>
        <button
          type="button"
          className={tab === 'sources' ? 'active' : ''}
          data-tab="sources"
          onClick={() => setTab('sources')}
        >
          <BookOpen size={16} /> 知识来源{' '}
          {result?.sources?.length ? `(${result.sources.length})` : ''}
        </button>
        {onCollapse && (
          <button
            type="button"
            className="iconbtn"
            style={{ marginLeft: 'auto', borderBottom: 0 }}
            title="收起右侧图谱与来源栏"
            aria-label="收起右侧图谱与来源栏"
            data-testid="collapse-evidence-btn"
            onClick={onCollapse}
          >
            <PanelRightClose size={16} />
          </button>
        )}
      </div>

      {!result ? (
        <div className="workspace-empty">
          <Network size={24} />
          <strong>知识图谱与原文证据</strong>
          <span>提问后可点击回答中的引用标签定位到右侧原文卡片。</span>
        </div>
      ) : tab === 'graph' ? (
        <div className="evidence-body">
          <div className="canvas-title">
            <div>
              <strong>关联知识图谱</strong>
              <small>来自本次问答的子图召回结果</small>
            </div>
            <span>{graph.nodes.length} 个节点</span>
          </div>
          <GraphNetwork
            data={graph}
            selected={node?.entity_id || node?.name}
            onSelect={select}
            compact
          />
          <NodeDetails node={node} loading={loading} />
          {error && <ErrorBanner error={error} />}
        </div>
      ) : (
        <div className="evidence-body">
          <div className="canvas-title">
            <div>
              <strong>知识来源</strong>
              <small>回答所依据的文档上下文片段</small>
            </div>
          </div>
          <SourceList
            sources={result.sources || []}
            highlightedChunkId={highlightedChunkId}
          />
        </div>
      )}
    </aside>
  );
}
