import React, { useEffect, useRef } from 'react';
import { Network as VisNetwork, DataSet } from 'vis-network/standalone';
import { ChevronRight, Copy, Layers, Maximize, Minus, Network, Plus } from 'lucide-react';
import { SourceList } from '../chat/EvidencePanel';
import { RichTechnicalContent } from '../../components/RichTechnicalContent';
import { getEdgeVisConfig, getNodeVisConfig, getTypePalette } from './graphStyle';

export function fromPaths(paths = []) {
  const nodes = new Map();
  const edges = new Map();
  for (const p of paths) {
    const names = p.entities || p.node_chain || [];
    const eids = p.entity_id_chain || [];
    names.forEach((name, i) => {
      const eid = eids[i] || name;
      if (name && !nodes.has(eid)) {
        nodes.set(eid, {
          entity_id: eid,
          name,
          description: p.descriptions?.[i] || '',
        });
      }
    });
    (p.edge_types || []).forEach((label, i) => {
      if (!names[i] || !names[i + 1]) return;
      const forward = p.directions?.[i] !== false;
      const srcId = forward ? eids[i] || names[i] : eids[i + 1] || names[i + 1];
      const tgtId = forward ? eids[i + 1] || names[i + 1] : eids[i] || names[i];
      const edgeKind = label === 'SYNONYM_OF' || label === 'IS_A' ? label : 'RELATES';
      edges.set(JSON.stringify([srcId, label, tgtId]), {
        source: srcId,
        target: tgtId,
        label,
        edge_kind: edgeKind,
      });
    });
  }
  return { nodes: [...nodes.values()], edges: [...edges.values()] };
}

function syncDataSet(ds, desiredItems) {
  const desiredIds = new Set(desiredItems.map((x) => x.id));
  const toRemove = ds.getIds().filter((id) => !desiredIds.has(id));
  if (toRemove.length) ds.remove(toRemove);
  if (desiredItems.length) ds.update(desiredItems);
}

export function GraphNetwork({
  data,
  onSelect,
  selected,
  hiddenTypes = [],
  highlightPathIds = [],
  compact = false,
}) {
  const container = useRef(null);
  const networkRef = useRef(null);
  const nodesDS = useRef(new DataSet());
  const edgesDS = useRef(new DataSet());
  const nodeLookup = useRef(new Map());
  const onSelectRef = useRef(onSelect);
  onSelectRef.current = onSelect;
  const prevGraphKeyRef = useRef('');

  useEffect(() => {
    if (!container.current) return undefined;
    const net = new VisNetwork(
      container.current,
      { nodes: nodesDS.current, edges: edgesDS.current },
      {
        autoResize: true,
        interaction: {
          hover: true,
          navigationButtons: false,
          keyboard: { enabled: true, bindToWindow: false },
          multiselect: false,
        },
        physics: {
          enabled: true,
          solver: 'forceAtlas2Based',
          forceAtlas2Based: {
            gravitationalConstant: -48,
            centralGravity: 0.012,
            springLength: 125,
            springConstant: 0.06,
            avoidOverlap: 0.8,
          },
          stabilization: { iterations: 100 },
        },
        layout: { improvedLayout: true, randomSeed: 14 },
        nodes: { chosen: true },
        edges: { width: 1.4 },
      }
    );
    networkRef.current = net;
    net.on('click', ({ nodes: ids }) => {
      if (ids.length) {
        const hit = nodeLookup.current.get(ids[0]);
        onSelectRef.current?.(hit || { entity_id: ids[0], name: ids[0] });
      }
    });
    return () => {
      networkRef.current = null;
      net.destroy();
    };
  }, []);

  useEffect(() => {
    const hiddenSet = new Set(hiddenTypes || []);
    const pathSet = new Set(highlightPathIds || []);
    const hasPathHighlight = pathSet.size > 0;
    const map = new Map();

    const visibleNodes = (data?.nodes || []).filter((n) => {
      const t = n.canonical_type || n.type || '未分类';
      return !hiddenSet.has(t);
    });
    const visibleIds = new Set(visibleNodes.map((n) => n.entity_id || n.name));

    const visNodes = visibleNodes.map((n) => {
      const id = n.entity_id || n.name;
      map.set(id, n);
      const isSelected = id === selected || n.name === selected;
      const onPath = hasPathHighlight && pathSet.has(id);
      const dimmed = hasPathHighlight && !onPath;
      return getNodeVisConfig(n, { selected: isSelected, dimmed, onPath });
    });
    nodeLookup.current = map;

    const visEdges = (data?.edges || [])
      .filter((e) => {
        const from = e.source_entity_id || e.source;
        const to = e.target_entity_id || e.target;
        return visibleIds.has(from) && visibleIds.has(to);
      })
      .map((e, idx) => {
        const from = e.source_entity_id || e.source;
        const to = e.target_entity_id || e.target;
        const highlighted = hasPathHighlight && pathSet.has(from) && pathSet.has(to);
        const dimmed = hasPathHighlight && !highlighted;
        return getEdgeVisConfig(e, idx, { highlighted, dimmed });
      });

    syncDataSet(nodesDS.current, visNodes);
    syncDataSet(edgesDS.current, visEdges);

    const net = networkRef.current;
    if (net && selected && visibleIds.has(selected)) {
      net.selectNodes([selected]);
    }
    const topologyKey = [...visibleIds].sort().join('|');
    if (net && topologyKey !== prevGraphKeyRef.current && visNodes.length > 0) {
      prevGraphKeyRef.current = topologyKey;
      net.fit({ animation: false });
    }
  }, [data, selected, hiddenTypes, highlightPathIds]);

  const zoom = (factor) => {
    const n = networkRef.current;
    if (n) {
      n.moveTo({
        scale: Math.max(0.25, Math.min(3, n.getScale() * factor)),
        animation: { duration: 180 },
      });
    }
  };

  const hasVisibleNodes = (data?.nodes || []).some(
    (n) => !(hiddenTypes || []).includes(n.canonical_type || n.type || '未分类')
  );

  return (
    <div className={`network-frame ${compact ? 'network-compact' : ''}`}>
      <div
        className="network-canvas"
        ref={container}
        aria-label="可交互知识图谱"
        role="img"
        style={{ visibility: hasVisibleNodes ? 'visible' : 'hidden' }}
      />
      {hasVisibleNodes ? (
        <div className="network-controls">
          <button type="button" onClick={() => zoom(1.25)} title="放大" aria-label="放大图谱">
            <Plus size={16} />
          </button>
          <button type="button" onClick={() => zoom(0.8)} title="缩小" aria-label="缩小图谱">
            <Minus size={16} />
          </button>
          <button
            type="button"
            onClick={() => networkRef.current?.fit({ animation: { duration: 300 } })}
            title="适应画布"
            aria-label="适应画布"
          >
            <Maximize size={15} />
          </button>
        </div>
      ) : (
        <div
          className="network-empty"
          style={{ position: 'absolute', inset: 0, pointerEvents: 'none' }}
        >
          <Network size={23} />
          <span>暂无可展示的图谱关系</span>
        </div>
      )}
    </div>
  );
}

export function NodeDetails({
  node,
  onExplore = undefined,
  onExpandIncremental = undefined,
  loading = false,
}) {
  const typeLabel = node?.canonical_type || node?.type || '实体';
  const palette = getTypePalette(typeLabel);

  const copyId = async () => {
    if (!node?.entity_id) return;
    try {
      await navigator.clipboard?.writeText(node.entity_id);
    } catch {
      // ignore clipboard errors
    }
  };

  return (
    <div style={{ padding: '14px 2px' }} data-testid="node-inspector-panel">
      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          borderBottom: '1px solid #e5edee',
          paddingBottom: 10,
          marginBottom: 12,
          fontWeight: 700,
          gap: 6,
        }}
      >
        <span>节点详情</span>
        {node && (
          <div style={{ display: 'flex', gap: 6 }}>
            {onExpandIncremental && (
              <button
                type="button"
                className="textbtn"
                data-testid="expand-neighbors-btn"
                onClick={() => onExpandIncremental(node)}
              >
                <Layers size={13} /> 展开邻域
              </button>
            )}
            {onExplore && (
              <button type="button" className="textbtn" onClick={() => onExplore(node)}>
                聚焦子图 <ChevronRight size={14} />
              </button>
            )}
          </div>
        )}
      </div>

      {loading ? (
        <p className="muted">正在加载节点信息…</p>
      ) : !node ? (
        <div className="muted">点击图谱中的节点查看语境定义与超边事实</div>
      ) : (
        <>
          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <span
              className="fileicon"
              style={{ background: palette.background, color: palette.badge }}
            >
              <Network size={16} />
            </span>
            <div>
              <strong>{node.name}</strong>
              <small style={{ display: 'block', color: palette.badge, fontWeight: 600 }}>
                {typeLabel}
              </small>
            </div>
          </div>

          {node.entity_id && (
            <div style={{ marginTop: 8 }}>
              <span className="trace-chip">
                {node.entity_id}
                <button
                  type="button"
                  className="iconbtn"
                  title="复制 entity_id"
                  onClick={copyId}
                >
                  <Copy size={11} />
                </button>
              </span>
            </div>
          )}

          {node.context_definition && (
            <div
              data-testid="edc-context-def"
              style={{
                marginTop: 10,
                background: '#f2f9f7',
                borderLeft: '3px solid #118878',
                padding: '8px 10px',
                borderRadius: 4,
                fontSize: 12.5,
              }}
            >
              <strong>EDC 语境定义：</strong>
              {node.context_definition}
            </div>
          )}

          <div style={{ color: '#5b727d', fontSize: 12.5, padding: '8px 0' }}>
            <RichTechnicalContent content={node.description || '暂无描述'} />
          </div>

          {node.aliases?.length > 0 && (
            <p className="muted" style={{ fontSize: 12 }}>
              别名：{node.aliases.join('、')}
            </p>
          )}

          {node.hyperfacts?.length > 0 && (
            <div style={{ marginTop: 10 }} data-testid="hyperfacts-section">
              <div style={{ fontSize: 12, fontWeight: 700, color: '#24394a', marginBottom: 6 }}>
                关联 HyperFact 原子事实 ({node.hyperfacts.length})
              </div>
              <div style={{ display: 'grid', gap: 8 }}>
                {node.hyperfacts.map((f, idx) => {
                  const qualEntries = Object.entries(f.qualifiers || {});
                  return (
                    <div
                      key={f.fact_id || idx}
                      style={{
                        border: '1px solid #dbe7ee',
                        borderRadius: 6,
                        padding: 8,
                        background: '#fafcfe',
                        fontSize: 12,
                      }}
                    >
                      <div style={{ fontWeight: 600, color: '#1e3545' }}>{f.statement}</div>
                      {qualEntries.length > 0 && (
                        <table
                          className="data-table"
                          style={{ marginTop: 6 }}
                          data-testid="hyperfact-qualifiers-table"
                        >
                          <tbody>
                            {qualEntries.map(([k, v]) => (
                              <tr key={k}>
                                <th style={{ padding: '4px 8px', width: '40%' }}>{k}</th>
                                <td style={{ padding: '4px 8px' }}>{String(v)}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      )}
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          <div style={{ fontSize: 12, fontWeight: 700, color: '#6b8089', margin: '12px 0 8px' }}>
            关联原文来源
          </div>
          <SourceList sources={node.sources || []} />
        </>
      )}
    </div>
  );
}
