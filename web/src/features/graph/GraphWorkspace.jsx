import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { ArrowLeft, GitCompare, Network, RefreshCw, Search } from 'lucide-react';
import { endpoints } from '../../api/endpoints';
import { useNodeDetails } from '../../hooks/useNodeDetails';
import { ErrorBanner } from '../../components/ErrorBanner';
import { GraphNetwork, NodeDetails, fromPaths } from './GraphNetwork';
import { EDGE_KIND_STYLES, getTypePalette } from './graphStyle';

function mergeGraphData(base, incoming) {
  const nodeMap = new Map();
  for (const n of base.nodes || []) {
    nodeMap.set(n.entity_id || n.name, n);
  }
  for (const n of incoming.nodes || []) {
    const k = n.entity_id || n.name;
    if (!nodeMap.has(k)) nodeMap.set(k, n);
  }
  const edgeMap = new Map();
  const addEdge = (e) => {
    const k = `${e.source_entity_id || e.source}::${e.label || ''}::${e.target_entity_id || e.target}`;
    if (!edgeMap.has(k)) edgeMap.set(k, e);
  };
  (base.edges || []).forEach(addEdge);
  (incoming.edges || []).forEach(addEdge);
  return { nodes: [...nodeMap.values()], edges: [...edgeMap.values()] };
}

export function GraphWorkspace({ onNavigate }) {
  const [overview, setOverview] = useState({ nodes: [], edges: [], limited: false });
  const [data, setData] = useState({ nodes: [], edges: [] });
  const [selected, setSelected] = useState('');
  const [search, setSearch] = useState('');
  const [depth, setDepth] = useState(1);
  const [hiddenTypes, setHiddenTypes] = useState([]);
  const [matches, setMatches] = useState([]);
  const [error, setError] = useState(null);
  const [mode, setMode] = useState('overview');

  // A <-> B Shortest Path Finder
  const [pathA, setPathA] = useState('');
  const [pathB, setPathB] = useState('');
  const [pathMaxDepth, setPathMaxDepth] = useState(4);
  const [pathResult, setPathResult] = useState(null);
  const [pathBusy, setPathBusy] = useState(false);

  const {
    node: detailNode,
    setNode: setDetailNode,
    select: selectDetailNode,
    loading: detailLoading,
    error: detailError,
  } = useNodeDetails();
  const graphRequest = useRef(0);

  const load = useCallback(async () => {
    const id = ++graphRequest.current;
    try {
      const r = await endpoints.graphOverview();
      if (id !== graphRequest.current) return;
      setOverview(r);
      setData(r);
      setSelected('');
      setMatches([]);
      setHiddenTypes([]);
      setPathResult(null);
      setMode('overview');
      setDetailNode(null);
      setError(null);
    } catch (e) {
      if (id === graphRequest.current) setError(e);
    }
  }, [setDetailNode]);

  useEffect(() => {
    load();
  }, [load]);

  const entityTypes = useMemo(() => {
    const counts = new Map();
    for (const n of data.nodes || []) {
      const t = n.canonical_type || n.type || '未分类';
      counts.set(t, (counts.get(t) || 0) + 1);
    }
    return [...counts.entries()];
  }, [data.nodes]);

  const visibleCount = useMemo(() => {
    const hidden = new Set(hiddenTypes);
    return (data.nodes || []).filter((n) => !hidden.has(n.canonical_type || n.type || '未分类')).length;
  }, [data.nodes, hiddenTypes]);

  const toggleType = (typeName) => {
    setHiddenTypes((prev) =>
      prev.includes(typeName) ? prev.filter((x) => x !== typeName) : [...prev, typeName]
    );
  };

  const focus = async (target, incremental = false) => {
    const name = typeof target === 'string' ? target : target?.name || '';
    const entityId = typeof target === 'string' ? '' : target?.entity_id || '';
    const id = ++graphRequest.current;
    try {
      const r = await endpoints.graphSearch(name, entityId, depth);
      if (id !== graphRequest.current) return;
      setMatches(r.entities || []);
      const hit = entityId
        ? r.entities.find((e) => e.entity_id === entityId)
        : r.entities.find((e) => e.name === name);
      if (hit || entityId) {
        const g = fromPaths(r.paths || []);
        const selId = hit?.entity_id || entityId || name;
        if (!g.nodes.some((n) => (n.entity_id || n.name) === selId) && hit) {
          g.nodes.unshift(hit);
        }
        setData((prev) => (incremental ? mergeGraphData(prev, g) : g));
        setMode('focus');
        setSelected(selId);
        setPathResult(null);
        setSearch(hit?.name || name);
        selectDetailNode(hit || { entity_id: entityId, name });
        setError(null);
      } else if (!r.entities?.length) {
        setError({ message: '没有找到匹配的实体，请尝试其他关键词。' });
      } else {
        setError({ message: '请在上方匹配列表选择目标实体。' });
      }
    } catch (e) {
      if (id === graphRequest.current) setError(e);
    }
  };

  const runPathFinder = async (e) => {
    e.preventDefault();
    if (!pathA.trim() || !pathB.trim()) return;
    setPathBusy(true);
    setError(null);
    try {
      const res = await endpoints.graphShortestPath({
        sourceName: pathA.trim(),
        targetName: pathB.trim(),
        maxDepth: pathMaxDepth,
      });
      setPathResult(res);
      if (res.found && res.path) {
        const names = res.path.path_nodes || [];
        const eids = res.path.path_entity_ids || [];
        const edgeTypes = res.path.edge_types || [];
        const pathGraph = {
          nodes: names.map((nm, i) => ({ entity_id: eids[i] || nm, name: nm, type: '路径节点' })),
          edges: edgeTypes.map((lbl, i) => ({
            source_entity_id: eids[i] || names[i],
            target_entity_id: eids[i + 1] || names[i + 1],
            label: lbl,
            edge_kind: lbl === 'IS_A' || lbl === 'SYNONYM_OF' ? lbl : 'RELATES',
          })),
        };
        setData((prev) => mergeGraphData(prev, pathGraph));
      }
    } catch (err) {
      setError(err);
    } finally {
      setPathBusy(false);
    }
  };

  const choose = (item) => {
    const selId = item?.entity_id || item?.name || item;
    setSelected(selId);
    selectDetailNode(item);
  };

  const highlightPathIds = pathResult?.found ? pathResult.path?.path_entity_ids || [] : [];

  return (
    <div className="page" style={{ maxWidth: 1520 }}>
      <div className="page-heading">
        <div>
          <h1>超图探索与路径推理实验室</h1>
          <p>按实体类型分面筛选，支持 1~3 跳渐进展开、HyperFact 工况查看与最短路径推理。</p>
        </div>
        <button type="button" className="button secondary" onClick={load}>
          <RefreshCw size={15} /> 全局图谱
        </button>
      </div>

      <div className="graph-work-layout">
        <section className="graph-work-main">
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 10, marginBottom: 12 }}>
            <form
              className="search-box"
              style={{ flex: '1 1 300px' }}
              onSubmit={(e) => {
                e.preventDefault();
                setError(null);
                focus(search.trim(), false);
              }}
            >
              <Search size={16} />
              <input
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder="搜索实体名称"
                aria-label="搜索实体名称"
              />
              <select
                aria-label="邻域跳数"
                value={depth}
                onChange={(e) => setDepth(Number(e.target.value))}
                style={{ border: 0, background: 'transparent', fontSize: 12 }}
              >
                <option value={1}>1 跳</option>
                <option value={2}>2 跳</option>
                <option value={3}>3 跳</option>
              </select>
              <button type="submit" className="button primary compact" disabled={!search.trim()}>
                搜索
              </button>
            </form>

            <form
              onSubmit={runPathFinder}
              style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}
            >
              <GitCompare size={15} color="#118878" />
              <input
                className="search-box"
                style={{ width: 130, padding: '6px 9px' }}
                value={pathA}
                onChange={(e) => setPathA(e.target.value)}
                placeholder="起点实体 A"
                aria-label="起点实体 A"
              />
              <span className="muted">↔</span>
              <input
                className="search-box"
                style={{ width: 130, padding: '6px 9px' }}
                value={pathB}
                onChange={(e) => setPathB(e.target.value)}
                placeholder="终点实体 B"
                aria-label="终点实体 B"
              />
              <select
                aria-label="最大跳数"
                value={pathMaxDepth}
                onChange={(e) => setPathMaxDepth(Number(e.target.value))}
                style={{ border: '1px solid #d9e4eb', borderRadius: 6, padding: '5px 6px' }}
              >
                <option value={2}>≤2 跳</option>
                <option value={3}>≤3 跳</option>
                <option value={4}>≤4 跳</option>
              </select>
              <button
                type="submit"
                className="button secondary compact"
                data-testid="find-path-btn"
                disabled={pathBusy || !pathA.trim() || !pathB.trim()}
              >
                {pathBusy ? '推理中…' : '查找关联路径'}
              </button>
            </form>
          </div>

          <div
            style={{
              display: 'flex',
              justifyContent: 'space-between',
              alignItems: 'center',
              flexWrap: 'wrap',
              gap: 8,
              marginBottom: 10,
            }}
          >
            <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }} data-testid="type-legend">
              {entityTypes.map(([t, cnt]) => {
                const pal = getTypePalette(t);
                const hidden = hiddenTypes.includes(t);
                return (
                  <button
                    type="button"
                    key={t}
                    data-type-chip={t}
                    data-active={!hidden}
                    onClick={() => toggleType(t)}
                    style={{
                      border: `1px solid ${hidden ? '#cbd5e1' : pal.border}`,
                      background: hidden ? '#f8fafc' : pal.background,
                      color: hidden ? '#94a3b8' : pal.badge,
                      borderRadius: 999,
                      padding: '3px 10px',
                      fontSize: 12,
                      fontWeight: 600,
                      textDecoration: hidden ? 'line-through' : 'none',
                    }}
                  >
                    {t} ({cnt})
                  </button>
                );
              })}
            </div>
            <div className="muted" style={{ fontSize: 12 }} data-testid="visible-node-counter">
              {mode === 'overview' ? '全局概览' : '实体邻域'} · {visibleCount} 个可见节点
            </div>
          </div>

          <div style={{ display: 'flex', gap: 14, fontSize: 11, color: '#64748b', marginBottom: 10 }}>
            {Object.entries(EDGE_KIND_STYLES).map(([kind, st]) => (
              <span key={kind} style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
                <span
                  style={{
                    width: 22,
                    borderTop: `2px ${st.dashes ? 'dashed' : 'solid'} ${st.color}`,
                    display: 'inline-block',
                  }}
                />
                {st.label}
              </span>
            ))}
          </div>

          {error && <ErrorBanner error={error} onNavigate={onNavigate} />}

          {matches.length > 0 && (
            <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', marginBottom: 12 }}>
              {matches.map((m) => (
                <button
                  type="button"
                  key={m.entity_id || m.name}
                  className="button secondary compact"
                  onClick={() => focus(m, false)}
                >
                  {m.name}
                  {m.type ? ` (${m.type})` : ''}
                </button>
              ))}
            </div>
          )}

          <GraphNetwork
            data={data}
            selected={selected}
            hiddenTypes={hiddenTypes}
            highlightPathIds={highlightPathIds}
            onSelect={choose}
          />
          {overview.limited && mode === 'overview' && (
            <p className="muted" style={{ fontSize: 12 }}>
              概览最多显示 80 个实体，搜索或查找路径可定位更多节点。
            </p>
          )}
        </section>

        <aside className="graph-inspector">
          <div style={{ display: 'flex', alignItems: 'center', gap: 8, fontWeight: 700 }}>
            <Network size={16} /> 图谱与路径检查器
          </div>

          {pathResult && (
            <div
              data-testid="path-finder-result"
              style={{
                marginTop: 12,
                padding: 12,
                borderRadius: 8,
                background: pathResult.found ? '#f0faf7' : '#fff8ed',
                border: `1px solid ${pathResult.found ? '#b7e3d8' : '#f3d5a5'}`,
                fontSize: 12.5,
              }}
            >
              {pathResult.found && pathResult.path ? (
                <>
                  <strong>最短路径 ({pathResult.path.path_length} 跳)</strong>
                  <ol style={{ paddingLeft: 18, margin: '8px 0' }}>
                    {(pathResult.path.edge_types || []).map((rel, idx) => (
                      <li key={idx}>
                        第 {idx + 1} 跳：{pathResult.path.path_nodes[idx]} —[{rel}]→{' '}
                        {pathResult.path.path_nodes[idx + 1]}
                      </li>
                    ))}
                  </ol>
                  {pathResult.sources?.length > 0 && (
                    <div className="muted" style={{ fontSize: 12 }}>
                      路径关联原文 {pathResult.sources.length} 条（首条：{pathResult.sources[0].text}）
                    </div>
                  )}
                </>
              ) : (
                <span>{pathMaxDepth} 跳内未发现直接关联路径</span>
              )}
            </div>
          )}

          <NodeDetails
            node={detailNode}
            loading={detailLoading}
            onExplore={(n) => focus(n, false)}
            onExpandIncremental={(n) => focus(n, true)}
          />
          {detailError && <ErrorBanner error={detailError} />}
          {selected && mode === 'focus' && (
            <button type="button" className="textbtn" onClick={load}>
              <ArrowLeft size={14} /> 返回全局图谱
            </button>
          )}
        </aside>
      </div>
    </div>
  );
}
