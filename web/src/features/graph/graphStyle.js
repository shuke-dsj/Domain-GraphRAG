export const ENTITY_TYPE_PALETTE = {
  岩性: { background: '#e5f5f1', border: '#0f8177', badge: '#0f8177' },
  地层: { background: '#e7f5ee', border: '#15803d', badge: '#15803d' },
  测井曲线: { background: '#eff6ff', border: '#2563eb', badge: '#2563eb' },
  测井仪器: { background: '#eef2ff', border: '#4338ca', badge: '#4338ca' },
  设备: { background: '#fef3c7', border: '#d97706', badge: '#d97706' },
  参数: { background: '#f5f3ff', border: '#7c3aed', badge: '#7c3aed' },
  油气层: { background: '#fce7f3', border: '#be185d', badge: '#be185d' },
  故障模式: { background: '#fee2e2', border: '#dc2626', badge: '#dc2626' },
  工艺: { background: '#ecfeff', border: '#0891b2', badge: '#0891b2' },
};

const FALLBACK_COLORS = [
  { background: '#f0fdf4', border: '#16a34a', badge: '#16a34a' },
  { background: '#fff7ed', border: '#ea580c', badge: '#ea580c' },
  { background: '#f1f5f9', border: '#475569', badge: '#475569' },
];

export function getTypePalette(typeName) {
  const key = (typeName || '').trim();
  if (ENTITY_TYPE_PALETTE[key]) return ENTITY_TYPE_PALETTE[key];
  if (!key) return { background: '#f1f5f9', border: '#64748b', badge: '#64748b' };
  let hash = 0;
  for (let i = 0; i < key.length; i += 1) {
    hash = (hash * 31 + key.charCodeAt(i)) >>> 0;
  }
  return FALLBACK_COLORS[hash % FALLBACK_COLORS.length];
}

export const EDGE_KIND_STYLES = {
  RELATES: {
    color: '#6b8c95',
    highlight: '#0f8177',
    dashes: false,
    width: 1.5,
    label: '领域关系 (RELATES)',
  },
  SYNONYM_OF: {
    color: '#d97706',
    highlight: '#b45309',
    dashes: [6, 4],
    width: 2.0,
    label: '同义边 (SYNONYM_OF)',
  },
  IS_A: {
    color: '#4f46e5',
    highlight: '#3730a3',
    dashes: [2, 4],
    width: 1.8,
    label: '上下位 (IS_A)',
  },
};

export function getNodeVisConfig(node, { selected = false, dimmed = false, onPath = false } = {}) {
  const id = node.entity_id || node.name;
  const typeLabel = node.canonical_type || node.type || '实体';
  const palette = getTypePalette(typeLabel);
  const bg = selected ? '#0f8177' : onPath ? '#fef08a' : palette.background;
  const border = selected ? '#065f56' : onPath ? '#ca8a04' : palette.border;

  return {
    id,
    label: node.name,
    title: `${node.name} (${typeLabel})`,
    shape: 'dot',
    size: selected ? 25 : onPath ? 22 : 17,
    opacity: dimmed ? 0.25 : 1.0,
    color: {
      background: bg,
      border,
      highlight: { background: '#0f8177', border: '#065f56' },
    },
    font: {
      color: selected ? '#065f56' : dimmed ? '#94a3b8' : '#1e3a4c',
      size: 13,
      face: 'Microsoft YaHei',
    },
    borderWidth: selected || onPath ? 3 : 2,
  };
}

export function getEdgeVisConfig(edge, idx, { highlighted = false, dimmed = false } = {}) {
  const from = edge.source_entity_id || edge.source;
  const to = edge.target_entity_id || edge.target;
  const kind = edge.edge_kind || (edge.label === 'SYNONYM_OF' || edge.label === 'IS_A' ? edge.label : 'RELATES');
  const style = EDGE_KIND_STYLES[kind] || EDGE_KIND_STYLES.RELATES;
  const weightSuffix = typeof edge.weight === 'number' ? ` (${edge.weight.toFixed(2)})` : '';
  const id = `${from}::${kind}::${edge.label || ''}::${to}::${idx}`;

  return {
    id,
    from,
    to,
    label: `${edge.label || kind}${weightSuffix}`,
    dashes: style.dashes,
    width: highlighted ? 3.2 : style.width,
    arrows: { to: { enabled: true, scaleFactor: 0.55 } },
    color: {
      color: highlighted ? '#dc2626' : style.color,
      highlight: style.highlight,
      opacity: dimmed ? 0.2 : 1.0,
    },
    font: {
      size: 11,
      color: dimmed ? '#cbd5e1' : '#586e75',
      strokeWidth: 4,
      strokeColor: '#f8fbfb',
      align: 'middle',
    },
    smooth: { type: 'dynamic' },
  };
}
