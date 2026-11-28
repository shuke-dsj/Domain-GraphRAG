import { describe, expect, it } from 'vitest';
import { EDGE_KIND_STYLES, getEdgeVisConfig, getNodeVisConfig, getTypePalette } from '../features/graph/graphStyle';

describe('graphStyle', () => {
  it('assigns distinct colors and dash styles across RELATES, SYNONYM_OF, and IS_A', () => {
    const r = getEdgeVisConfig({ source: 'a', target: 'b', label: '包含', edge_kind: 'RELATES' }, 0);
    const s = getEdgeVisConfig({ source: 'a', target: 'c', label: 'SYNONYM_OF', edge_kind: 'SYNONYM_OF', weight: 0.91 }, 1);
    const i = getEdgeVisConfig({ source: 'a', target: 'd', label: 'IS_A', edge_kind: 'IS_A' }, 2);

    expect(r.dashes).toBe(false);
    expect(Array.isArray(s.dashes)).toBe(true);
    expect(Array.isArray(i.dashes)).toBe(true);
    expect(s.label).toContain('0.91');

    const colors = new Set([r.color.color, s.color.color, i.color.color]);
    expect(colors.size).toBe(3);
    expect(Object.keys(EDGE_KIND_STYLES)).toEqual(['RELATES', 'SYNONYM_OF', 'IS_A']);
  });

  it('distinguishes node palette by canonical_type', () => {
    const lith = getNodeVisConfig({ entity_id: '1', name: '砂岩', canonical_type: '岩性' });
    const curve = getNodeVisConfig({ entity_id: '2', name: 'GR', canonical_type: '测井曲线' });
    expect(lith.color.border).not.toBe(curve.color.border);
    expect(getTypePalette('设备').border).not.toBe(getTypePalette('参数').border);
  });
});
