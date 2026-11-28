import React from 'react';
import { describe, expect, it } from 'vitest';
import { render } from '@testing-library/react';
import { RichTechnicalContent } from '../components/RichTechnicalContent';

describe('RichTechnicalContent', () => {
  it('renders HTML rowspan tables, KaTeX math formulas inside cells, and IMAGE ANALYSIS callouts', () => {
    const sample = [
      '<table><tr><td>流体</td><td>判别条件</td><td>计算公式</td></tr>',
      '<tr><td rowspan="2">液体</td><td>一般流动 $\\Delta p < \\Delta p_{T}$</td>',
      '<td>$K_{V} = 10Q_{L}\\sqrt{\\frac{\\rho_{L}}{\\Delta p}}$</td></tr>',
      '<tr><td>蒸汽 $X\\( K_{V}=\\frac{W_{g}}{3.16y} \\)$</td><td>\\Delta p = \\zeta \\frac{u^{2}\\rho}{2} \\tag{1-3}</td></tr></table>',
      '<!-- IMAGE ANALYSIS BEGIN --> 曲线展示开度与Cv关系 <!-- IMAGE ANALYSIS END -->',
    ].join('\n');

    const { container } = render(<RichTechnicalContent content={sample} />);
    const table = container.querySelector('table');
    expect(table).toBeInTheDocument();
    expect(container.querySelector('td[rowspan="2"]')).toBeInTheDocument();
    expect(container.textContent).not.toContain('<td>');
    expect(container.textContent).not.toContain('IMAGE ANALYSIS BEGIN');
    expect(container.querySelectorAll('.katex').length).toBeGreaterThanOrEqual(2);
    expect(container.querySelectorAll('.katex-error').length).toBe(0);
    expect(container.textContent).toContain('图表解析摘要');
  });
});
