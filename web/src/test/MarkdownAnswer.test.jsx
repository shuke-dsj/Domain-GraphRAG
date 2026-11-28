import React from 'react';
import { describe, expect, it, vi } from 'vitest';
import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MarkdownAnswer } from '../components/MarkdownAnswer';

describe('MarkdownAnswer', () => {
  it('renders GFM tables cleanly and converts only valid [chunk_id] to clickable pills', async () => {
    const user = userEvent.setup();
    const onCiteClick = vi.fn();
    const md = [
      '### 物性参数对比',
      '',
      '| 岩性 | 孔隙度 | 依据 |',
      '|---|---|---|',
      '| 砂岩 | 18% | [c_01] |',
      '',
      '额外说明见 [c_02]，忽略伪造标记 [fake_99]。',
    ].join('\n');

    const sources = [
      { chunk_id: 'c_01', source_doc: '测井规范.md', section_path: '第2章', text: '砂岩孔隙度18%' },
      { chunk_id: 'c_02', source_doc: '补充手册.md', section_path: '第3章', text: '核磁共振验证' },
    ];

    const { container } = render(
      <MarkdownAnswer content={md} sources={sources} onCiteClick={onCiteClick} />
    );

    expect(container.querySelector('table')).toBeInTheDocument();
    expect(container.querySelector('thead')).toBeInTheDocument();
    expect(container.querySelector('tbody')).toBeInTheDocument();
    expect(container.textContent).not.toContain('|---|');

    const c01Btn = container.querySelector('[data-citation-id="c_01"]');
    const c02Btn = container.querySelector('[data-citation-id="c_02"]');
    const fakeBtn = container.querySelector('[data-citation-id="fake_99"]');

    expect(c01Btn).toBeInTheDocument();
    expect(c02Btn).toBeInTheDocument();
    expect(fakeBtn).toBeNull();
    expect(screen.getByText(/\[fake_99\]/)).toBeInTheDocument();

    await user.click(c02Btn);
    expect(onCiteClick).toHaveBeenCalledWith('c_02');
  });
});
