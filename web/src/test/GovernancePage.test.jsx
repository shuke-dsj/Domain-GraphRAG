import React from 'react';
import { describe, expect, it, vi } from 'vitest';
import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { GovernancePage } from '../features/governance/GovernancePage';
import { endpoints } from '../api/endpoints';
import { ConfirmProvider } from '../components/ConfirmDialog';
import { ToastProvider } from '../components/Toast';

vi.mock('../api/endpoints', () => ({
  endpoints: {
    governanceOverview: vi.fn(),
    governanceReview: vi.fn(),
    rollbackSynonyms: vi.fn(),
  },
}));

describe('GovernancePage', () => {
  it('renders batches, supports rollback confirmation, and exports valid YAML terms', async () => {
    const user = userEvent.setup();
    endpoints.governanceOverview.mockResolvedValue({
      neo4j_available: true,
      domain: { domain_file: 'petroleum.yaml', terminology_count: 42, entity_types: ['岩性', '测井曲线'] },
      batches: [
        {
          run_id: 'run_test_01',
          count: 2,
          edges: [
            { source_name: 'NMR', target_name: '核磁共振', relation_kind: 'SYNONYM_OF', score: 0.92 },
          ],
        },
      ],
      review_queue: [{ entity_a: '砂岩', entity_b: '细砂岩', entity_type: '岩性', vec_sim: 0.78, lex_sim: 0.65 }],
      polysemy_alerts: [{ name: 'GR', type_a: '测井曲线', type_b: '参数', def_a: '自然伽马', def_b: '指标', similarity: 0.31 }],
      candidate_terms: [{ term: '孔隙度下限', count: 5 }, { term: '渗透率下限', count: 3 }],
    });
    endpoints.rollbackSynonyms.mockResolvedValue({ rolled_back: true, run_id: 'run_test_01', deleted_edges: 2 });

    render(
      <ToastProvider>
        <ConfirmProvider>
          <GovernancePage />
        </ConfirmProvider>
      </ToastProvider>
    );

    await waitFor(() => expect(screen.getByTestId('rollback-btn-run_test_01')).toBeInTheDocument());
    await user.click(screen.getByTestId('rollback-btn-run_test_01'));
    await user.click(screen.getByRole('button', { name: '确认回滚' }));
    await waitFor(() => expect(endpoints.rollbackSynonyms).toHaveBeenCalledWith('run_test_01'));

    await user.click(screen.getByText(/新词候选导出/));
    await user.click(screen.getByText('孔隙度下限'));
    await user.click(screen.getByText('渗透率下限'));
    await user.click(screen.getByTestId('copy-yaml-btn'));
    expect(screen.getByTestId('yaml-preview-box').textContent).toBe(
      'terminology:\n  - 孔隙度下限\n  - 渗透率下限'
    );
  });
});
