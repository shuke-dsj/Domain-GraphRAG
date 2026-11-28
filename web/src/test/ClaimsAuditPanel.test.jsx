import React from 'react';
import { describe, expect, it } from 'vitest';
import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { ClaimsAuditPanel, RETRIEVAL_STATUS_META } from '../features/chat/ClaimsAuditPanel';

describe('ClaimsAuditPanel', () => {
  it('renders distinct badges for all 6 retrieval_status states', () => {
    const statuses = ['ok', 'no_paths', 'no_evidence', 'filtered', 'citation_missing', 'faithfulness_failed'];
    const labels = new Set();
    for (const status of statuses) {
      const { unmount, container } = render(
        <ClaimsAuditPanel result={{ retrieval_status: status }} />
      );
      expect(container.querySelector(`[data-status="${status}"]`)).toBeInTheDocument();
      labels.add(RETRIEVAL_STATUS_META[status].label);
      unmount();
    }
    expect(labels.size).toBe(6);
  });

  it('renders claims audit rows, hides raw_answer by default, and shows metrics', async () => {
    const user = userEvent.setup();
    render(
      <ClaimsAuditPanel
        result={{
          retrieval_status: 'faithfulness_failed',
          raw_answer: '被拦截草稿文本 999%',
          claims: [
            { text: '句1正确', citation_ids: ['c1'], supported: true, faithful: true },
            { text: '句2正确', citation_ids: ['c1'], supported: true, faithful: true },
            { text: '句3数值冲突', citation_ids: ['c1'], supported: true, faithful: false, faithfulness_reason: '数值与原文不符' },
          ],
          metrics: { retrieval_ms: 12.3, rerank_ms: 8.4, answer_ms: 50.1, total_ms: 70.8 },
          resolved_query: '砂岩孔隙度',
          intent: 'local',
        }}
      />
    );

    expect(screen.queryByTestId('raw-draft-box')).toBeNull();
    await user.click(screen.getByTestId('toggle-claims-btn'));
    const items = screen.getByTestId('claims-audit-list').querySelectorAll('.claim-item');
    expect(items).toHaveLength(3);
    expect(items[2]).toHaveAttribute('data-claim-status', 'failed');

    await user.click(screen.getByTestId('toggle-raw-draft-btn'));
    expect(screen.getByTestId('raw-draft-box')).toHaveTextContent('被拦截草稿文本 999%');
    expect(screen.getByTestId('metrics-strip')).toHaveTextContent('总计 70.8ms');
  });
});
