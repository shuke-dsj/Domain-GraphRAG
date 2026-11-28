import React from 'react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { render } from '@testing-library/react';
import { useDocumentPolling } from '../hooks/useDocumentPolling';

function PollingHarness({ docs, reload, active = true }) {
  useDocumentPolling(docs, reload, active, 2500);
  return null;
}

describe('useDocumentPolling', () => {
  beforeEach(() => {
    vi.useFakeTimers();
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it('polls only while queued/running jobs exist and sends 0 requests once all are terminal', () => {
    const reload = vi.fn();
    const { rerender } = render(
      <PollingHarness docs={[{ id: '1', status: 'running' }]} reload={reload} />
    );

    vi.advanceTimersByTime(7600);
    expect(reload).toHaveBeenCalledTimes(3);

    reload.mockClear();
    rerender(
      <PollingHarness docs={[{ id: '1', status: 'completed' }]} reload={reload} />
    );

    vi.advanceTimersByTime(10000);
    expect(reload).toHaveBeenCalledTimes(0);
  });
});
