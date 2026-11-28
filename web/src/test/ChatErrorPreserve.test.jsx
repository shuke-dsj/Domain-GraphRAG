import React from 'react';
import { describe, expect, it, vi } from 'vitest';
import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { ChatView } from '../features/chat/ChatView';

describe('ChatView failedTurn preservation', () => {
  it('keeps submitted question bubble visible and allows restoring to input when request fails', async () => {
    const user = userEvent.setup();
    const onRestoreDraft = vi.fn();
    render(
      <ChatView
        session={{ id: 's1', title: '测试会话' }}
        turns={[]}
        streamingTurn={null}
        failedTurn={{
          question: '水电站为什么选用截止阀？',
          error: { errorCode: 'AUTH_FORBIDDEN', detail: 'LLM authentication failed [401]', retryable: false },
        }}
        onRestoreDraft={onRestoreDraft}
        busy={false}
        error={null}
        onSubmit={vi.fn()}
        onStop={vi.fn()}
        onRetryLast={vi.fn()}
        onNavigate={vi.fn()}
        onPickTurn={vi.fn()}
        selectedTurn={-1}
        onCiteClick={vi.fn()}
      />
    );

    expect(screen.getByTestId('failed-question-row')).toHaveTextContent('水电站为什么选用截止阀？');
    expect(screen.getByRole('alert')).toHaveTextContent('AUTH_FORBIDDEN');
    await user.click(screen.getByTestId('restore-question-btn'));
    expect(onRestoreDraft).toHaveBeenCalledWith('水电站为什么选用截止阀？');
  });
});
