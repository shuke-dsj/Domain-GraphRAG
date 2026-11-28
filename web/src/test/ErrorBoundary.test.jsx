import React from 'react';
import { describe, expect, it, vi } from 'vitest';
import { render, screen } from '@testing-library/react';
import { ErrorBoundary } from '../components/ErrorBoundary';

function Boom() {
  throw new Error('模拟子组件崩溃');
}

describe('ErrorBoundary', () => {
  it('catches child render error and exposes reset button', () => {
    const spy = vi.spyOn(console, 'error').mockImplementation(() => {});
    render(
      <ErrorBoundary>
        <Boom />
      </ErrorBoundary>
    );
    expect(screen.getByTestId('error-boundary-fallback')).toHaveTextContent('模拟子组件崩溃');
    expect(screen.getByRole('button', { name: /重置当前视图/ })).toBeInTheDocument();
    spy.mockRestore();
  });
});
