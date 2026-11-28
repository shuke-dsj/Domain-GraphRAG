import React from 'react';
import { describe, expect, it, vi } from 'vitest';
import { render, screen, waitFor } from '@testing-library/react';
import { StatusPage } from '../features/status/StatusPage';
import { endpoints } from '../api/endpoints';

vi.mock('../api/endpoints', () => ({
  endpoints: {
    getStatus: vi.fn(),
    getHealthz: vi.fn(),
    getReadyz: vi.fn(),
  },
}));

describe('StatusPage', () => {
  it('renders entity/chunk/fact matrix and highlights 503 INDEX_DIMENSION_MISMATCH', async () => {
    endpoints.getStatus.mockResolvedValue({
      neo4j: { status: 'available' },
      llm: { configured: true, model: 'deepseek-v4-pro' },
      embedding: { model: 'MiniLM', local_files: true },
      reranker: { model: 'bge-reranker', local_files: true },
      domain: 'petroleum.yaml',
    });
    endpoints.getHealthz.mockResolvedValue({ status: 'alive', service: 'graphrag-api' });
    endpoints.getReadyz.mockResolvedValue({
      httpStatus: 503,
      status: 'not_ready',
      error_code: 'INDEX_DIMENSION_MISMATCH',
      checks: {
        vector_index: {
          status: 'dimension_mismatch',
          failed_role: 'chunk',
          index_dimension: 768,
          model_dimension: 384,
        },
        models: { embedding_loaded: true, reranker_loaded: true, llm_circuit_open: false },
      },
    });

    render(<StatusPage />);
    await waitFor(() => expect(screen.getByTestId('readyz-fault-alert')).toBeInTheDocument());
    expect(screen.getByTestId('readyz-fault-alert')).toHaveTextContent('INDEX_DIMENSION_MISMATCH');
    const matrix = screen.getByTestId('vector-index-matrix');
    expect(matrix.querySelector('[data-index-role="entity"]')).toBeInTheDocument();
    expect(matrix.querySelector('[data-index-role="chunk"]')).toHaveTextContent('768 ≠ 模型 384');
    expect(matrix.querySelector('[data-index-role="fact"]')).toBeInTheDocument();
  });
});
