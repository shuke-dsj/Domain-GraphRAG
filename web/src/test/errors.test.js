import { describe, expect, it } from 'vitest';
import { ERROR_CODES, ERROR_CODE_GUIDE, describeError } from '../api/errors';
import { ApiClientError } from '../api/client';

describe('ERROR_CODE_GUIDE & describeError', () => {
  it('maps all 16 backend ErrorCodes cleanly without fallback', () => {
    expect(ERROR_CODES).toHaveLength(16);
    for (const code of ERROR_CODES) {
      expect(ERROR_CODE_GUIDE[code]).toBeDefined();
      const info = describeError(
        new ApiClientError({
          status: 500,
          errorCode: code,
          detail: `detail for ${code}`,
          retryable: ERROR_CODE_GUIDE[code].retryable,
          traceId: 'trace1234567890a',
        })
      );
      expect(info.errorCode).toBe(code);
      expect(info.title).not.toBe('请求未能完成');
      expect(info.guidance.length).toBeGreaterThan(4);
      expect(info.traceId).toBe('trace1234567890a');
    }
  });

  it('distinguishes retryable vs non-retryable guidance', () => {
    const retryableInfo = describeError({ errorCode: 'LLM_TIMEOUT' });
    expect(retryableInfo.retryable).toBe(true);

    const blockingInfo = describeError({ errorCode: 'INDEX_DIMENSION_MISMATCH' });
    expect(blockingInfo.retryable).toBe(false);
    expect(blockingInfo.actionRoute).toBe('status');
  });
});
