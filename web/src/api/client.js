export function generateTraceId() {
  if (typeof crypto !== 'undefined' && typeof crypto.getRandomValues === 'function') {
    const bytes = new Uint8Array(8);
    crypto.getRandomValues(bytes);
    return Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('');
  }
  return (Date.now().toString(16) + Math.random().toString(16).slice(2)).slice(0, 16).padEnd(16, '0');
}

export class ApiClientError extends Error {
  constructor({ status = 0, errorCode = '', detail = '', retryable = false, traceId = '' }) {
    super(detail || '请求失败');
    this.name = 'ApiClientError';
    this.status = status;
    this.errorCode = errorCode;
    this.detail = detail || '请求失败';
    this.retryable = retryable;
    this.traceId = traceId;
  }
}

export async function requestJson(url, options = {}) {
  const traceId = options.traceId || generateTraceId();
  const headers = {
    'Content-Type': 'application/json',
    'X-Trace-ID': traceId,
    ...(options.headers || {}),
  };
  const response = await fetch(url, {
    ...options,
    headers,
  });
  const respTraceId = response.headers?.get?.('X-Trace-ID') || traceId;
  const text = await response.text();
  let data = null;
  if (text) {
    try {
      data = JSON.parse(text);
    } catch {
      throw new ApiClientError({
        status: response.status,
        errorCode: 'INTERNAL_ERROR',
        detail: `响应非合法 JSON (${response.status})`,
        retryable: false,
        traceId: respTraceId,
      });
    }
  }
  if (!response.ok) {
    throw new ApiClientError({
      status: response.status,
      errorCode: data?.error_code || '',
      detail: data?.detail || data?.message || `请求失败 (${response.status})`,
      retryable: Boolean(data?.retryable),
      traceId: data?.trace_id || respTraceId,
    });
  }
  return data;
}

export function api(path, options = {}) {
  return requestJson(`/api${path}`, options);
}
