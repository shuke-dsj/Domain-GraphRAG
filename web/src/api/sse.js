import { ApiClientError, generateTraceId } from './client';

function dispatchSseEvent(eventName, dataStr, handlers) {
  let payload = {};
  if (dataStr) {
    try {
      payload = JSON.parse(dataStr);
    } catch {
      payload = { raw: dataStr };
    }
  }
  if (eventName === 'meta') handlers.onMeta?.(payload);
  else if (eventName === 'sources') handlers.onSources?.(payload);
  else if (eventName === 'delta') handlers.onDelta?.(payload);
  else if (eventName === 'done') handlers.onDone?.(payload);
  else if (eventName === 'error') handlers.onErrorEvent?.(payload);
}

export async function consumeSseReader(reader, handlers, signal) {
  const decoder = new TextDecoder('utf-8');
  let buffer = '';
  let curEvent = 'message';
  let dataLines = [];

  const flushBlock = () => {
    if (dataLines.length > 0) {
      dispatchSseEvent(curEvent, dataLines.join('\n'), handlers);
    }
    curEvent = 'message';
    dataLines = [];
  };

  const processLine = (rawLine) => {
    const line = rawLine.replace(/\r$/, '');
    if (line === '') {
      flushBlock();
      return;
    }
    if (line.startsWith(':')) return;
    if (line.startsWith('event:')) {
      curEvent = line.slice(6).trim() || 'message';
      return;
    }
    if (line.startsWith('data:')) {
      dataLines.push(line.slice(5).trimStart());
    }
  };

  while (true) {
    if (signal?.aborted) {
      await reader.cancel?.().catch(() => {});
      const abortErr = new Error('Aborted');
      abortErr.name = 'AbortError';
      throw abortErr;
    }
    const { done, value } = await reader.read();
    if (done) {
      const tail = decoder.decode();
      if (tail) buffer += tail;
      break;
    }
    buffer += decoder.decode(value, { stream: true });
    let newlineIdx = buffer.indexOf('\n');
    while (newlineIdx !== -1) {
      const line = buffer.slice(0, newlineIdx);
      buffer = buffer.slice(newlineIdx + 1);
      processLine(line);
      newlineIdx = buffer.indexOf('\n');
    }
  }

  if (buffer) processLine(buffer);
  flushBlock();
}

export async function streamAsk({
  question,
  sessionId,
  signal,
  onMeta,
  onSources,
  onDelta,
  onDone,
  onErrorEvent,
}) {
  const traceId = generateTraceId();
  const response = await fetch('/api/ask/stream', {
    method: 'POST',
    signal,
    headers: {
      'Content-Type': 'application/json',
      'X-Trace-ID': traceId,
    },
    body: JSON.stringify({ question, session_id: sessionId }),
  });
  const respTraceId = response.headers?.get?.('X-Trace-ID') || traceId;

  if (!response.ok) {
    const errBody = await response.json().catch(() => ({}));
    throw new ApiClientError({
      status: response.status,
      errorCode: errBody?.error_code || '',
      detail: errBody?.detail || errBody?.message || '流式问答请求失败',
      retryable: Boolean(errBody?.retryable),
      traceId: errBody?.trace_id || respTraceId,
    });
  }

  const reader = response.body?.getReader?.();
  if (!reader) {
    throw new ApiClientError({
      status: 500,
      errorCode: 'INTERNAL_ERROR',
      detail: '浏览器不支持可读流响应',
      retryable: false,
      traceId: respTraceId,
    });
  }

  await consumeSseReader(reader, { onMeta, onSources, onDelta, onDone, onErrorEvent }, signal);
  return respTraceId;
}
