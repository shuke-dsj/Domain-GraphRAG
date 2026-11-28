import { describe, expect, it, vi } from 'vitest';
import { consumeSseReader } from '../api/sse';

function makeChunkedReader(rawText, chunkSizes) {
  const bytes = new TextEncoder().encode(rawText);
  let offset = 0;
  let sizeIdx = 0;
  return {
    async read() {
      if (offset >= bytes.length) return { done: true, value: undefined };
      const size = chunkSizes[sizeIdx % chunkSizes.length];
      sizeIdx += 1;
      const slice = bytes.slice(offset, offset + size);
      offset += slice.length;
      return { done: false, value: slice };
    },
    cancel: vi.fn(async () => {}),
  };
}

describe('consumeSseReader', () => {
  it('reassembles 1-byte and 3-byte split UTF-8 Chinese chunks and multi-event packets', async () => {
    const events = [
      { ev: 'meta', data: { resolved_query: '砂岩孔隙度范围', intent: 'local', trace_id: 'abcd1234abcd1234' } },
      { ev: 'sources', data: { paths: [{ entities: ['砂岩'] }], sources: [{ chunk_id: 'c1', text: '测试原文' }] } },
      { ev: 'delta', data: { text: '| 岩性 | 孔隙度 |\n|---|---|\n' } },
      { ev: 'delta', data: { text: '| 砂岩 | 18% [c1] |' } },
      {
        ev: 'done',
        data: {
          answer: '| 岩性 | 孔隙度 |\n|---|---|\n| 砂岩 | 18% [c1] |',
          retrieval_status: 'ok',
          claims: [{ text: '砂岩18%', citation_ids: ['c1'], supported: true }],
          metrics: { total_ms: 42.5 },
        },
      },
    ];
    const wire = events.map((e) => `event: ${e.ev}\ndata: ${JSON.stringify(e.data)}\n\n`).join('');

    // Deliberately split mid-UTF-8 sequences (1-byte, 3-byte, 2-byte, and giant 120-byte sticky chunk)
    const reader = makeChunkedReader(wire, [1, 3, 2, 1, 120, 2]);
    let answer = '';
    let meta = null;
    let sources = null;
    let done = null;

    await consumeSseReader(reader, {
      onMeta: (p) => { meta = p; },
      onSources: (p) => { sources = p; },
      onDelta: (p) => { answer += p.text || ''; },
      onDone: (p) => { done = p; },
    });

    expect(meta.resolved_query).toBe('砂岩孔隙度范围');
    expect(sources.sources[0].chunk_id).toBe('c1');
    expect(answer).toBe('| 岩性 | 孔隙度 |\n|---|---|\n| 砂岩 | 18% [c1] |');
    expect(done.claims).toHaveLength(1);
    expect(done.metrics.total_ms).toBe(42.5);
  });

  it('aborts immediately when AbortSignal is triggered and forwards error events', async () => {
    const controller = new AbortController();
    const wire = 'event: error\ndata: {"error_code":"LLM_TIMEOUT","message":"timeout","retryable":true}\n\n';
    const errSpy = vi.fn();
    await consumeSseReader(makeChunkedReader(wire, [500]), { onErrorEvent: errSpy }, controller.signal);
    expect(errSpy).toHaveBeenCalledWith({ error_code: 'LLM_TIMEOUT', message: 'timeout', retryable: true });

    controller.abort();
    const reader = makeChunkedReader('event: delta\ndata: {"text":"hi"}\n\n', [10]);
    await expect(consumeSseReader(reader, {}, controller.signal)).rejects.toMatchObject({ name: 'AbortError' });
    expect(reader.cancel).toHaveBeenCalled();
  });
});
