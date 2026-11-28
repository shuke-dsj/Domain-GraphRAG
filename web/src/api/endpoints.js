import { api, requestJson } from './client';

export const endpoints = {
  // Sessions
  listSessions: () => api('/sessions'),
  createSession: () => api('/sessions', { method: 'POST' }),
  getSession: (id) => api(`/sessions/${encodeURIComponent(id)}`),
  renameSession: (id, title) =>
    api(`/sessions/${encodeURIComponent(id)}`, {
      method: 'PATCH',
      body: JSON.stringify({ title }),
    }),
  deleteSession: (id) =>
    api(`/sessions/${encodeURIComponent(id)}`, { method: 'DELETE' }),

  // Documents
  listDocuments: () => api('/documents'),
  uploadDocument: (name, text) =>
    api('/documents', {
      method: 'POST',
      body: JSON.stringify({ name, text }),
    }),
  uploadDocumentFile: async (file) => {
    const form = new FormData();
    form.append('file', file);
    const traceId = Math.random().toString(16).slice(2, 18).padEnd(16, '0');
    const res = await fetch('/api/documents/upload', {
      method: 'POST',
      headers: { 'X-Trace-ID': traceId },
      body: form,
    });
    const body = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw {
        status: res.status,
        errorCode: body?.error_code || 'INPUT_ERROR',
        detail: body?.detail || body?.message || '文件上传失败',
        retryable: Boolean(body?.retryable),
        traceId: body?.trace_id || traceId,
      };
    }
    return body;
  },
  retryDocument: (id) =>
    api(`/documents/${encodeURIComponent(id)}/retry`, { method: 'POST' }),
  replaceDocument: (id, name, text, asyncMode = true) =>
    api(`/documents/${encodeURIComponent(id)}?async_mode=${asyncMode}`, {
      method: 'PUT',
      body: JSON.stringify({ name, text }),
    }),
  deleteDocument: (id) =>
    api(`/documents/${encodeURIComponent(id)}`, { method: 'DELETE' }),
  getDocumentManifest: (id) =>
    api(`/documents/${encodeURIComponent(id)}/manifest`),

  // Graph
  graphOverview: () => api('/graph/overview'),
  graphSearch: (entity, entityId = '', depth = 1, entityType = '') => {
    const params = new URLSearchParams();
    if (entity) params.set('entity', entity);
    if (entityId) params.set('entity_id', entityId);
    if (depth && depth !== 1) params.set('depth', String(depth));
    if (entityType) params.set('entity_type', entityType);
    return api(`/graph?${params.toString()}`);
  },
  graphNode: (target) => {
    const q =
      typeof target === 'string'
        ? `name=${encodeURIComponent(target)}`
        : target?.entity_id
          ? `entity_id=${encodeURIComponent(target.entity_id)}&name=${encodeURIComponent(target.name || '')}`
          : `name=${encodeURIComponent(target?.name || '')}`;
    return api(`/graph/node?${q}`);
  },
  graphShortestPath: ({ sourceName = '', targetName = '', sourceId = '', targetId = '', maxDepth = 4 }) => {
    const params = new URLSearchParams();
    if (sourceName) params.set('source_name', sourceName);
    if (targetName) params.set('target_name', targetName);
    if (sourceId) params.set('source_id', sourceId);
    if (targetId) params.set('target_id', targetId);
    params.set('max_depth', String(maxDepth));
    return api(`/graph/path?${params.toString()}`);
  },

  // Governance & Synonyms
  governanceOverview: () => api('/governance/overview'),
  governanceReview: (payload) =>
    api('/governance/review', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  rollbackSynonyms: (runId) =>
    api('/synonyms/rollback', {
      method: 'POST',
      body: JSON.stringify({ run_id: runId }),
    }),

  // Health & Status
  getStatus: () => api('/status'),
  getHealthz: () => requestJson('/healthz').catch((e) => ({ status: 'unreachable', error: e })),
  getReadyz: async () => {
    const res = await fetch('/readyz');
    const body = await res.json().catch(() => ({ status: 'error', error_code: 'INTERNAL_ERROR' }));
    return { httpStatus: res.status, ...body };
  },
};
