import React from 'react';
import { FileCheck2, Table2, X } from 'lucide-react';
import { ErrorBanner } from '../../components/ErrorBanner';
import { RichTechnicalContent } from '../../components/RichTechnicalContent';

export function ManifestDrawer({ open, loading, data, error, onClose }) {
  if (!open) return null;

  const manifest = data?.manifest || {};
  const stats = data?.graph_stats || {};
  const previews = data?.chunk_previews || [];

  return (
    <div className="drawer-backdrop" role="dialog" aria-modal="true" aria-label="文档 Manifest 详情">
      <div className="drawer-panel">
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
          <h3 style={{ margin: 0, display: 'flex', alignItems: 'center', gap: 8 }}>
            <FileCheck2 size={18} /> Manifest 2.0 质检抽屉
          </h3>
          <button type="button" className="iconbtn" onClick={onClose} aria-label="关闭抽屉">
            <X size={18} />
          </button>
        </div>

        {loading && <p className="muted">正在加载文档 Manifest 与分块预览…</p>}
        {error && <ErrorBanner error={error} />}

        {data && !loading && (
          <div style={{ marginTop: 16, display: 'grid', gap: 14 }} data-testid="manifest-drawer-body">
            <div style={{ background: '#f6fafb', padding: 12, borderRadius: 8, fontSize: 13 }}>
              <div><strong>文档 ID：</strong>{data.document_id}</div>
              <div><strong>Schema 版本：</strong>{manifest.schema_version || '—'}</div>
              <div><strong>当前状态：</strong>{manifest.status || data.job?.status || '—'}</div>
              <div><strong>产物校验和：</strong>{manifest.outputs_checksum || '—'}</div>
              <div>
                <strong>图谱活跃统计：</strong>
                {stats.graph_stats_available
                  ? `Chunks ${stats.chunks} · Facts ${stats.facts}`
                  : '图谱暂未连接'}
              </div>
            </div>

            <div>
              <strong style={{ fontSize: 13 }}>活跃分块抽检（前 5 条）</strong>
              {previews.length === 0 ? (
                <p className="muted">暂无活跃分块预览</p>
              ) : (
                <div style={{ marginTop: 8, display: 'grid', gap: 8 }}>
                  {previews.map((c) => (
                    <div key={c.chunk_id} className="source">
                      <div className="source-head">
                        <strong>{c.chunk_id}</strong>
                        {c.contains_table && (
                          <span className="status-badge tone-info">
                            <Table2 size={11} /> 含表格
                          </span>
                        )}
                      </div>
                      <span className="source-breadcrumb">
                        {c.section_path || `位置 ${c.position ?? '—'}`}
                      </span>
                      <div className="source-rich-box">
                        <RichTechnicalContent content={c.preview || ''} />
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
