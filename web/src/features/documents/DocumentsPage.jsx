import React, { useCallback, useEffect, useState } from 'react';
import { CircleHelp, FileText, RefreshCw, Sparkles } from 'lucide-react';
import { endpoints } from '../../api/endpoints';
import { useDocumentPolling } from '../../hooks/useDocumentPolling';
import { useConfirm } from '../../components/ConfirmDialog';
import { useToast } from '../../components/Toast';
import { ErrorBanner } from '../../components/ErrorBanner';
import { StatusBadge } from '../../components/StatusBadge';
import { ReplaceVersionModal } from './ReplaceVersionModal';
import { ManifestDrawer } from './ManifestDrawer';
import { UploadDropzone } from './UploadDropzone';

const STAGES = {
  queued: '等待处理',
  ocr_extracting: 'PDF 解析与 OCR 提取中',
  starting: '准备中',
  prepared: '已完成分块',
  extracting: '抽取知识',
  validating: '校验结构',
  building: '构建图谱',
  embedding: '生成向量',
  resolution_review: '同义消歧审查',
  publishing: '发布索引',
  published: '已发布',
  published_degraded: '降级发布',
  completed: '已完成',
  completed_degraded: '降级完成',
  replacing: 'V1→V2 原子替换中',
  failed: '处理失败',
  interrupted: '已中断',
  running: '处理中',
};

function toneForStatus(status) {
  if (status === 'completed' || status === 'published') return 'ok';
  if (status === 'failed' || status === 'interrupted') return 'error';
  if (status === 'completed_degraded' || status === 'published_degraded') return 'warn';
  return 'info';
}

export function DocumentsPage({ active = true, onNavigate }) {
  const [docs, setDocs] = useState([]);
  const [error, setError] = useState(null);
  const [gcSummary, setGcSummary] = useState(null);
  const [busy, setBusy] = useState(false);
  const [replaceTarget, setReplaceTarget] = useState(null);
  const [replaceBusy, setReplaceBusy] = useState(false);
  const [manifestState, setManifestState] = useState({
    open: false,
    loading: false,
    data: null,
    error: null,
  });

  const confirm = useConfirm();
  const { pushToast } = useToast();

  const load = useCallback(async () => {
    try {
      const list = await endpoints.listDocuments();
      setDocs(list);
    } catch (e) {
      setError(e);
    }
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  const polling = useDocumentPolling(docs, load, active, 2500);

  const handleUploadFile = async (file, verdict) => {
    setBusy(true);
    setError(null);
    setGcSummary(null);
    try {
      const res = verdict?.isPdf
        ? await endpoints.uploadDocumentFile(file)
        : await endpoints.uploadDocument(file.name, await file.text());
      if (res.existing) {
        pushToast({
          title: '文档已存在',
          message: '相同内容文档已入库；若任务失败可在列表中点击重试。',
          tone: 'warn',
        });
      } else {
        pushToast({
          title: verdict?.isPdf ? 'PDF 已提交解析入库' : '已加入入库队列',
          message: file.name,
        });
      }
      await load();
    } catch (err) {
      setError(err);
    } finally {
      setBusy(false);
    }
  };

  const handleReplaceConfirm = async (jobId, name, text) => {
    setReplaceBusy(true);
    setError(null);
    try {
      await endpoints.replaceDocument(jobId, name, text, true);
      pushToast({
        title: '已提交 V1→V2 原子替换任务',
        message: `${name} 正在后台切换版本`,
      });
      setReplaceTarget(null);
      await load();
    } catch (err) {
      setError(err);
    } finally {
      setReplaceBusy(false);
    }
  };

  const handleRemove = async (doc) => {
    const ok = await confirm({
      title: '确认执行图谱 GC 删除',
      message: `删除文档“${doc.name}”将同步清理其 Neo4j 分块、原子事实、专属关系与孤立实体，是否继续？`,
      confirmText: '确认清理删除',
      danger: true,
    });
    if (!ok) return;
    setError(null);
    try {
      const res = await endpoints.deleteDocument(doc.id);
      const gc = res.gc_report || {};
      setGcSummary({ name: doc.name, ...gc });
      pushToast({
        title: `已清理文档“${doc.name}”`,
        message:
          `Chunks ${gc.deleted_chunks || 0} · Facts ${gc.deleted_facts || 0} · ` +
          `关系删除 ${gc.deleted_relations || 0} · 关系更新 ${gc.updated_relations || 0} · ` +
          `孤立实体 ${gc.deleted_orphan_entities || 0}`,
      });
      await load();
    } catch (err) {
      setError(err);
    }
  };

  const openManifest = async (doc) => {
    setManifestState({ open: true, loading: true, data: null, error: null });
    try {
      const data = await endpoints.getDocumentManifest(doc.id);
      setManifestState({ open: true, loading: false, data, error: null });
    } catch (err) {
      setManifestState({ open: true, loading: false, data: null, error: err });
    }
  };

  return (
    <div className="page">
      <div className="page-heading">
        <div>
          <h1>文档生命周期管理</h1>
          <p>支持 PDF+OCR 多格式拖拽入库、Manifest 2.0 抽检、V1→V2 原子替换与图谱 GC。</p>
        </div>
      </div>

      <UploadDropzone
        busy={busy}
        onUploadFile={handleUploadFile}
        onValidationError={(msg) => setError({ errorCode: 'INPUT_ERROR', detail: msg })}
      />

      <div className="notice" data-testid="documents-notice">
        <CircleHelp size={16} />
        {gcSummary ? (
          <span data-testid="gc-report-summary">
            已清理“{gcSummary.name}”：Chunks {gcSummary.deleted_chunks ?? 0} / Facts{' '}
            {gcSummary.deleted_facts ?? 0} / 关系删除 {gcSummary.deleted_relations ?? 0} / 关系更新{' '}
            {gcSummary.updated_relations ?? 0} / 孤立实体 {gcSummary.deleted_orphan_entities ?? 0}
          </span>
        ) : (
          <span>
            支持 UTF-8 编码 TXT/MD；条件轮询：
            {polling ? '运行中（检测到进行中任务）' : '已静默待机（无活跃任务）'}。
          </span>
        )}
      </div>

      {error && <ErrorBanner error={error} onNavigate={onNavigate} />}

      <section className="panel">
        <div className="panelhead">
          <div>
            <h2>文档列表</h2>
            <p>查看处理进度、Manifest 详情、V1→V2 替换或图谱 GC 删除</p>
          </div>
          <button type="button" className="iconbtn" onClick={load} title="刷新列表">
            <RefreshCw size={16} />
          </button>
        </div>

        {docs.length === 0 ? (
          <div className="empty">
            <Sparkles size={22} />
            <strong>还没有文档</strong>
            <span>上传一份工程文档开始构建知识图谱。</span>
          </div>
        ) : (
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>文档名称</th>
                  <th>处理阶段</th>
                  <th>分块进度</th>
                  <th>更新时间</th>
                  <th>操作</th>
                </tr>
              </thead>
              <tbody>
                {docs.map((d) => {
                  const pct = d.total ? Math.min(100, Math.round(((d.done || 0) / d.total) * 100)) : 0;
                  const stageKey = d.status === 'running' ? d.stage : d.status;
                  return (
                    <tr key={d.id}>
                      <td>
                        <div className="docname">
                          <span className="fileicon">
                            <FileText size={16} />
                          </span>
                          <div>
                            {d.name}
                            <small>{d.id}</small>
                          </div>
                        </div>
                      </td>
                      <td>
                        <StatusBadge
                          tone={toneForStatus(d.status)}
                          label={STAGES[stageKey] || stageKey}
                        />
                        {d.error && (
                          <div style={{ color: '#bd5a55', fontSize: 12, marginTop: 4 }}>
                            {d.error}
                          </div>
                        )}
                      </td>
                      <td>
                        <div>{d.total ? `${d.done} / ${d.total} (${pct}%)` : '—'}</div>
                        {d.total > 0 && (
                          <div className="progress-track">
                            <div className="progress-fill" style={{ width: `${pct}%` }} />
                          </div>
                        )}
                      </td>
                      <td>{d.updated}</td>
                      <td>
                        <div className="doc-actions">
                          <button
                            type="button"
                            className="textbtn"
                            onClick={() => openManifest(d)}
                          >
                            Manifest
                          </button>
                          <button
                            type="button"
                            className="textbtn"
                            onClick={() => setReplaceTarget(d)}
                          >
                            替换 V2
                          </button>
                          {['failed', 'interrupted'].includes(d.status) && (
                            <button
                              type="button"
                              className="textbtn"
                              onClick={async () => {
                                try {
                                  await endpoints.retryDocument(d.id);
                                  await load();
                                } catch (err) {
                                  setError(err);
                                }
                              }}
                            >
                              重试
                            </button>
                          )}
                          <button
                            type="button"
                            className="textbtn danger-link"
                            onClick={() => handleRemove(d)}
                          >
                            删除
                          </button>
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>

      <ReplaceVersionModal
        doc={replaceTarget}
        busy={replaceBusy}
        onClose={() => setReplaceTarget(null)}
        onConfirm={handleReplaceConfirm}
      />
      <ManifestDrawer
        open={manifestState.open}
        loading={manifestState.loading}
        data={manifestState.data}
        error={manifestState.error}
        onClose={() => setManifestState((prev) => ({ ...prev, open: false }))}
      />
    </div>
  );
}
