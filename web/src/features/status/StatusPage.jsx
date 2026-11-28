import React, { useCallback, useEffect, useState } from 'react';
import { RefreshCw } from 'lucide-react';
import { endpoints } from '../../api/endpoints';
import { ErrorBanner } from '../../components/ErrorBanner';
import { StatusBadge } from '../../components/StatusBadge';

const VECTOR_ROLES = ['entity', 'chunk', 'fact'];

export function StatusPage({ onHealthChange }) {
  const [data, setData] = useState(null);
  const [health, setHealth] = useState(null);
  const [ready, setReady] = useState(null);
  const [error, setError] = useState(null);

  const load = useCallback(async () => {
    setError(null);
    try {
      const [st, hz, rz] = await Promise.all([
        endpoints.getStatus(),
        endpoints.getHealthz(),
        endpoints.getReadyz(),
      ]);
      setData(st);
      setHealth(hz);
      setReady(rz);
      onHealthChange?.(rz);
    } catch (e) {
      setError(e);
    }
  }, [onHealthChange]);

  useEffect(() => {
    load();
  }, [load]);

  const checks = ready?.checks || {};
  const vi = checks.vector_index || {};
  const models = checks.models || {};
  const indexes = vi.indexes || {};
  const failedRole = vi.failed_role || '';

  const rows = data
    ? [
        [
          'Liveness 存活探针 (/healthz)',
          health?.status === 'alive' ? `alive · ${health.service || 'graphrag-api'}` : '不可达',
          health?.status === 'alive',
        ],
        [
          'Neo4j 数据库',
          data.neo4j?.status === 'available'
            ? `连接正常 (图空间: ${checks.neo4j?.graph || '—'})`
            : '连接不可用',
          data.neo4j?.status === 'available',
        ],
        [
          '语言模型与熔断器',
          `${data.llm?.configured ? `已配置 · ${data.llm.model}` : '未配置 API Key'} · 熔断:${
            models.llm_circuit_open ? '已打开' : '正常'
          }`,
          Boolean(data.llm?.configured && !models.llm_circuit_open),
        ],
        [
          '嵌入模型',
          `${data.embedding?.model || '—'} · ${
            models.embedding_loaded
              ? '已预热加载'
              : data.embedding?.local_files
                ? '本地存在'
                : '未找到'
          }`,
          Boolean(models.embedding_loaded || data.embedding?.local_files),
        ],
        [
          '中文重排序模型',
          `${data.reranker?.model || '—'} · ${
            models.reranker_loaded
              ? 'CrossEncoder 已加载'
              : data.reranker?.local_files
                ? '本地存在'
                : '未加载'
          }`,
          Boolean(models.reranker_loaded || data.reranker?.local_files),
        ],
        ['领域配置', data.domain || '—', true],
      ]
    : [];

  return (
    <div className="page">
      <div className="page-heading">
        <div>
          <h1>系统状态与分级探针</h1>
          <p>实时检测 /healthz、/readyz、三类版本化向量索引维度与模型熔断状态。</p>
        </div>
        <button type="button" className="button secondary" onClick={load}>
          <RefreshCw size={15} /> 刷新状态
        </button>
      </div>

      {error && <ErrorBanner error={error} onRetry={load} />}

      {ready && ready.status !== 'ready' && (
        <div
          className="error-banner"
          data-testid="readyz-fault-alert"
          style={{ marginBottom: 16 }}
        >
          <div className="error-banner-head">
            <span>Readiness 探针告警：{ready.error_code || ready.status}</span>
          </div>
          <div>
            {ready.error_code === 'INDEX_DIMENSION_MISMATCH'
              ? `索引维度 (${vi.index_dimension}) 与模型维度 (${vi.model_dimension}) 冲突（角色：${
                  failedRole || '—'
                }）。请重建索引或校准 config.yaml。`
              : `故障角色：${failedRole || '系统依赖'} · 当前状态：${vi.state || vi.status || ready.status}`}
          </div>
        </div>
      )}

      <section className="panel" style={{ maxWidth: 960, marginBottom: 16 }}>
        <div className="panelhead">
          <div>
            <h2>三类版本化向量索引矩阵 (/readyz)</h2>
            <p>分别核验 entity / chunk / fact 索引的 ONLINE 状态与向量维度对齐情况</p>
          </div>
          <StatusBadge
            tone={vi.status === 'online' ? 'ok' : 'error'}
            label={vi.status === 'online' ? `全部 ONLINE (dim=${vi.dimension})` : ready?.error_code || '未就绪'}
          />
        </div>
        <div className="table-wrap">
          <table className="data-table" data-testid="vector-index-matrix">
            <thead>
              <tr>
                <th>索引角色</th>
                <th>索引名称</th>
                <th>维度对账</th>
                <th>状态</th>
              </tr>
            </thead>
            <tbody>
              {VECTOR_ROLES.map((role) => {
                const idxInfo = indexes[role];
                const isFailed = failedRole === role;
                const ok = !isFailed && vi.status === 'online' && Boolean(idxInfo);
                return (
                  <tr key={role} data-index-role={role}>
                    <td><strong>{role}</strong></td>
                    <td>{idxInfo?.name || '—'}</td>
                    <td>
                      {isFailed && vi.status === 'dimension_mismatch'
                        ? `索引 ${vi.index_dimension} ≠ 模型 ${vi.model_dimension}`
                        : idxInfo?.dimension ?? vi.dimension ?? '—'}
                    </td>
                    <td>
                      <StatusBadge
                        tone={ok ? 'ok' : 'error'}
                        label={ok ? 'ONLINE' : isFailed ? (vi.state || vi.status || 'FAULT') : 'UNAVAILABLE'}
                      />
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      <section className="panel" style={{ maxWidth: 960 }}>
        <div className="panelhead">
          <div>
            <h2>运行环境探针 ({ready?.status || '—'})</h2>
            <p>包含 Neo4j、Embedding、中文重排模型与 LLM 熔断状态校验</p>
          </div>
          <StatusBadge
            tone={ready?.status === 'ready' ? 'ok' : 'error'}
            label={ready?.status === 'ready' ? '就绪' : '需检查'}
          />
        </div>

        {data && (
          <div>
            {rows.map(([name, value, ok]) => (
              <div className="status-row" key={name}>
                <div>
                  <strong>{name}</strong>
                  <div style={{ color: '#7a8a98', fontSize: 12, marginTop: 4 }}>{value}</div>
                </div>
                <StatusBadge tone={ok ? 'ok' : 'error'} label={ok ? '正常' : '需检查'} />
              </div>
            ))}
          </div>
        )}
      </section>
    </div>
  );
}
