import React from 'react';
import { Copy, RefreshCw } from 'lucide-react';
import { describeError } from '../api/errors';

export function ErrorBanner({ error, onRetry = undefined, onNavigate = undefined }) {
  if (!error) return null;
  const info = describeError(error);

  const handleCopyTrace = async () => {
    if (!info.traceId) return;
    try {
      await navigator.clipboard?.writeText(info.traceId);
    } catch {
      // Ignore clipboard failure
    }
  };

  return (
    <div className="error-banner" role="alert" data-error-code={info.errorCode}>
      <div className="error-banner-head">
        <span>
          {info.title}
          {info.errorCode !== 'UNKNOWN_ERROR' ? ` (${info.errorCode})` : ''}
        </span>
        <div style={{ display: 'flex', gap: 8 }}>
          {info.retryable && onRetry && (
            <button type="button" className="button secondary compact" onClick={onRetry}>
              <RefreshCw size={13} /> 重试
            </button>
          )}
          {info.actionRoute && onNavigate && (
            <button
              type="button"
              className="button secondary compact"
              onClick={() => onNavigate(info.actionRoute)}
            >
              {info.actionLabel}
            </button>
          )}
        </div>
      </div>
      <div>{info.message}</div>
      <div className="error-banner-meta">
        <span>建议：{info.guidance}</span>
        {info.traceId && (
          <span className="trace-chip" data-testid="trace-id-chip">
            Trace ID: {info.traceId}
            <button
              type="button"
              className="iconbtn"
              title="复制 Trace ID"
              aria-label="复制 Trace ID"
              onClick={handleCopyTrace}
            >
              <Copy size={12} />
            </button>
          </span>
        )}
      </div>
    </div>
  );
}
