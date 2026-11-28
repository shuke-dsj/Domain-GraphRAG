import React, { createContext, useCallback, useContext, useRef, useState } from 'react';
import { Copy, X } from 'lucide-react';

const ToastContext = createContext(null);

export function ToastProvider({ children }) {
  const [items, setItems] = useState([]);
  const idRef = useRef(1);

  const dismiss = useCallback((id) => {
    setItems((prev) => prev.filter((item) => item.id !== id));
  }, []);

  const pushToast = useCallback(
    ({ title, message = '', tone = 'ok', traceId = '', duration = 5000 }) => {
      const id = idRef.current++;
      setItems((prev) => [...prev, { id, title, message, tone, traceId }]);
      if (duration > 0) {
        setTimeout(() => dismiss(id), duration);
      }
      return id;
    },
    [dismiss]
  );

  const copyTrace = async (traceId) => {
    try {
      await navigator.clipboard?.writeText(traceId);
    } catch {
      // Ignore clipboard rejection in restricted headless environments
    }
  };

  return (
    <ToastContext.Provider value={{ pushToast, dismiss }}>
      {children}
      <div className="toast-stack" aria-live="polite">
        {items.map((item) => (
          <div key={item.id} className={`toast-item toast-${item.tone}`} role="status">
            <div style={{ display: 'flex', justifyContent: 'space-between', gap: 8 }}>
              <strong>{item.title}</strong>
              <button
                type="button"
                className="iconbtn"
                aria-label="关闭通知"
                onClick={() => dismiss(item.id)}
              >
                <X size={14} />
              </button>
            </div>
            {item.message && <div style={{ marginTop: 4 }}>{item.message}</div>}
            {item.traceId && (
              <div style={{ marginTop: 6 }}>
                <span className="trace-chip">
                  Trace ID: {item.traceId}
                  <button
                    type="button"
                    className="iconbtn"
                    title="复制 Trace ID"
                    aria-label="复制 Trace ID"
                    onClick={() => copyTrace(item.traceId)}
                  >
                    <Copy size={12} />
                  </button>
                </span>
              </div>
            )}
          </div>
        ))}
      </div>
    </ToastContext.Provider>
  );
}

export function useToast() {
  return useContext(ToastContext) || { pushToast: () => {}, dismiss: () => {} };
}
