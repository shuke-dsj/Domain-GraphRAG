import React, { createContext, useCallback, useContext, useState } from 'react';

const ConfirmContext = createContext(null);

export function ConfirmProvider({ children }) {
  const [dialog, setDialog] = useState(null);

  const confirm = useCallback(
    ({ title = '确认操作', message, confirmText = '确认', danger = false }) =>
      new Promise((resolve) => {
        setDialog({ title, message, confirmText, danger, resolve });
      }),
    []
  );

  const close = (accepted) => {
    if (dialog) {
      dialog.resolve(accepted);
      setDialog(null);
    }
  };

  return (
    <ConfirmContext.Provider value={confirm}>
      {children}
      {dialog && (
        <div className="modal-backdrop" role="dialog" aria-modal="true" aria-label={dialog.title}>
          <div className="modal-card">
            <h3>{dialog.title}</h3>
            <p>{dialog.message}</p>
            <div className="modal-footer">
              <button type="button" className="button secondary" onClick={() => close(false)}>
                取消
              </button>
              <button
                type="button"
                className={`button ${dialog.danger ? 'danger' : 'primary'}`}
                onClick={() => close(true)}
              >
                {dialog.confirmText}
              </button>
            </div>
          </div>
        </div>
      )}
    </ConfirmContext.Provider>
  );
}

export function useConfirm() {
  const ctx = useContext(ConfirmContext);
  if (!ctx) {
    return () => Promise.resolve(true);
  }
  return ctx;
}
