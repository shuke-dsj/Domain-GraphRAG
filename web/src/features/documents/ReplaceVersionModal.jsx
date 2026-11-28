import React, { useState } from 'react';
import { Upload } from 'lucide-react';

export function ReplaceVersionModal({ doc, onClose, onConfirm, busy }) {
  const [newFile, setNewFile] = useState(null);
  const [newText, setNewText] = useState('');
  const [localError, setLocalError] = useState('');

  if (!doc) return null;

  const handleFileChange = async (e) => {
    const file = e.target.files?.[0];
    setLocalError('');
    if (!file) {
      setNewFile(null);
      setNewText('');
      return;
    }
    if (!/\.(txt|md)$/i.test(file.name)) {
      setLocalError('当前替换向导仅支持 .txt 或 .md 文件');
      return;
    }
    const text = await file.text();
    if (!text.trim()) {
      setLocalError('文件内容不能为空');
      return;
    }
    setNewFile(file);
    setNewText(text);
  };

  return (
    <div className="modal-backdrop" role="dialog" aria-modal="true" aria-label="替换文档版本">
      <div className="modal-card">
        <h3>原子版本替换 (V1 → V2)</h3>
        <p className="muted" style={{ marginTop: 4 }}>
          后台将先完成 V2 抽图与入库，并在单事务内切换 is_active 后清理 V1 残留，保证查询零停机。
        </p>
        <div style={{ background: '#f6f9fb', padding: 12, borderRadius: 8, fontSize: 13 }}>
          <div>
            <strong>当前文档 (V1)：</strong>
            {doc.name}
          </div>
          <div style={{ color: '#7a8a98', marginTop: 4 }}>文档 ID: {doc.id}</div>
        </div>
        <div style={{ marginTop: 14 }}>
          <label className="button secondary" style={{ width: '100%' }}>
            <Upload size={15} />
            {newFile ? `已选择 V2：${newFile.name} (${newText.length} 字符)` : '选择新版文档 (.txt / .md)'}
            <input
              hidden
              type="file"
              accept=".txt,.md,text/plain,text/markdown"
              onChange={handleFileChange}
              disabled={busy}
            />
          </label>
        </div>
        {localError && (
          <div className="error-banner" style={{ marginTop: 10 }}>
            {localError}
          </div>
        )}
        <div className="modal-footer">
          <button type="button" className="button secondary" onClick={onClose} disabled={busy}>
            取消
          </button>
          <button
            type="button"
            className="button primary"
            data-testid="confirm-replace-btn"
            disabled={busy || !newFile || !newText}
            onClick={() => onConfirm(doc.id, newFile.name, newText)}
          >
            {busy ? '正在提交替换…' : '执行 V1→V2 原子替换'}
          </button>
        </div>
      </div>
    </div>
  );
}
