import React, { useState } from 'react';
import { FileUp, Upload } from 'lucide-react';

const MAX_TEXT_BYTES = 2_000_000;
const MAX_PDF_BYTES = 25_000_000;

export async function validateUploadFile(file) {
  if (!file) return { valid: false, reason: '未选择文件' };
  const name = file.name || '';
  if (!/\.(pdf|txt|md)$/i.test(name)) {
    return { valid: false, reason: '仅支持 .pdf、.txt 或 .md 格式文件。' };
  }
  if (file.size === 0) {
    return { valid: false, reason: '上传文件为空 (0 字节)，请选择包含有效内容的文档。' };
  }

  const isPdf = /\.pdf$/i.test(name);
  if (isPdf) {
    if (file.size > MAX_PDF_BYTES) {
      return { valid: false, reason: 'PDF 文件大小不能超过 25MB。' };
    }
    return { valid: true, isPdf: true };
  }

  if (file.size > MAX_TEXT_BYTES) {
    return {
      valid: false,
      reason: 'TXT/Markdown 文本超过 2MB 上限，请拆分后上传或使用 PDF 格式。',
    };
  }

  const buf = typeof file.arrayBuffer === 'function' ? await file.arrayBuffer() : null;
  if (buf) {
    const bytes = new Uint8Array(buf);
    if (bytes.includes(0)) {
      return { valid: false, reason: '检测到二进制空字节，请确认文件为纯文本而非伪装后缀。' };
    }
    try {
      const decoded = new TextDecoder('utf-8', { fatal: true }).decode(bytes);
      if (!decoded.trim()) {
        return { valid: false, reason: '文本文件内容全部为空白字符。' };
      }
    } catch {
      return { valid: false, reason: '文本文件非合法 UTF-8 编码，请转码后重试。' };
    }
  }
  return { valid: true, isPdf: false };
}

export function UploadDropzone({ busy, onUploadFile, onValidationError }) {
  const [dragging, setDragging] = useState(false);

  const handleFiles = async (fileList) => {
    const file = fileList?.[0];
    if (!file || busy) return;
    const verdict = await validateUploadFile(file);
    if (!verdict.valid) {
      onValidationError?.(verdict.reason);
      return;
    }
    await onUploadFile?.(file, verdict);
  };

  return (
    <div
      data-testid="upload-dropzone"
      onDragOver={(e) => {
        e.preventDefault();
        setDragging(true);
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={(e) => {
        e.preventDefault();
        setDragging(false);
        handleFiles(e.dataTransfer?.files);
      }}
      style={{
        border: `2px dashed ${dragging ? '#118878' : '#cbd9e4'}`,
        background: dragging ? '#e8f6f2' : '#f9fbfd',
        borderRadius: 10,
        padding: '16px 20px',
        marginBottom: 16,
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'space-between',
        gap: 14,
        flexWrap: 'wrap',
      }}
    >
      <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
        <span className="fileicon" style={{ width: 38, height: 38 }}>
          <FileUp size={18} />
        </span>
        <div>
          <strong style={{ fontSize: 13.5 }}>拖拽或选择工程文档入库（支持 PDF+OCR / MD / TXT）</strong>
          <div className="muted" style={{ fontSize: 12, marginTop: 2 }}>
            前置预检：自动拦截 0KB 空文件、超 2MB 纯文本与非法二进制/编码文件
          </div>
        </div>
      </div>

      <label className="button primary">
        <Upload size={15} />
        {busy ? '正在上传…' : '选择文件上传'}
        <input
          hidden
          type="file"
          data-testid="dropzone-file-input"
          accept=".pdf,.txt,.md,application/pdf,text/plain,text/markdown"
          disabled={busy}
          onChange={async (e) => {
            await handleFiles(e.target.files);
            e.target.value = '';
          }}
        />
      </label>
    </div>
  );
}
