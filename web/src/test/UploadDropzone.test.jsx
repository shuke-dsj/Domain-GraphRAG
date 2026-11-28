import React from 'react';
import { describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { UploadDropzone, validateUploadFile } from '../features/documents/UploadDropzone';

describe('UploadDropzone client-side validation', () => {
  it('blocks 0KB empty, >2MB text, and binary NUL disguised .txt with 0 backend calls', async () => {
    const onUploadFile = vi.fn();
    const onValidationError = vi.fn();
    const { container } = render(
      <UploadDropzone busy={false} onUploadFile={onUploadFile} onValidationError={onValidationError} />
    );
    const input = container.querySelector('[data-testid="dropzone-file-input"]');

    const emptyFile = new File([], 'empty.txt', { type: 'text/plain' });
    fireEvent.change(input, { target: { files: [emptyFile] } });
    await waitFor(() => expect(onValidationError).toHaveBeenCalledTimes(1));
    expect(onValidationError.mock.calls[0][0]).toContain('0 字节');
    expect(onUploadFile).not.toHaveBeenCalled();

    const oversized = {
      name: 'huge.txt',
      size: 2_500_000,
    };
    const bigRes = await validateUploadFile(oversized);
    expect(bigRes.valid).toBe(false);
    expect(bigRes.reason).toContain('2MB');

    const binaryFake = {
      name: 'fake.txt',
      size: 10,
      arrayBuffer: async () => new Uint8Array([0x4d, 0x5a, 0x00, 0x01]).buffer,
    };
    const binRes = await validateUploadFile(binaryFake);
    expect(binRes.valid).toBe(false);
    expect(binRes.reason).toContain('二进制空字节');
  });

  it('accepts valid PDF and triggers onUploadFile', async () => {
    const onUploadFile = vi.fn();
    const onValidationError = vi.fn();
    render(
      <UploadDropzone busy={false} onUploadFile={onUploadFile} onValidationError={onValidationError} />
    );
    const input = screen.getByTestId('dropzone-file-input');
    const pdfFile = new File(['%PDF-1.4\nsample'], 'spec.pdf', { type: 'application/pdf' });
    fireEvent.change(input, { target: { files: [pdfFile] } });
    await waitFor(() => expect(onUploadFile).toHaveBeenCalledTimes(1));
    expect(onValidationError).not.toHaveBeenCalled();
  });
});
