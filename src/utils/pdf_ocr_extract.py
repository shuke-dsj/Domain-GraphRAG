from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import sys

from src.errors import ErrorCode, InputError, OCRError


def _require_module(module_name: str, install_hint: str) -> None:
    try:
        __import__(module_name)
    except Exception:  # pragma: no cover - import guard
        print(f"Missing dependency: {module_name}. {install_hint}")
        sys.exit(1)


def _resolve_tesseract_cmd(cli_value: str) -> str | None:
    if cli_value:
        return cli_value

    env_value = os.getenv("TESSERACT_CMD", "").strip()
    if env_value:
        return env_value

    return None


def _render_page_to_image(page, dpi: int):
    import fitz  # type: ignore
    from PIL import Image

    scale = dpi / 72.0
    matrix = fitz.Matrix(scale, scale)
    pix = page.get_pixmap(matrix=matrix, alpha=False)
    image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    return image


def _extract_embedded_images(doc, page, out_dir: Path, page_index: int) -> list[str]:
    image_paths: list[str] = []

    image_list = page.get_images(full=True)
    if not image_list:
        return image_paths

    for img_index, img in enumerate(image_list, start=1):
        xref = img[0]
        base_image = doc.extract_image(xref)
        ext = base_image.get("ext", "bin")
        img_bytes = base_image.get("image")
        if not img_bytes:
            continue

        filename = f"page_{page_index:04d}_img_{img_index:03d}.{ext}"
        target = out_dir / filename
        target.write_bytes(img_bytes)
        image_paths.append(filename)

    return image_paths


def _reconstruct_page_text_with_tables(ocr_data: dict) -> str:
    """将 pytesseract.image_to_data 的词块按垂直位置分行、水平列间距重建 Markdown 表格。"""
    texts = ocr_data.get("text") or []
    lefts = ocr_data.get("left") or []
    tops = ocr_data.get("top") or []
    heights = ocr_data.get("height") or []
    widths = ocr_data.get("width") or []
    if not texts or len(texts) != len(lefts) or len(texts) != len(tops):
        return ""

    words = []
    for i, raw_tok in enumerate(texts):
        tok = str(raw_tok or "").strip()
        if not tok:
            continue
        x = int(lefts[i] or 0)
        y = int(tops[i] or 0)
        h = int(heights[i] or 12) if i < len(heights) else 12
        w = int(widths[i] or max(8, len(tok) * 8)) if i < len(widths) else max(8, len(tok) * 8)
        words.append((y, x, x + w, h, tok))

    if not words:
        return ""
    words.sort(key=lambda item: (item[0], item[1]))
    median_h = max(10, sorted(w[3] for w in words)[len(words) // 2])
    y_tol = max(6, int(median_h * 0.65))

    rows: list[list[tuple[int, int, str]]] = []
    cur_row: list[tuple[int, int, str]] = []
    cur_y = words[0][0]
    for y, x1, x2, _h, tok in words:
        if cur_row and abs(y - cur_y) > y_tol:
            rows.append(sorted(cur_row, key=lambda item: item[0]))
            cur_row = [(x1, x2, tok)]
            cur_y = y
        else:
            cur_row.append((x1, x2, tok))
            cur_y = int((cur_y * (len(cur_row) - 1) + y) / len(cur_row))
    if cur_row:
        rows.append(sorted(cur_row, key=lambda item: item[0]))

    col_gap = max(24, int(median_h * 2.0))
    structured_rows: list[list[str]] = []
    for row in rows:
        cells: list[str] = []
        cell_buf = row[0][2]
        prev_x2 = row[0][1]
        for x1, x2, tok in row[1:]:
            if x1 - prev_x2 >= col_gap:
                cells.append(cell_buf.strip())
                cell_buf = tok
            else:
                joiner = " " if (cell_buf.isascii() and tok.isascii()) else ""
                cell_buf = f"{cell_buf}{joiner}{tok}"
            prev_x2 = max(prev_x2, x2)
        if cell_buf.strip():
            cells.append(cell_buf.strip())
        structured_rows.append(cells)

    out_lines: list[str] = []
    i = 0
    while i < len(structured_rows):
        if len(structured_rows[i]) >= 2:
            j = i + 1
            col_cnt = len(structured_rows[i])
            while j < len(structured_rows) and len(structured_rows[j]) >= 2 and abs(len(structured_rows[j]) - col_cnt) <= 1:
                j += 1
            if j - i >= 2:
                max_cols = max(len(r) for r in structured_rows[i:j])
                hdr = structured_rows[i] + [""] * (max_cols - len(structured_rows[i]))
                out_lines.append("| " + " | ".join(hdr) + " |")
                out_lines.append("| " + " | ".join(["---"] * max_cols) + " |")
                for data_row in structured_rows[i + 1:j]:
                    padded = data_row + [""] * (max_cols - len(data_row))
                    out_lines.append("| " + " | ".join(padded) + " |")
                i = j
                continue
        out_lines.append(" ".join(structured_rows[i]))
        i += 1
    return "\n".join(out_lines)


def _normalize_ocr_math_and_symbols(text: str) -> str:
    """清洗 OCR/PDF 公式与符号断行噪声，统一标准 LaTeX 定界符间距，提升公式与表注可读性。"""
    if not text:
        return ""
    # 修复 "$ \Delta p $" 定界符内侧多余空白
    cleaned = re.sub(r"\$\s+([^$\n]+?)\s+\$", r"$\1$", text)
    # 合并 OCR 常见上下标/分式断行碎片（如 "\n^2" 或 "_\n{T}"）
    cleaned = re.sub(r"([A-Za-z\u0370-\u03ff])\s*\n\s*([_^]\{?[A-Za-z0-9]+\}?)", r"\1\2", cleaned)
    # 规范常见希腊符号粘连噪声与连续空白行
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned


def _run_ocr_with_layout(pytesseract, image, *, lang: str, timeout: float) -> str:
    """优先调用 image_to_data 进行版面/表格结构识别，退化时调用 image_to_string。"""
    if hasattr(pytesseract, "image_to_data") and hasattr(pytesseract, "Output"):
        try:
            data = pytesseract.image_to_data(
                image,
                lang=lang,
                timeout=timeout,
                output_type=pytesseract.Output.DICT,
            )
            if isinstance(data, dict):
                reconstructed = _reconstruct_page_text_with_tables(data)
                if reconstructed.strip():
                    return _normalize_ocr_math_and_symbols(reconstructed)
        except RuntimeError:
            raise
        except Exception:
            pass
    return _normalize_ocr_math_and_symbols(pytesseract.image_to_string(image, lang=lang, timeout=timeout))


def process_pdf(
    pdf_path: Path,
    out_dir: Path,
    dpi: int,
    lang: str,
    tesseract_cmd: str | None,
    extract_embedded: bool,
    ocr_timeout: float = 120,
) -> None:
    import fitz  # type: ignore
    import pytesseract

    if tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = tesseract_cmd

    images_dir = out_dir / "images"
    text_dir = out_dir / "text"
    embedded_dir = out_dir / "embedded"

    images_dir.mkdir(parents=True, exist_ok=True)
    text_dir.mkdir(parents=True, exist_ok=True)
    if extract_embedded:
        embedded_dir.mkdir(parents=True, exist_ok=True)

    if dpi < 72 or dpi > 600:
        raise InputError("dpi must be between 72 and 600")
    if not pdf_path.is_file() or pdf_path.stat().st_size == 0:
        raise InputError("PDF file is missing or empty")
    try:
        doc = fitz.open(pdf_path)
    except Exception as exc:
        raise OCRError(
            f"unable to open PDF: {type(exc).__name__}",
            error_code=ErrorCode.OCR_FAILED,
        ) from exc

    pages_data: list[dict[str, object]] = []
    empty_pages = 0
    total_chars = 0
    try:
        if getattr(doc, "is_encrypted", False):
            raise InputError("PDF is encrypted and cannot be extracted without password")
        if doc.page_count == 0:
            raise InputError("PDF contains no pages")

        for page_index in range(len(doc)):
            page_number = page_index + 1
            page = doc[page_index]

            image = _render_page_to_image(page, dpi)
            image_name = f"page_{page_number:04d}.png"
            image_path = images_dir / image_name
            image.save(image_path, format="PNG")

            embedded_images: list[str] = []
            if extract_embedded:
                embedded_images = _extract_embedded_images(doc, page, embedded_dir, page_number)

            try:
                text = _run_ocr_with_layout(pytesseract, image, lang=lang, timeout=ocr_timeout)
            except RuntimeError as exc:
                raise OCRError(
                    f"OCR timeout or process failure on page {page_number}",
                    error_code=ErrorCode.OCR_FAILED,
                    detail={"page": page_number},
                ) from exc

            stripped = text.strip()
            if not stripped:
                empty_pages += 1
            total_chars += len(stripped)

            text_name = f"page_{page_number:04d}.txt"
            text_path = text_dir / text_name
            text_path.write_text(text, encoding="utf-8")

            pages_data.append(
                {
                    "page": page_number,
                    "image": f"images/{image_name}",
                    "text": f"text/{text_name}",
                    "char_count": len(stripped),
                    "embedded_images": [f"embedded/{p}" for p in embedded_images],
                }
            )

            print(f"Processed page {page_number}/{len(doc)}")
    finally:
        if hasattr(doc, "close"):
            doc.close()

    total_pages = len(pages_data)
    output = {
        "source_pdf": str(pdf_path),
        "dpi": dpi,
        "lang": lang,
        "quality": {
            "total_pages": total_pages,
            "empty_pages": empty_pages,
            "empty_page_rate": round(empty_pages / total_pages, 4) if total_pages else 0.0,
            "total_chars": total_chars,
        },
        "pages": pages_data,
    }

    output_path = out_dir / "output.json"
    temp_path = output_path.with_suffix(".tmp")
    temp_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    temp_path.replace(output_path)
    print(f"Done. Output saved to: {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract OCR text and images from a scanned PDF.")
    parser.add_argument("pdf", help="Path to the input PDF file")
    parser.add_argument("-o", "--out", default="output_pdf_ocr", help="Output directory")
    parser.add_argument("--dpi", type=int, default=300, help="Render DPI for page images")
    parser.add_argument("--lang", default="chi_sim+eng", help="Tesseract language(s)")
    parser.add_argument("--tesseract", default="", help="Path to tesseract.exe")
    parser.add_argument("--extract-embedded", action="store_true", help="Extract embedded images")

    args = parser.parse_args()
    pdf_path = Path(args.pdf)
    if not pdf_path.exists():
        print(f"PDF not found: {pdf_path}")
        sys.exit(1)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    _require_module("fitz", "Run: pip install pymupdf")
    _require_module("PIL", "Run: pip install pillow")
    _require_module("pytesseract", "Run: pip install pytesseract")

    tesseract_cmd = _resolve_tesseract_cmd(args.tesseract)
    if not tesseract_cmd:
        print("Tesseract not found. Set --tesseract or TESSERACT_CMD, or install it.")
        sys.exit(1)

    process_pdf(
        pdf_path=pdf_path,
        out_dir=out_dir,
        dpi=args.dpi,
        lang=args.lang,
        tesseract_cmd=tesseract_cmd,
        extract_embedded=args.extract_embedded,
    )


if __name__ == "__main__":
    main()
