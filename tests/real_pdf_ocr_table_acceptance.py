"""Real PDF rendering, Tesseract OCR, TSV table reconstruction, and chunker header-continuation acceptance."""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import fitz

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.extraction.chunker import SmartChunker
from src.utils.pdf_ocr_extract import InputError, process_pdf


def _find_tesseract() -> str:
    candidates = [
        shutil.which("tesseract"),
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    ]
    for c in candidates:
        if c and Path(c).exists():
            return str(c)
    raise RuntimeError("Real tesseract.exe binary not found on host")


def _build_scanned_tabular_pdf(pdf_path: Path) -> None:
    """Create a 2-page PDF: first render vector text+table into raster image pages so no embedded text exists (real OCR)."""
    src_doc = fitz.open()
    p1 = src_doc.new_page(width=800, height=900)
    p1.insert_text((50, 60), "Well Logging Interpretation Standard", fontsize=18)
    p1.insert_text((50, 95), "1. Reservoir Classification and Thresholds", fontsize=14)
    rows_p1 = [
        ("Lithology", "Porosity(%)", "Shale(%)", "Permeability(mD)"),
        ("Sandstone", "14.5", "18.0", "12.4"),
        ("Siltstone", "10.2", "32.0", "2.1"),
        ("Shale", "3.8", "68.0", "0.02"),
        ("Carbonate", "8.6", "9.5", "4.8"),
    ]
    y = 140
    for col_names in rows_p1:
        p1.insert_text((50, y), col_names[0], fontsize=13)
        p1.insert_text((230, y), col_names[1], fontsize=13)
        p1.insert_text((390, y), col_names[2], fontsize=13)
        p1.insert_text((540, y), col_names[3], fontsize=13)
        y += 34

    p2 = src_doc.new_page(width=800, height=900)
    p2.insert_text((50, 60), "2. Logging Tool Physical Response", fontsize=14)
    p2.insert_text((50, 100), "Acoustic transit time DT increases when formation porosity increases.", fontsize=12)
    p2.insert_text((50, 130), "Density log RHOB decreases in gas-bearing sandstone intervals.", fontsize=12)

    img_doc = fitz.open()
    for page in src_doc:
        pix = page.get_pixmap(dpi=200)
        img_page = img_doc.new_page(width=page.rect.width, height=page.rect.height)
        img_page.insert_image(img_page.rect, stream=pix.tobytes("png"))
    img_doc.save(pdf_path)
    img_doc.close()
    src_doc.close()


def _build_encrypted_pdf(pdf_path: Path) -> None:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Confidential logging curve report")
    doc.save(
        pdf_path,
        encryption=fitz.PDF_ENCRYPT_AES_256,
        user_pw="secret123",
        owner_pw="owner456",
    )
    doc.close()


def main() -> None:
    tesseract_cmd = _find_tesseract()
    workspace_tessdata = PROJECT_ROOT / ".tesseract" / "tessdata"
    if (workspace_tessdata / "chi_sim.traineddata").exists():
        os.environ["TESSDATA_PREFIX"] = str(workspace_tessdata)
        lang = "chi_sim+eng" if (workspace_tessdata / "eng.traineddata").exists() else "eng"
    else:
        lang = "eng"

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        scan_pdf = root / "scanned_tables.pdf"
        out_dir = root / "ocr_out"
        enc_pdf = root / "encrypted.pdf"
        _build_scanned_tabular_pdf(scan_pdf)
        _build_encrypted_pdf(enc_pdf)

        t0 = time.perf_counter()
        process_pdf(
            pdf_path=scan_pdf,
            out_dir=out_dir,
            dpi=200,
            lang=lang,
            tesseract_cmd=tesseract_cmd,
            extract_embedded=True,
            ocr_timeout=60,
        )
        elapsed = time.perf_counter() - t0

        manifest = json.loads((out_dir / "output.json").read_text(encoding="utf-8"))
        assert len(manifest["pages"]) == 2, f"Expected 2 pages, got {manifest['pages']}"
        p1_txt = (out_dir / "text" / "page_0001.txt").read_text(encoding="utf-8")
        p2_txt = (out_dir / "text" / "page_0002.txt").read_text(encoding="utf-8")
        assert "|" in p1_txt and "---" in p1_txt, f"Expected Markdown table in OCR output:\n{p1_txt}"
        assert "Sandstone" in p1_txt and "14.5" in p1_txt, f"Missing expected table row in:\n{p1_txt}"
        assert "DT" in p2_txt or "RHOB" in p2_txt, f"Missing page 2 OCR content:\n{p2_txt}"

        # Feed HTML/large-table text into SmartChunker to verify header continuation (P1-03)
        table_html = (
            "<table><tr><th>Lithology</th><th>Porosity(%)</th><th>Shale(%)</th></tr>"
            + "".join(
                f"<tr><td>Zone_{i} Sandstone Formation With Detailed Petrophysical Reservoir Evaluation Notes Number {i}</td><td>{10.0 + i * 0.2:.1f}</td><td>{15 + i}</td></tr>"
                for i in range(60)
            )
            + "</table>"
        )
        chunker = SmartChunker(target_tokens=120, min_tokens=40)
        chunks = chunker.chunk(p1_txt + "\n\n" + table_html, source_doc="scanned_tables.pdf")
        table_chunks = [c for c in chunks if "Zone_" in c.text]
        assert len(table_chunks) >= 2, f"Expected multi-chunk table split, got {len(table_chunks)}"
        for tc in table_chunks:
            assert "| Lithology | Porosity(%) | Shale(%) |" in tc.text, (
                f"Split table chunk missing header continuation:\n{tc.text[:250]}"
            )

        # Encrypted PDF must raise InputError cleanly
        encrypted_blocked = False
        try:
            process_pdf(
                pdf_path=enc_pdf,
                out_dir=root / "enc_out",
                dpi=150,
                lang="eng",
                tesseract_cmd=tesseract_cmd,
                extract_embedded=True,
                ocr_timeout=30,
            )
        except InputError:
            encrypted_blocked = True
        assert encrypted_blocked, "Encrypted PDF did not raise InputError"

        report = {
            "tesseract_cmd": tesseract_cmd,
            "lang": lang,
            "pages": len(manifest["pages"]),
            "elapsed_sec": round(elapsed, 3),
            "page1_has_markdown_table": True,
            "split_table_chunks": len(table_chunks),
            "all_split_chunks_keep_header": True,
            "encrypted_pdf_raised_input_error": encrypted_blocked,
        }
        print("PDF_OCR_TABLE_ACCEPTANCE_OK", json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
