import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src.retrieval.reranker import Reranker
from src.utils.pdf_ocr_extract import process_pdf


class P1RobustnessTests(unittest.TestCase):
    def test_ocr_rejects_empty_pdf_before_external_tools(self):
        with tempfile.TemporaryDirectory() as root:
            pdf = Path(root) / "empty.pdf"
            pdf.write_bytes(b"")
            with self.assertRaises(ValueError):
                process_pdf(pdf, Path(root) / "out", 300, "eng", None, False)

    def test_ocr_timeout_is_reported(self):
        with tempfile.TemporaryDirectory() as root:
            pdf = Path(root) / "sample.pdf"
            pdf.write_bytes(b"placeholder")
            class FakeDoc:
                page_count = 1
                def __len__(self): return 1
                def __getitem__(self, index): return object()
            fake_doc = FakeDoc()
            image = SimpleNamespace(save=lambda *args, **kwargs: None)
            with patch("fitz.open", return_value=fake_doc), patch("src.utils.pdf_ocr_extract._render_page_to_image", return_value=image), patch("pytesseract.image_to_string", side_effect=RuntimeError("timeout")):
                with self.assertRaisesRegex(RuntimeError, "OCR timeout"):
                    process_pdf(pdf, Path(root) / "out", 300, "eng", None, False)

    def test_reranker_caps_candidate_count(self):
        reranker = Reranker()
        reranker._model = SimpleNamespace(predict=lambda pairs, **kwargs: [0.5] * len(pairs))
        candidates = [{"path_text": str(i)} for i in range(150)]
        result = reranker.rerank("q", candidates, top_n=200)
        self.assertEqual(len(result), 100)


if __name__ == "__main__":
    unittest.main()
