import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import fitz

from src.retrieval.atomic_tools import AtomicTools
from src.utils.pdf_ocr_extract import process_pdf


class P1E2EFixtureTests(unittest.TestCase):
    def test_real_pdf_fixture_renders_pages_and_records_manifest(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            pdf = root / "fixture.pdf"
            doc = fitz.open()
            page = doc.new_page()
            page.insert_text((72, 72), "Sandstone reservoir fixture")
            doc.save(pdf)
            doc.close()
            image = SimpleNamespace(save=lambda path, format=None: Path(path).write_bytes(b"png"))
            with patch("src.utils.pdf_ocr_extract._render_page_to_image", return_value=image), patch("pytesseract.image_to_string", return_value="Sandstone reservoir"):
                process_pdf(pdf, root / "out", 150, "eng", None, False)
            output = (root / "out" / "output.json")
            self.assertTrue(output.exists())
            self.assertEqual(len(__import__("json").loads(output.read_text(encoding="utf-8"))["pages"]), 1)

    def test_high_fanout_neighbor_limit_is_enforced(self):
        calls = {}
        client = SimpleNamespace(graph_name="g", run=lambda cypher, params: calls.setdefault("params", params) or [])
        AtomicTools(client).get_n_hop_neighbors("root", depth=2, limit=1000)
        self.assertEqual(calls["params"]["limit"], 30)


if __name__ == "__main__":
    unittest.main()
