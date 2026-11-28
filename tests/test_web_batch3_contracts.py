import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
import fitz

import src.web.app as web


class Batch3WebContractTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.data_patch = patch.object(web, "DATA", Path(self.tmp.name))
        self.db_patch = patch.object(web, "DB", Path(self.tmp.name) / "jobs.sqlite3")
        self.submit_patch = patch.object(web.executor, "submit")
        self.data_patch.start()
        self.db_patch.start()
        self.submit_patch.start()
        web.reset_runtime_caches()
        self.client = TestClient(web.app)
        self.client.__enter__()

    def tearDown(self):
        self.client.__exit__(None, None, None)
        web.reset_runtime_caches()
        self.submit_patch.stop()
        self.db_patch.stop()
        self.data_patch.stop()
        self.tmp.cleanup()

    def test_upload_multipart_validation_guards(self):
        empty_resp = self.client.post(
            "/api/documents/upload",
            files={"file": ("empty.txt", b"", "text/plain")},
        )
        self.assertEqual(empty_resp.status_code, 400)

        bad_ext = self.client.post(
            "/api/documents/upload",
            files={"file": ("malware.exe", b"MZ", "application/octet-stream")},
        )
        self.assertEqual(bad_ext.status_code, 400)

        bad_utf8 = self.client.post(
            "/api/documents/upload",
            files={"file": ("fake.txt", b"\xff\xfe\x00\x01binary", "text/plain")},
        )
        self.assertEqual(bad_utf8.status_code, 400)

    def test_upload_multipart_pdf_and_extract_text(self):
        pdf_path = Path(self.tmp.name) / "sample_table.pdf"
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((50, 60), "| Lithology | Porosity |\n| Sandstone | 18% |\nNMR T2 cutoff is 33ms.", fontsize=11)
        doc.save(pdf_path)
        doc.close()

        pdf_bytes = pdf_path.read_bytes()
        resp = self.client.post(
            "/api/documents/upload",
            files={"file": ("nmr_report.pdf", pdf_bytes, "application/pdf")},
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["name"], "nmr_report.pdf")
        self.assertEqual(body["status"], "queued")
        self.assertEqual(body["stage"], "ocr_extracting")
        self.assertFalse(body["existing"])
        self.assertEqual(web.executor.submit.call_count, 1)

        stored_pdf = Path(self.tmp.name) / "uploads" / f"{body['id']}.pdf"
        self.assertTrue(stored_pdf.is_file())

        extracted = web._extract_pdf_text(stored_pdf, body["id"])
        self.assertIn("Sandstone", extracted)
        self.assertIn("33ms", extracted)


if __name__ == "__main__":
    unittest.main()
