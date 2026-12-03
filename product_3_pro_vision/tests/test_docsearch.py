"""Tests for docsearch.py - filename, content and record search."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PRODUCT = ROOT / "product_3_pro_vision"
for extra in (str(PRODUCT), str(ROOT / "tools")):
    if extra not in sys.path:
        sys.path.insert(0, extra)

import docsearch                                    # noqa: E402


class FilenameSearchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "HR").mkdir()
        (self.root / "HR" / "hr_policy_2026.pdf").write_bytes(b"%PDF-1.4 fake")
        (self.root / "finance").mkdir()
        (self.root / "finance" / "hr_expenses.xlsx").write_bytes(b"x")
        (self.root / "random.txt").write_text("no doc suffix")

    def tearDown(self):
        self.tmp.cleanup()

    def test_finds_nested_match_case_insensitive(self):
        rows = docsearch.search_filenames(self.root, "hr")
        names = {r["name"] for r in rows}
        self.assertIn("hr_policy_2026.pdf", names)
        # hr_expenses.xlsx is a real "hr" name match but .xlsx is not a readable
        # document suffix, so filename search correctly ignores it.
        self.assertNotIn("hr_expenses.xlsx", names)
        self.assertNotIn("random.txt", names)          # unsupported suffix skipped

    def test_empty_query_returns_nothing(self):
        self.assertEqual(docsearch.search_filenames(self.root, "  "), [])

    def test_missing_root_returns_empty(self):
        self.assertEqual(docsearch.search_filenames(self.root / "nope", "hr"), [])

    def test_max_results_cap(self):
        for i in range(5):
            (self.root / f"hr_doc_{i}.pdf").write_bytes(b"x")
        rows = docsearch.search_filenames(self.root, "hr", max_results=3)
        self.assertEqual(len(rows), 3)


class ContentSearchTests(unittest.TestCase):
    def test_stubbed_transcribe_finds_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            doc = Path(tmp) / "a.pdf"
            doc.write_bytes(b"%PDF")
            calls = []

            def fake_transcribe(path, **kw):
                calls.append(str(path))
                return "Invoice for ACME Industries, total due", "text-layer"

            rows = docsearch.search_content([doc], "acme", transcribe=fake_transcribe)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["engine"], "text-layer")
            self.assertIn("ACME", rows[0]["snippet"])
            self.assertEqual(calls, [str(doc)])

    def test_no_match_returns_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            doc = Path(tmp) / "b.pdf"
            doc.write_bytes(b"%PDF")
            rows = docsearch.search_content(
                [doc], "zzz", transcribe=lambda p, **kw: ("nothing here", "text-layer"))
            self.assertEqual(rows, [])

    def test_vision_matches_are_labelled(self):
        with tempfile.TemporaryDirectory() as tmp:
            doc = Path(tmp) / "scan.pdf"
            doc.write_bytes(b"%PDF")
            rows = docsearch.search_content(
                [doc], "needle",
                transcribe=lambda p, **kw: ("a needle in a haystack", "vision"))
            self.assertEqual(rows[0]["engine"], "vision")

    def test_unsupported_files_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            doc = Path(tmp) / "note.txt"
            doc.write_text("acme")
            called = []
            rows = docsearch.search_content(
                [doc], "acme",
                transcribe=lambda p, **kw: called.append(1) or ("acme", "text-layer"))
            self.assertEqual(rows, [])
            self.assertEqual(called, [])

    def test_cancel_stops_scan(self):
        import threading
        with tempfile.TemporaryDirectory() as tmp:
            docs = []
            for i in range(3):
                p = Path(tmp) / f"d{i}.pdf"
                p.write_bytes(b"%PDF")
                docs.append(p)
            cancel = threading.Event()
            cancel.set()
            rows = docsearch.search_content(
                docs, "x", transcribe=lambda p, **kw: ("x", "text-layer"), cancel=cancel)
            self.assertEqual(rows, [])

    def test_one_bad_file_does_not_kill_scan(self):
        with tempfile.TemporaryDirectory() as tmp:
            good = Path(tmp) / "good.pdf"
            good.write_bytes(b"%PDF")

            def flaky(path, **kw):
                if "bad" in str(path):
                    raise RuntimeError("boom")
                return "target text", "text-layer"

            bad = Path(tmp) / "bad.pdf"
            bad.write_bytes(b"%PDF")
            rows = docsearch.search_content([bad, good], "target", transcribe=flaky)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["path"], str(good))


class RecordSearchTests(unittest.TestCase):
    ROWS = [
        {"vendor": "ACME Corp", "invoice_number": "INV-1", "file": "acme.pdf",
         "notes": "ok", "source": "acme.pdf"},
        {"vendor": "Beta LLC", "invoice_number": "B-2", "file": "beta.pdf",
         "notes": "", "source": "beta.pdf"},
    ]

    def test_matches_vendor_and_file(self):
        self.assertEqual(len(docsearch.search_records(self.ROWS, "acme")), 1)
        self.assertEqual(len(docsearch.search_records(self.ROWS, "beta")), 1)
        self.assertEqual(len(docsearch.search_records(self.ROWS, "INV-1")), 1)

    def test_empty_query_returns_all(self):
        self.assertEqual(len(docsearch.search_records(self.ROWS, "")), 2)

    def test_no_match(self):
        self.assertEqual(docsearch.search_records(self.ROWS, "zzz"), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
