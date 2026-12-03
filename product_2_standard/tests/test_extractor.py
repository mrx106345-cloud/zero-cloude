"""Tests for the Zero-Cloud Standard engine.

Two layers:

* **fast unit tests** - chunking, number/date normalisation, JSON parsing, reconciliation and
  scoring. These need no model and run in milliseconds.
* **accuracy tests** - real inference against the generated invoice corpus. They need the
  GGUF weights (downloaded once by ``model_downloader.py``) and take a few seconds each, but
  they are the only thing that actually proves the LLM pipeline extracts the right values.

Run with::

    ..\\.venvs\\standard\\Scripts\\python.exe -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PRODUCT = ROOT / "product_2_standard"
SAMPLES = ROOT / "samples"
for extra in (str(PRODUCT), str(ROOT / "tools")):
    if extra not in sys.path:
        sys.path.insert(0, extra)

import extractor                                     # noqa: E402
import make_sample_docs as corpus                    # noqa: E402

MODEL_READY = extractor.model_status().get("ready", False)
needs_model = unittest.skipUnless(
    MODEL_READY, "GGUF weights not downloaded - run model_downloader.py first")


def setUpModule() -> None:  # noqa: N802 - unittest naming
    corpus.ensure_samples()


class ChunkingTests(unittest.TestCase):
    def test_short_document_is_one_chunk(self):
        self.assertEqual(len(extractor.chunk_pages(["hello world"])), 1)

    def test_long_documents_are_split(self):
        chunks = extractor.chunk_pages(["x" * 3000 for _ in range(6)])
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk) <= extractor.CHUNK_CHARS + 500 for chunk in chunks))

    def test_empty_input_still_yields_one_chunk(self):
        self.assertEqual(extractor.chunk_pages([]), [""])


class NormalisationTests(unittest.TestCase):
    def test_number_cleaning(self):
        cases = {"1,234.56": 1234.56, "1.234,56": 1234.56, "$99": 99.0,
                 "12,50": 12.5, "1 234": 1234.0, "": None, None: None, "abc": None,
                 # Indian lakh/crore grouping: the old parser returned None for these.
                 "2,50,000": 250000.0, "1,00,000.00": 100000.0, "12,34,567": 1234567.0,
                 # 4-digit groups and accounting negatives.
                 "1234,567": 1234567.0, "(1,234.56)": -1234.56, "1,234.56-": -1234.56,
                 "-1234.5": -1234.5, "1'234.56": 1234.56, "USD 1,234.56": 1234.56}
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                got = extractor._clean_number(raw)
                if expected is None:
                    self.assertIsNone(got)
                else:
                    self.assertAlmostEqual(got, expected, places=2)

    def test_date_normalisation(self):
        cases = {"2026-03-14": "2026-03-14", "14/03/2026": "2026-03-14",
                 "March 14, 2026": "2026-03-14", "not a date": "not a date"}
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(extractor._normalise_date(raw), expected)


class ParsingTests(unittest.TestCase):
    VALID = ('{"vendor":"ACME","invoice_number":"INV-1","invoice_date":"2026-03-14",'
             '"subtotal":1000,"tax_amount":100,"grand_total":1100,"currency":"USD",'
             '"line_items":[{"description":"Widget","quantity":2,"unit_price":500,'
             '"amount":1000}]}')

    def test_valid_payload(self):
        payload = extractor._parse_payload(self.VALID)
        self.assertEqual(payload.vendor, "ACME")
        self.assertEqual(len(payload.line_items), 1)

    def test_fenced_json_is_recovered(self):
        self.assertEqual(extractor._parse_payload(f"```json\n{self.VALID}\n```").vendor, "ACME")

    def test_prose_around_json_is_tolerated(self):
        self.assertEqual(extractor._parse_payload(f"Sure!\n{self.VALID}\nDone").vendor, "ACME")

    def test_garbage_is_rejected(self):
        for bad in ("", "no json here", "{", "null"):
            with self.subTest(bad=bad):
                with self.assertRaises((ValueError, json.JSONDecodeError)):
                    extractor._parse_payload(bad)


class ReconciliationTests(unittest.TestCase):
    def _record(self, **kwargs) -> extractor.InvoiceRecord:
        return extractor.InvoiceRecord(source="x.pdf", **kwargs)

    def test_tax_is_derived_when_missing(self):
        record = self._record(subtotal=800.0, grand_total=968.0)
        extractor._reconcile(record)
        self.assertAlmostEqual(record.tax_amount, 168.0, places=2)

    def test_total_is_derived_when_missing(self):
        record = self._record(subtotal=100.0, tax_amount=20.0)
        notes, consistent, derived = extractor._reconcile(record)
        self.assertAlmostEqual(record.grand_total, 120.0, places=2)
        self.assertIsNone(consistent)
        self.assertTrue(derived, "a computed total must be flagged as derived")

    def test_mismatch_is_flagged(self):
        notes, consistent, derived = extractor._reconcile(
            self._record(subtotal=100.0, tax_amount=20.0, grand_total=999.0))
        self.assertFalse(consistent)
        self.assertIn("mismatch", notes)

    def test_percentage_discrepancy_is_not_tolerated(self):
        # An old 1.5% tolerance accepted this 2% error on a large invoice.
        record = self._record(subtotal=200000.0, tax_amount=0.0, grand_total=204000.0)
        _, consistent, _ = extractor._reconcile(record)
        self.assertFalse(consistent, "a 2% arithmetic error must be flagged, not tolerated")

    def test_true_mismatch_blocks_ok_status(self):
        record = self._record(vendor="V", invoice_number="1", invoice_date="2026-01-01",
                              subtotal=1000.0, tax_amount=100.0, grand_total=2000.0)
        record.line_items = [extractor.LineItem("Widget", amount=1.0)]
        _, status = extractor._score(record, False)
        self.assertNotEqual(status, extractor.STATUS_OK)

    def test_derived_total_blocks_ok_status(self):
        record = self._record(vendor="V", invoice_number="1", invoice_date="2026-01-01",
                              subtotal=1000.0, tax_amount=100.0, grand_total=1100.0)
        record.line_items = [extractor.LineItem("Widget", amount=1.0)]
        _, status = extractor._score(record, None, total_was_derived=True)
        self.assertNotEqual(status, extractor.STATUS_OK)

    def test_repairs_lower_confidence(self):
        clean = extractor.InvoiceRecord(vendor="V", invoice_number="1", invoice_date="2026-01-01",
                                        subtotal=1.0, tax_amount=1.0, grand_total=2.0)
        repaired = extractor.InvoiceRecord(vendor="V", invoice_number="1",
                                           invoice_date="2026-01-01", subtotal=1.0,
                                           tax_amount=1.0, grand_total=2.0, repairs=2)
        self.assertGreater(extractor._score(clean, True)[0],
                           extractor._score(repaired, True)[0])


class LineItemPruningTests(unittest.TestCase):
    """The model emits totals rows as line items; that must not double the total."""

    def test_summary_labels_are_dropped(self):
        record = extractor.InvoiceRecord(subtotal=500.0, grand_total=500.0)
        record.line_items = [extractor.LineItem("Widget", amount=300.0),
                             extractor.LineItem("Subtotal", amount=300.0),
                             extractor.LineItem("Total", amount=500.0),
                             extractor.LineItem("VAT", amount=90.0)]
        notes = extractor._prune_total_rows(record)
        self.assertEqual([item.description for item in record.line_items], ["Widget"])
        self.assertTrue(any("summary row" in note for note in notes))

    def test_carried_total_is_dropped(self):
        record = extractor.InvoiceRecord(subtotal=500.0, grand_total=500.0)
        record.line_items = [extractor.LineItem("Widget", amount=300.0),
                             extractor.LineItem("Gadget", amount=200.0),
                             extractor.LineItem("Everything", amount=500.0)]
        extractor._prune_total_rows(record)
        self.assertEqual([item.description for item in record.line_items],
                         ["Widget", "Gadget"])

    def test_single_line_invoice_keeps_its_only_item(self):
        record = extractor.InvoiceRecord(subtotal=500.0, grand_total=500.0)
        record.line_items = [extractor.LineItem("Consulting", amount=500.0)]
        extractor._prune_total_rows(record)
        self.assertEqual(len(record.line_items), 1)

    def test_real_items_are_never_dropped(self):
        record = extractor.InvoiceRecord(subtotal=1500.0, grand_total=1500.0)
        record.line_items = [extractor.LineItem("Tax consulting services", amount=1000.0),
                             extractor.LineItem("Total station hire", amount=500.0)]
        extractor._prune_total_rows(record)
        self.assertEqual(len(record.line_items), 2)


class GrammarTests(unittest.TestCase):
    def test_grammar_is_built_from_the_schema(self):
        built = extractor.grammar()
        self.assertIsNotNone(built)
        self.assertIs(extractor.grammar(), built)      # cached


class ScanRoutingTests(unittest.TestCase):
    def test_image_only_pdf_is_flagged_not_guessed(self):
        record = extractor.extract_document(SAMPLES / "scan_only.pdf")
        self.assertEqual(record.status, extractor.STATUS_SCANNED)
        self.assertIn("Pro Vision", record.notes)
        self.assertIsNone(record.grand_total)

    def test_unreadable_file_reports_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            broken = Path(tmp) / "not_a_pdf.pdf"
            broken.write_text("definitely not a PDF", encoding="utf-8")
            record = extractor.extract_document(broken)
        self.assertEqual(record.status, extractor.STATUS_ERROR)


class ExportTests(unittest.TestCase):
    def test_exports_write_three_readable_formats(self):
        record = extractor.InvoiceRecord(
            source=str(SAMPLES / "acme_digital.pdf"), vendor="ACME", invoice_number="INV-1",
            invoice_date="2026-03-14", subtotal=1000.0, tax_amount=100.0, grand_total=1100.0,
            currency="USD", line_items=[extractor.LineItem("Widget", 2, 500.0, 1000.0)])
        with tempfile.TemporaryDirectory() as tmp:
            written = extractor.export_all([record], tmp, stem="batch")
            self.assertEqual(set(written), {"csv", "xlsx", "json"})
            for path in written.values():
                self.assertGreater(Path(path).stat().st_size, 0)

            payload = json.loads(Path(written["json"]).read_text(encoding="utf-8"))
            self.assertEqual(payload["count"], 1)
            self.assertEqual(len(payload["invoices"][0]["line_items"]), 1)

            from openpyxl import load_workbook
            workbook = load_workbook(written["xlsx"])
            self.assertIn("Line items", workbook.sheetnames)
            self.assertEqual(workbook["Line items"].max_row, 2)


class BatchTests(unittest.TestCase):
    def test_cancel_event_stops_before_any_work(self):
        cancel = threading.Event()
        cancel.set()
        self.assertEqual(extractor.extract_batch([SAMPLES / "acme_digital.pdf"] * 3,
                                                 cancel=cancel), [])


@needs_model
class AccuracyTests(unittest.TestCase):
    """Real inference - the tests that actually prove the product works."""

    def test_clean_invoice(self):
        record = extractor.extract_document(SAMPLES / "acme_digital.pdf")
        self.assertEqual(record.vendor, "ACME INDUSTRIAL SUPPLY")
        self.assertEqual(record.invoice_number, "INV-2026-0042")
        self.assertEqual(record.invoice_date, "2026-03-14")
        self.assertAlmostEqual(record.grand_total, 1375.0, places=2)
        self.assertAlmostEqual(record.tax_amount, 125.0, places=2)
        self.assertEqual(record.status, extractor.STATUS_OK)

    def test_synonym_labels(self):
        record = extractor.extract_document(SAMPLES / "messy_labels.pdf")
        self.assertEqual(record.vendor, "Northwind Traders")
        self.assertEqual(record.invoice_number, "NW-7781")
        self.assertAlmostEqual(record.grand_total, 691.2, places=1)

    def test_totals_from_second_page(self):
        record = extractor.extract_document(SAMPLES / "multipage_totals.pdf")
        self.assertAlmostEqual(record.grand_total, 4200.0, places=0)

    def test_line_items_are_extracted(self):
        record = extractor.extract_document(SAMPLES / "acme_digital.pdf")
        descriptions = " ".join(item.description.lower() for item in record.line_items)
        self.assertIn("press", descriptions)

    def test_selftest_report_is_green(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = extractor.run_selftest(SAMPLES / "acme_digital.pdf", tmp)
        self.assertTrue(report["ok"], report.get("error") or report["record"])
        self.assertTrue(report["model_status"]["ready"])




class HostileInputTests(unittest.TestCase):
    """Bad documents must produce an explainable status, never a silent blank or a crash.

    The fixtures are committed under tests/fixtures/ rather than generated, so these run in
    any environment without a PDF-authoring dependency.
    """

    FIXTURES = Path(__file__).resolve().parent / "fixtures"
    GOOD = SAMPLES / "acme_digital.pdf"

    def _write(self, name: str, data: bytes) -> Path:
        path = self.FIXTURES / f"_tmp_{name}"
        path.write_bytes(data)
        self.addCleanup(path.unlink, True)
        return path

    def test_password_protected_pdf_is_reported_as_locked(self):
        record = extractor.extract_document(self.FIXTURES / "password_protected.pdf")
        self.assertEqual(record.status, extractor.STATUS_NEEDS_PASSWORD)
        self.assertIn("password", record.notes.lower())
        # It must not look like a successful extraction of an empty invoice.
        self.assertNotEqual(record.status, extractor.STATUS_OK)
        self.assertEqual(record.grand_total, None)

    def test_describe_failure_reads_the_wrapped_exception_chain(self):
        # pdfplumber raises PdfminerException(PDFPasswordIncorrect()) with an empty message,
        # so detection has to walk exc.args rather than str(exc).
        class Inner(Exception):
            pass

        Inner.__name__ = "PDFPasswordIncorrect"
        wrapped = Exception(Inner())
        status, note = extractor.describe_failure(wrapped)
        self.assertEqual(status, extractor.STATUS_NEEDS_PASSWORD)

    def test_describe_failure_falls_back_to_a_readable_message(self):
        status, note = extractor.describe_failure(Exception("something specific broke"))
        self.assertEqual(status, extractor.STATUS_ERROR)
        self.assertIn("something specific broke", note)

    def test_empty_and_truncated_files_report_errors(self):
        good = self.GOOD.read_bytes()
        cases = {
            "empty.pdf": b"",
            "text.pdf": b"this is not a pdf at all\n" * 4,
            "header.pdf": b"%PDF-1.7\n",
            "truncated.pdf": good[: len(good) // 3],
        }
        for name, data in cases.items():
            with self.subTest(name=name):
                record = extractor.extract_document(self._write(name, data))
                self.assertEqual(record.status, extractor.STATUS_ERROR)
                self.assertNotEqual(record.status, extractor.STATUS_OK)
                self.assertTrue(record.notes, "an error must explain itself")

    def test_unicode_and_very_long_filenames_are_handled(self):
        import shutil

        for name in ("\u00e9\u00e0\u4e2d\u6587_invoice_\u20ac\u00a3.pdf", "x" * 180 + ".pdf"):
            with self.subTest(name=name[:20]):
                target = self._write(name, self.GOOD.read_bytes())
                record = extractor.extract_document(target)
                self.assertEqual(record.status, extractor.STATUS_OK)
                self.assertAlmostEqual(record.grand_total, 1375.0, places=2)

    def test_a_batch_of_hostile_files_does_not_lose_the_good_ones(self):
        import shutil

        good = self.GOOD.read_bytes()
        batch = [self.GOOD, self.FIXTURES / "password_protected.pdf",
                 self._write("e.pdf", b""), self._write("t.pdf", good[: len(good) // 3])]
        records = extractor.extract_batch(batch)
        self.assertEqual(len(records), 4)
        by_name = {Path(r.source).name: r for r in records}
        self.assertEqual(by_name["acme_digital.pdf"].status, extractor.STATUS_OK)
        self.assertEqual(by_name["password_protected.pdf"].status,
                         extractor.STATUS_NEEDS_PASSWORD)
        # One bad file must never be reported as a successful extraction.
        self.assertNotIn("e.pdf", {n for n, r in by_name.items() if r.status == extractor.STATUS_OK})

    def test_one_raising_document_does_not_truncate_the_batch(self):
        """A file that escapes extract_document costs one row, not the whole run.

        extract_document converts most failures itself; this covers what happens when
        something escapes it (memory exhaustion on a huge page, a fault in its own error
        handling) - the remaining documents must still be returned.
        """
        original = extractor.extract_document
        calls = {"n": 0}

        def flaky(path, **kwargs):
            calls["n"] += 1
            if calls["n"] == 2:
                raise MemoryError("simulated exhaustion on a huge page")
            return original(path, **kwargs)

        extractor.extract_document = flaky
        try:
            records = extractor.extract_batch(
                [self.GOOD, self.FIXTURES / "password_protected.pdf", self.GOOD])
        finally:
            extractor.extract_document = original

        self.assertEqual(len(records), 3, "the batch must not be truncated")
        self.assertEqual(records[0].status, extractor.STATUS_OK)
        self.assertEqual(records[1].status, extractor.STATUS_ERROR)
        self.assertIn("simulated exhaustion", records[1].notes)
        self.assertEqual(records[2].status, extractor.STATUS_OK)

class ModelPathResolutionTests(unittest.TestCase):
    """The Settings page stores a *folder*; the engine must resolve the .gguf inside it.

    Regression: a custom model folder used to be ignored at extraction time - the
    download landed there but load_model() only ever searched the default locations,
    so the app reported "model missing" after a successful 1 GB download.
    """

    def test_directory_resolves_the_gguf_inside_it(self):
        import model_downloader
        with tempfile.TemporaryDirectory() as tmp:
            gguf = Path(tmp) / model_downloader.TEXT_MODEL.filename
            gguf.write_bytes(b"not really a model")
            resolved = extractor.resolve_model_file(tmp)
            self.assertEqual(resolved, gguf)

    def test_file_path_is_used_directly(self):
        with tempfile.TemporaryDirectory() as tmp:
            gguf = Path(tmp) / "weights.gguf"
            gguf.write_bytes(b"x")
            self.assertEqual(extractor.resolve_model_file(gguf), gguf)
            self.assertEqual(extractor.resolve_model_file(str(gguf)), gguf)

    def test_empty_directory_falls_back_to_default_search(self):
        with tempfile.TemporaryDirectory() as tmp:
            # find_model still checks the bundled/default locations, so the result is
            # whatever the machine has - the point is it does not crash or return tmp.
            resolved = extractor.resolve_model_file(tmp)
            self.assertNotEqual(resolved, Path(tmp))


if __name__ == "__main__":
    unittest.main(verbosity=2)
