"""Unit tests for the Zero-Cloud Lite rule-based extraction engine.

Run from the product folder with::

    ..\\.venvs\\lite\\Scripts\\python.exe -m unittest discover -s tests -v

The suite generates its own invoice corpus via ``tools/make_sample_docs.py`` (dev-only
dependency on fpdf2), then asserts the ground truth in ``make_sample_docs.EXPECTED``.
"""

from __future__ import annotations

import json
import sys
import tempfile
import shutil
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # zero_cloud_suite/
PRODUCT = ROOT / "product_1_lite"
SAMPLES = ROOT / "samples"

for extra in (str(PRODUCT), str(ROOT / "tools")):
    if extra not in sys.path:
        sys.path.insert(0, extra)

import extractor                                     # noqa: E402
import zc_ui                                         # noqa: E402
import make_sample_docs as corpus                    # noqa: E402


def setUpModule() -> None:  # noqa: N802 - unittest naming
    """Suppress modal dialogs for this module.

    Tests here deliberately drive persistence failure paths ("could not save settings /
    history"), which legitimately raise a message box. A modal dialog waits for a click, so
    in a non-interactive run the suite hangs forever instead of reporting a result, and the
    window can sit unnoticed behind other windows. The warning is still logged.
    """
    zc_ui.SILENT_DIALOGS = True
    zc_ui._gui_root = None


def tearDownModule() -> None:  # noqa: N802 - unittest naming
    zc_ui.SILENT_DIALOGS = False
    zc_ui._gui_root = None


def setUpModule() -> None:  # noqa: N802 - unittest naming
    corpus.ensure_samples()


class AmountParsingTests(unittest.TestCase):
    """Separator ambiguity is the most common silent-corruption risk in invoice data."""

    def test_thousands_and_decimal_variants(self):
        cases = {
            "1,234.56": 1234.56,
            "1.234,56": 1234.56,
            "1.234": 1234.0,
            "1,234": 1234.0,
            "12,50": 12.5,
            "1250": 1250.0,
            "$1,375.00": 1375.0,
            "US$1,000": 1000.0,
            "GBP1,000": 1000.0,
            "1 234,56": 1234.56,
            "(120.00)": -120.0,
            "-45.10": -45.1,
            "1,234.56-": -1234.56,
            "2,50,000": 250000.0,
            "1,00,000.00": 100000.0,
            "12,34,567": 1234567.0,
            "1234,567": 1234567.0,
            "1'234.56": 1234.56,
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertAlmostEqual(extractor.parse_amount(raw), expected, places=2)

    def test_rejects_non_amounts(self):
        for raw in ("", "abc", "N/A", "INV-2026-0042", "---", None):
            with self.subTest(raw=raw):
                self.assertIsNone(extractor.parse_amount(raw))

    def test_percentage_rate_is_skipped(self):
        self.assertEqual(extractor._amounts_in("Tax (10%): 125.00"), [125.0])


class DateParsingTests(unittest.TestCase):
    def test_orders_and_formats(self):
        cases = {
            ("14/03/2026", "dmy"): "2026-03-14",
            ("03/04/2026", "dmy"): "2026-04-03",
            ("03/04/2026", "mdy"): "2026-03-04",
            ("2026-01-31", "dmy"): "2026-01-31",
            ("03.04.2026", "dmy"): "2026-04-03",
            ("5 Feb 2026", "dmy"): "2026-02-05",
            ("February 5, 2026", "dmy"): "2026-02-05",
            ("31 Jan 26", "dmy"): "2026-01-31",
        }
        for (raw, order), expected in cases.items():
            with self.subTest(raw=raw, order=order):
                self.assertEqual(extractor.parse_date(raw, order), expected)

    def test_impossible_date_is_skipped(self):
        self.assertEqual(extractor.parse_date("99/99/2026", "dmy"), "")


class SampleExtractionTests(unittest.TestCase):
    """Ground-truth assertions against the generated corpus."""

    def _extract(self, name: str) -> extractor.InvoiceRecord:
        path = SAMPLES / name
        self.assertTrue(path.exists(),
                        f"missing sample {path} - run: python tools/make_sample_docs.py")
        return extractor.extract_document(path)

    def test_all_expected_fields(self):
        for name, expected in corpus.EXPECTED.items():
            with self.subTest(sample=name):
                record = self._extract(name)
                for field_name, want in expected.items():
                    got = getattr(record, field_name)
                    if isinstance(want, float):
                        self.assertIsNotNone(got, f"{name}: {field_name} not found")
                        self.assertAlmostEqual(got, want, places=2,
                                               msg=f"{name}: {field_name}")
                    else:
                        self.assertEqual(got, want, f"{name}: {field_name}")

    def test_confidence_and_status_for_clean_invoice(self):
        record = self._extract("acme_digital.pdf")
        self.assertEqual(record.status, extractor.STATUS_OK)
        self.assertGreaterEqual(record.confidence, 0.95)
        self.assertIn("consistent", record.notes)

    def test_zero_rated_invoice_derives_tax(self):
        record = self._extract("no_tax_line.pdf")
        self.assertEqual(record.tax_amount, 0.0)
        self.assertIn("derived", record.notes)

    def test_multipage_reads_totals_from_last_page(self):
        record = self._extract("multipage_totals.pdf")
        self.assertEqual(record.pages, 2)
        self.assertAlmostEqual(record.grand_total, 4200.0, places=2)

    def test_scan_only_is_flagged_not_silently_blank(self):
        record = self._extract("scan_only.pdf")
        self.assertEqual(record.status, extractor.STATUS_SCANNED)
        self.assertIsNone(record.grand_total)
        self.assertIn("Pro Vision", record.notes)

    def test_subtotal_line_never_satisfies_bare_total_label(self):
        text = "Items purchased\nSubtotal 1,250.00\nGrand Total 1,375.00"
        self.assertAlmostEqual(
            extractor._search_amount([(text, [])], "grand_total"), 1375.0, places=2)
        self.assertAlmostEqual(
            extractor._search_amount([(text, [])], "subtotal"), 1250.0, places=2)

    def test_unreadable_input_reports_error_instead_of_raising(self):
        with tempfile.TemporaryDirectory() as tmp:
            broken = Path(tmp) / "not_a_pdf.pdf"
            broken.write_text("this is definitely not a PDF", encoding="utf-8")
            record = extractor.extract_document(broken)
        self.assertEqual(record.status, extractor.STATUS_ERROR)
        self.assertTrue(record.notes)


class GeometryFallbackTests(unittest.TestCase):
    def test_amount_in_separate_right_column(self):
        words = [
            {"text": "Grand", "x0": 40, "x1": 85, "top": 100},
            {"text": "Total", "x0": 88, "x1": 125, "top": 100},
            {"text": "1,375.00", "x0": 380, "x1": 470, "top": 100},
        ]
        rows = extractor._word_rows(words)
        self.assertAlmostEqual(
            extractor._geometry_amount(rows, extractor.LABEL_PATTERNS["grand_total"]),
            1375.0, places=2)

    def test_amount_on_aligned_row_below(self):
        words = [
            {"text": "Grand", "x0": 40, "x1": 85, "top": 100},
            {"text": "Total", "x0": 88, "x1": 125, "top": 100},
            {"text": "2,100.00", "x0": 385, "x1": 470, "top": 118},
        ]
        rows = extractor._word_rows(words)
        self.assertAlmostEqual(
            extractor._geometry_amount(rows, extractor.LABEL_PATTERNS["grand_total"]),
            2100.0, places=2)


class BatchAndExportTests(unittest.TestCase):
    def test_batch_returns_one_record_per_file(self):
        paths = [SAMPLES / name for name in
                 ("acme_digital.pdf", "euro_vat.pdf", "messy_labels.pdf")]
        seen: list[str] = []
        records = extractor.extract_batch(
            paths, on_result=lambda rec, index, total: seen.append(rec.source))
        self.assertEqual(len(records), 3)
        self.assertEqual(len(seen), 3)

    def test_batch_cancel_event_stops_early(self):
        cancel = threading.Event()
        cancel.set()
        paths = [SAMPLES / "acme_digital.pdf"] * 4
        self.assertEqual(extractor.extract_batch(paths, cancel=cancel), [])

    def test_exports_write_three_readable_formats(self):
        record = extractor.extract_document(SAMPLES / "acme_digital.pdf")
        with tempfile.TemporaryDirectory() as tmp:
            written = extractor.export_all([record], tmp, stem="batch",
                                           formats=extractor.EXPORT_FORMATS)
            self.assertEqual(set(written), {"csv", "xlsx", "json"})
            for fmt, path in written.items():
                self.assertTrue(Path(path).exists(), fmt)
                self.assertGreater(Path(path).stat().st_size, 0, fmt)

            csv_text = Path(written["csv"]).read_text(encoding="utf-8-sig")
            self.assertIn("Invoice #", csv_text)
            self.assertIn("INV-2026-0042", csv_text)

            payload = json.loads(Path(written["json"]).read_text(encoding="utf-8"))
            self.assertEqual(payload["count"], 1)
            self.assertAlmostEqual(payload["invoices"][0]["grand_total"], 1375.0, places=2)

            from openpyxl import load_workbook

            sheet = load_workbook(written["xlsx"]).active
            self.assertEqual(sheet.max_row, 2)
            self.assertEqual(sheet.cell(row=1, column=1).value, "File")

    def test_selftest_report_is_green_for_clean_sample(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = extractor.run_selftest(SAMPLES / "acme_digital.pdf", tmp)
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["record"]["status"], extractor.STATUS_OK)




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

class PersistenceFailureTests(unittest.TestCase):
    """A write that cannot happen must be reported, not raised into a Tk callback.

    Losing a preference is survivable; a dialog-less exception the user never sees is
    how a bug turns into a support ticket.
    """

    def _block_writes(self):
        base = Path(tempfile.mkdtemp(prefix="zc_ro_"))
        self.addCleanup(shutil.rmtree, base, True)
        blocker = base / "iam_a_file"
        blocker.write_text("not a directory", encoding="utf-8")
        app = zc_ui.APP_DIR
        cfg, hist = zc_ui.CONFIG_FILE, zc_ui.HISTORY_FILE
        warned = zc_ui._warned
        zc_ui.APP_DIR = blocker / "appdata"
        zc_ui.CONFIG_FILE = zc_ui.APP_DIR / "config.json"
        zc_ui.HISTORY_FILE = zc_ui.APP_DIR / "history.json"
        zc_ui._warned = set()

        def restore():
            zc_ui.APP_DIR, zc_ui.CONFIG_FILE, zc_ui.HISTORY_FILE = app, cfg, hist
            zc_ui._warned = warned

        self.addCleanup(restore)

    def test_settings_save_reports_instead_of_raising(self):
        self._block_writes()
        self.assertFalse(zc_ui.Settings().save())
        self.assertTrue(zc_ui._warned, "the failure must be surfaced")

    def test_history_save_reports_instead_of_raising(self):
        self._block_writes()
        self.assertFalse(zc_ui.save_history([{"a": 1}]))
        self.assertTrue(zc_ui._warned, "the failure must be surfaced")

    def test_corrupt_config_falls_back_to_defaults(self):
        base = Path(tempfile.mkdtemp(prefix="zc_cfg_"))
        self.addCleanup(shutil.rmtree, base, True)
        saved = zc_ui.CONFIG_FILE
        zc_ui.CONFIG_FILE = base / "config.json"
        self.addCleanup(lambda: setattr(zc_ui, "CONFIG_FILE", saved))
        zc_ui.CONFIG_FILE.write_text("{ this is not json", encoding="utf-8")
        settings = zc_ui.Settings.load()
        self.assertEqual(settings.date_order, "dmy")
        self.assertIsInstance(settings.formats, list)

    def test_corrupt_history_falls_back_to_empty(self):
        base = Path(tempfile.mkdtemp(prefix="zc_hist_"))
        self.addCleanup(shutil.rmtree, base, True)
        saved = zc_ui.HISTORY_FILE
        zc_ui.HISTORY_FILE = base / "history.json"
        self.addCleanup(lambda: setattr(zc_ui, "HISTORY_FILE", saved))
        zc_ui.HISTORY_FILE.write_text("not json at all", encoding="utf-8")
        self.assertEqual(zc_ui.load_history(), [])

class GrandTotalPrecedenceTests(unittest.TestCase):
    """The grand total must never be taken from a line that names a component of it.

    Regression: the bare "total" pattern matched "Total Discount", "Total Shipping" and
    "Total incl. VAT", and whichever such line came first on the page won. On a real
    invoice that returned a 50.00 discount as the grand total - a 20x error that the
    arithmetic check then *confirmed*, because it derived a subtotal that agreed with the
    wrong total and reported the row as consistent. Silent and confident is the worst
    failure mode for an accounts-payable tool, so these are pinned here.
    """

    def _total(self, text: str) -> float | None:
        return extractor._search_amount([(text, [])], "grand_total")

    def test_total_discount_line_is_never_the_grand_total(self):
        text = ("ACME LTD\nInvoice No: INV-9\nSubtotal: 1,000.00\n"
                "Total Discount: 50.00\nTax: 100.00\nGrand Total: 1,050.00")
        self.assertAlmostEqual(self._total(text), 1050.0, places=2)

    def test_amount_due_beats_an_earlier_bare_total(self):
        # This is the case that used to be silently wrong: "TOTAL" appears first, the real
        # total is further down, and reconciliation derived a subtotal that agreed with it.
        text = "Widget A 500.00\nWidget B 300.00\nTOTAL 800.00\nTax 80.00\nAMOUNT DUE 880.00"
        self.assertAlmostEqual(self._total(text), 880.0, places=2)

    def test_component_lines_are_rejected_individually(self):
        for line in ("Total Discount: 50.00", "Total Shipping: 20.00",
                     "Total Savings: 10.00", "Total Rebate: 5.00",
                     "Total Credit: 7.00", "Total Handling: 3.00"):
            with self.subTest(line=line):
                self.assertIsNone(self._total(line))

    def test_tax_excluding_total_stays_a_subtotal(self):
        text = ("Sub-total: 1,000.00\nTotal excl. VAT: 1,000.00\n"
                "VAT: 200.00\nGrand Total: 1,200.00")
        self.assertAlmostEqual(self._total(text), 1200.0, places=2)

    def test_tax_inclusive_total_is_still_recognised(self):
        # "incl" must NOT be filtered: on a tax-inclusive invoice this line *is* the total.
        text = "Subtotal (excl. VAT): 1,000.00\nTotal incl. VAT: 1,200.00"
        self.assertAlmostEqual(self._total(text), 1200.0, places=2)

    def test_plain_total_line_still_works(self):
        # Regression guard for the filtering above: an ordinary bare "TOTAL" must not have
        # been broken by the stricter label rules.
        text = "Line items\nTOTAL 800.00\nTax 80.00"
        self.assertAlmostEqual(self._total(text), 800.0, places=2)


class DerivedTotalConfidenceTests(unittest.TestCase):
    """A computed grand total must not look as trustworthy as a read one.

    Deriving the total from subtotal + tax makes the arithmetic check circular: the same
    two numbers that produced the total are used to "verify" it. Capping the score and
    marking the row partial keeps a guess from being posted to accounting unreviewed.
    """

    def test_derived_grand_total_is_capped_and_flagged(self):
        record = extractor.InvoiceRecord(
            vendor="V", invoice_number="INV-1", subtotal=100.0, tax_amount=25.0)
        notes, consistent, derived = extractor._reconcile(record)
        confidence, status = extractor._score(record, consistent, derived)
        self.assertTrue(derived)
        self.assertEqual(status, extractor.STATUS_PARTIAL)
        self.assertLessEqual(confidence, 0.85)

    def test_read_grand_total_scores_higher(self):
        record = extractor.InvoiceRecord(
            vendor="V", invoice_number="INV-1",
            subtotal=100.0, tax_amount=25.0, grand_total=125.0)
        notes, consistent, derived = extractor._reconcile(record)
        confidence, status = extractor._score(record, consistent, derived)
        self.assertFalse(derived)
        self.assertEqual(status, extractor.STATUS_OK)
        self.assertGreater(confidence, 0.85)


class InferredCurrencyTests(unittest.TestCase):
    """A currency guessed from a bare symbol must be flagged, not look printed.

    detect_currency maps "$" to USD without the document ever printing "USD";
    the note makes that guess visible downstream (backlog #6).
    """

    def test_symbol_only_currency_is_flagged(self):
        record = extractor.extract_document(SAMPLES / "acme_digital.pdf")
        self.assertEqual(record.currency, "USD")
        self.assertIn("inferred", record.notes)

    def test_printed_currency_code_is_not_flagged(self):
        record = extractor.extract_document(SAMPLES / "euro_vat.pdf")
        self.assertEqual(record.currency, "EUR")
        self.assertNotIn("inferred", record.notes)


if __name__ == "__main__":
    unittest.main(verbosity=2)
