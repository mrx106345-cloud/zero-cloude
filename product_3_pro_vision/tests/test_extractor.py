"""Tests for the Zero-Cloud Pro Vision engine.

Two layers:

* **fast unit tests** - routing (text vs vision vs image), chunking, number/date
  normalisation, JSON parsing, reconciliation, image encoding and exports. No model needed.
* **vision accuracy tests** - real inference on a **scanned** PDF, i.e. a document with no
  text layer, which Lite and Standard both decline. These need the two GGUF files and are
  slow, so they share one model load across the module.

Run with::

    ..\\.venvs\\pro\\Scripts\\python.exe -m unittest discover -s tests -v
"""

from __future__ import annotations

import base64
import io
import json
import shutil
import sys
import tempfile
import threading
import unittest
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
PRODUCT = ROOT / "product_3_pro_vision"
SAMPLES = ROOT / "samples"
for extra in (str(PRODUCT), str(ROOT / "tools")):
    if extra not in sys.path:
        sys.path.insert(0, extra)

import cuda_runtime                                   # noqa: E402
import extractor                                      # noqa: E402
import make_sample_docs as corpus                     # noqa: E402

MODEL_READY = extractor.model_status().get("ready", False)
needs_model = unittest.skipUnless(
    MODEL_READY, "GGUF weights/projector not downloaded - run model_downloader.py first")


def setUpModule() -> None:  # noqa: N802 - unittest naming
    corpus.ensure_samples()
    if MODEL_READY:
        # One load for the whole module: the vision model is ~3 GB and takes seconds to
        # map. Every accuracy test below reuses it.
        extractor.load_model()


class RoutingTests(unittest.TestCase):
    """The text/vision decision, exercised without loading a model."""

    def test_pdf_with_text_layer_is_read_as_text(self):
        plan = extractor.plan_input(SAMPLES / "acme_digital.pdf")
        self.assertEqual(plan["kind"], "text")
        self.assertTrue(plan["has_text"])
        self.assertFalse(plan["needs_render"])

    def test_scanned_pdf_is_routed_to_vision_without_rendering(self):
        plan = extractor.plan_input(SAMPLES / "scan_only.pdf")
        self.assertEqual(plan["kind"], "vision")
        self.assertTrue(plan["needs_render"])
        # The point of the fix: planning must not rasterise anything.
        self.assertNotIn("images", plan)

    def test_image_goes_straight_to_vision(self):
        plan = extractor.plan_input(SAMPLES / "photo_invoice.jpg")
        self.assertEqual(plan["kind"], "image")
        self.assertEqual(plan["pages"], 1)

    def test_always_mode_renders_even_a_text_pdf(self):
        plan = extractor.plan_input(SAMPLES / "acme_digital.pdf", "always")
        self.assertEqual(plan["kind"], "vision")
        self.assertTrue(plan["needs_render"])

    def test_text_only_mode_refuses_a_scanned_pdf(self):
        plan = extractor.plan_input(SAMPLES / "scan_only.pdf", "text_only")
        self.assertEqual(plan["kind"], "error")
        self.assertIn("text-only", plan["note"])

    def test_unknown_mode_falls_back_to_auto(self):
        self.assertEqual(extractor.plan_input(SAMPLES / "acme_digital.pdf",
                                              "nonsense")["kind"], "text")

    def test_supported_suffixes(self):
        self.assertTrue(extractor.is_supported("a.pdf"))
        self.assertTrue(extractor.is_supported("a.JPEG"))
        self.assertFalse(extractor.is_supported("a.docx"))

    def test_page_iterator_respects_the_cap_and_reports_total(self):
        plan = extractor.plan_input(SAMPLES / "multipage_totals.pdf", "always")
        units = list(extractor.iter_page_inputs(SAMPLES / "multipage_totals.pdf", plan,
                                                max_pages=2))
        self.assertEqual(len(units), 2)
        self.assertEqual(units[0][1], 2)              # total is the real work, not the doc
        self.assertTrue(units[0][2][0].startswith("data:image/png;base64,"))

    def test_quality_presets_reduce_the_image(self):
        plan = extractor.plan_input(SAMPLES / "scan_only.pdf")
        quick = list(extractor.iter_page_inputs(SAMPLES / "scan_only.pdf", plan,
                                               quality="quick"))[0][2][0]
        accurate = list(extractor.iter_page_inputs(SAMPLES / "scan_only.pdf", plan,
                                                  quality="accurate"))[0][2][0]
        self.assertLess(len(quick), len(accurate))

    def test_invoice_signal_detection(self):
        ok, hits = extractor.looks_like_invoice("INVOICE #42  Total due 100.00  Bill to: ACME")
        self.assertTrue(ok)
        self.assertIn("total due", hits)
        self.assertFalse(extractor.looks_like_invoice(
            "Energy audit report - consumption analysis and recommendations")[0])


class ImageEncodingTests(unittest.TestCase):
    def test_rendered_pages_are_png_data_urls(self):
        urls = extractor.render_pdf_pages(SAMPLES / "scan_only.pdf", max_pages=1)
        self.assertEqual(len(urls), 1)
        self.assertTrue(urls[0].startswith("data:image/png;base64,"))

    def test_image_is_capped_to_max_side(self):
        url = extractor.encode_png(Image.new("RGB", (3000, 1500), "white"))
        decoded = Image.open(io.BytesIO(base64.b64decode(url.split(",")[1])))
        self.assertEqual(max(decoded.size), extractor.MAX_IMAGE_SIDE)

    def test_jpeg_input_is_normalised_to_png(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "photo.jpg"
            Image.new("RGB", (900, 600), (240, 240, 240)).save(target, format="JPEG")
            self.assertTrue(extractor.image_file_to_data_url(target)
                            .startswith("data:image/png;base64,"))


class ScanCleanupTests(unittest.TestCase):
    """Rotation correction and low-quality-page enhancement for physical scans.

    These cover the brief's "low-quality scans, rotated receipts" requirement. The deskew
    check uses a real rendered invoice page, not a synthetic pattern, because that is the
    case that actually fails in the field.
    """

    def _rendered_page(self) -> Image.Image:
        url = extractor.render_pdf_pages(SAMPLES / "acme_digital.pdf", dpi=100,
                                         max_pages=1)[0]
        return Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))

    def test_upright_page_is_left_alone(self):
        angle = extractor.detect_skew_angle(self._rendered_page())
        self.assertLess(abs(angle), 0.75, f"upright page reported as {angle:+.2f} deg")

    def test_rotation_is_detected_and_corrected(self):
        page = self._rendered_page()
        for truth in (4.0, -6.5):
            with self.subTest(truth=truth):
                skewed = page.rotate(truth, resample=Image.BILINEAR, fillcolor="white")
                found = extractor.detect_skew_angle(skewed)
                self.assertAlmostEqual(found + truth, 0.0, delta=0.75)

    def test_enhance_reports_what_it_did(self):
        skewed = self._rendered_page().rotate(5.0, resample=Image.BILINEAR, fillcolor="white")
        _out, notes = extractor.enhance_scan(skewed, deskew=True, contrast=True)
        self.assertIn("deskewed", notes)

    def test_enhance_never_shrinks_or_corrupts(self):
        page = self._rendered_page().convert("RGB")
        out, _notes = extractor.enhance_scan(page, deskew=True, contrast=True)
        self.assertEqual(out.mode, "RGB")
        self.assertGreaterEqual(min(out.size), 1)
        self.assertGreaterEqual(out.size[0], page.size[0] * 0.5)
        self.assertGreaterEqual(out.size[1], page.size[1] * 0.5)

    def test_blank_page_is_handled(self):
        self.assertEqual(extractor.detect_skew_angle(Image.new("RGB", (400, 500), "white")),
                         0.0)

    def test_threshold_binarises(self):
        page = Image.new("L", (200, 200), 180)
        page.putpixel((100, 100), 40)
        out, notes = extractor.enhance_scan(page.convert("RGB"), deskew=False,
                                            contrast=False, threshold=120)
        self.assertIn("binarised", notes)
        grey = out.convert("L")
        self.assertEqual(grey.getpixel((0, 0)), 255)
        self.assertEqual(grey.getpixel((100, 100)), 0)

    def test_image_files_still_load_after_the_pipeline_change(self):
        for name in ("photo_invoice.jpg", "acme_page.png"):
            with self.subTest(name=name):
                url = extractor.image_file_to_data_url(SAMPLES / name, 800)
                self.assertTrue(url.startswith("data:image/png;base64,"))


class QuickBooksExportTests(unittest.TestCase):
    """QuickBooks Online needs ISO dates, *numeric* money and a MetaData block."""

    def _record(self, **kwargs) -> extractor.InvoiceRecord:
        base = dict(
            source=str(SAMPLES / "acme_digital.pdf"), vendor="ACME",
            invoice_number="INV-2026-0042", invoice_date="2026-03-14",
            subtotal=1250.0, tax_amount=125.0, grand_total=1375.0, currency="USD",
            status=extractor.STATUS_OK, confidence=1.0,
            line_items=[extractor.LineItem("Hydraulic press", 1.0, 1000.0, 1000.0),
                        extractor.LineItem("Steel couplings", 5.0, 50.0, 250.0)])
        base.update(kwargs)
        return extractor.InvoiceRecord(**base)

    def _export(self, record, fmt="quickbooks"):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, True)
        path = extractor.export_records([record], Path(tmp) / "batch", fmt)
        return json.loads(path.read_text(encoding="utf-8"))

    def test_money_fields_are_numbers_not_strings(self):
        invoice = self._export(self._record())["Invoice"][0]
        for key in ("TotalAmt", "SubTotalAmt"):
            self.assertIsInstance(invoice[key], (int, float), key)
        self.assertEqual(invoice["TotalAmt"], 1375.0)

    def test_txn_date_is_iso(self):
        self.assertEqual(self._export(self._record())["Invoice"][0]["TxnDate"], "2026-03-14")

    def test_line_items_carry_qty_and_unit_price(self):
        lines = self._export(self._record())["Invoice"][0]["Line"]
        self.assertEqual(len(lines), 2)
        self.assertEqual(lines[1]["SalesItemLineDetail"], {"Qty": 5.0, "UnitPrice": 50.0})

    def test_metadata_and_refs_present(self):
        invoice = self._export(self._record())["Invoice"][0]
        self.assertIn("CreateTime", invoice["MetaData"])
        self.assertEqual(invoice["VendorRef"], {"name": "ACME"})
        self.assertEqual(invoice["CurrencyRef"], {"value": "USD"})

    def test_bad_arithmetic_is_disclosed_in_the_note(self):
        record = self._record(
            status=extractor.STATUS_PARTIAL, confidence=0.75,
            line_items=[extractor.LineItem("Press", 1000.0, 1000.0, 1000.0)])
        note = self._export(record)["Invoice"][0]["PrivateNote"]
        self.assertIn("partial", note)
        self.assertIn("did not check out", note)

    def test_format_aliases_resolve(self):
        for alias in ("quickbooks", "qb", "quickbooks_json", "QuickBooks"):
            self.assertEqual(extractor.normalise_format(alias), "quickbooks")

    def test_export_all_includes_quickbooks(self):
        with tempfile.TemporaryDirectory() as tmp:
            written = extractor.export_all([self._record()], tmp, stem="batch")
            # Assert inside the context: leaving it deletes the files we are measuring.
            self.assertIn("quickbooks", written)
            self.assertGreater(Path(written["quickbooks"]).stat().st_size, 0)


class NormalisationTests(unittest.TestCase):
    def test_number_cleaning(self):
        cases = {"1,234.56": 1234.56, "1.234,56": 1234.56, "$99": 99.0,
                 "12,50": 12.5, "": None, None: None, "abc": None,
                 "2,50,000": 250000.0, "1,00,000.00": 100000.0, "12,34,567": 1234567.0,
                 "1234,567": 1234567.0, "(1,234.56)": -1234.56, "1,234.56-": -1234.56}
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                got = extractor._clean_number(raw)
                if expected is None:
                    self.assertIsNone(got)
                else:
                    self.assertAlmostEqual(got, expected, places=2)

    def test_date_normalisation(self):
        cases = {"2026-03-14": "2026-03-14", "14/03/2026": "2026-03-14",
                 "March 14, 2026": "2026-03-14", "14 March 2026": "2026-03-14",
                 "not a date": "not a date"}
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(extractor._normalise_date(raw), expected)

    def test_month_names_use_progressive_truncation(self):
        # A 4-character slice of "march" is "marc" and would match nothing.
        self.assertEqual(extractor._month_number("March"), 3)
        self.assertEqual(extractor._month_number("Sept"), 9)
        self.assertEqual(extractor._month_number("Sep"), 9)
        self.assertIsNone(extractor._month_number("Smarch"))


class ParsingTests(unittest.TestCase):
    VALID = ('{"vendor":"ACME","invoice_number":"INV-1","invoice_date":"2026-03-14",'
             '"subtotal":1000,"tax_amount":100,"grand_total":1100,"currency":"USD",'
             '"line_items":[{"description":"Widget","quantity":2,"unit_price":500,'
             '"amount":1000}]}')

    def test_valid_payload(self):
        self.assertEqual(extractor._parse_payload(self.VALID).vendor, "ACME")

    def test_fenced_and_wrapped_json(self):
        self.assertEqual(extractor._parse_payload(f"```json\n{self.VALID}\n```").vendor, "ACME")
        self.assertEqual(extractor._parse_payload(f"Sure!\n{self.VALID}\nDone").vendor, "ACME")

    def test_garbage_is_rejected(self):
        for bad in ("", "no json here", "{", "null"):
            with self.subTest(bad=bad):
                with self.assertRaises((ValueError, json.JSONDecodeError)):
                    extractor._parse_payload(bad)


class ReconciliationTests(unittest.TestCase):
    def test_derived_values_and_mismatch(self):
        record = extractor.InvoiceRecord(subtotal=800.0, grand_total=968.0)
        extractor._reconcile(record)
        self.assertAlmostEqual(record.tax_amount, 168.0, places=2)

        bad = extractor.InvoiceRecord(subtotal=100.0, tax_amount=20.0, grand_total=999.0)
        _notes, consistent, _derived = extractor._reconcile(bad)
        self.assertFalse(consistent)

    def test_computed_total_is_flagged_as_derived(self):
        record = extractor.InvoiceRecord(subtotal=100.0, tax_amount=20.0)
        _notes, consistent, derived = extractor._reconcile(record)
        self.assertIsNone(consistent)
        self.assertTrue(derived)

    def test_percentage_discrepancy_is_not_tolerated(self):
        # An old 1.5% tolerance accepted this 2% error on a large invoice.
        record = extractor.InvoiceRecord(subtotal=200000.0, tax_amount=0.0, grand_total=204000.0)
        _notes, consistent, _derived = extractor._reconcile(record)
        self.assertFalse(consistent)

    def test_mismatch_and_derived_total_block_ok_status(self):
        record = extractor.InvoiceRecord(
            vendor="V", invoice_number="1", invoice_date="2026-01-01",
            subtotal=1000.0, tax_amount=100.0, grand_total=2000.0,
            line_items=[extractor.LineItem("Widget", amount=1.0)])
        _, status = extractor._score(record, False)
        self.assertNotEqual(status, extractor.STATUS_OK)
        _, status = extractor._score(record, None, total_was_derived=True)
        self.assertNotEqual(status, extractor.STATUS_OK)


class LineItemPruningTests(unittest.TestCase):
    """The model emits totals rows as line items; that must not double the total."""

    def test_summary_labels_are_dropped(self):
        record = extractor.InvoiceRecord(subtotal=500.0, grand_total=500.0)
        record.line_items = [extractor.LineItem("Widget", amount=300.0),
                             extractor.LineItem("Subtotal", amount=300.0),
                             extractor.LineItem("Total Amount Due", amount=500.0),
                             extractor.LineItem("VAT", amount=90.0)]
        extractor._prune_total_rows(record)
        self.assertEqual([item.description for item in record.line_items], ["Widget"])

    def test_carried_total_is_dropped(self):
        record = extractor.InvoiceRecord(subtotal=500.0, grand_total=500.0)
        record.line_items = [extractor.LineItem("Widget", amount=300.0),
                             extractor.LineItem("Gadget", amount=200.0),
                             extractor.LineItem("Everything", amount=500.0)]
        extractor._prune_total_rows(record)
        self.assertEqual(len(record.line_items), 2)

    def test_single_line_invoice_is_kept(self):
        record = extractor.InvoiceRecord(subtotal=500.0)
        record.line_items = [extractor.LineItem("Consulting", amount=500.0)]
        extractor._prune_total_rows(record)
        self.assertEqual(len(record.line_items), 1)

    def test_real_items_are_never_dropped(self):
        record = extractor.InvoiceRecord(subtotal=1500.0)
        record.line_items = [extractor.LineItem("Tax consulting services", amount=1000.0),
                             extractor.LineItem("Total station hire", amount=500.0)]
        extractor._prune_total_rows(record)
        self.assertEqual(len(record.line_items), 2)


class BackendReportingTests(unittest.TestCase):
    """The backend that actually loaded must be the one reported.

    `load_model()` used to assign `_llm` directly without recording `_backend_choice`,
    so `active_backend()` reported "unknown" for anyone who loaded the model that way.
    """

    def test_active_backend_falls_back_to_live_handle(self):
        # No model needed: a stub handle with a full-offload layer count must be read
        # straight off the instance when _backend_choice has not been populated.
        saved_llm, saved_choice = extractor._llm, extractor._backend_choice

        class _Params:
            n_gpu_layers = 2147483647      # llama.cpp reports full offload as -1 (INT32_MAX)

        class _Model:
            params = _Params()

        class _Stub:
            _model = _Model()

        try:
            extractor._llm = _Stub()
            extractor._backend_choice = None
            self.assertEqual(extractor.active_backend(), "gpu")

            extractor._llm._model.params.n_gpu_layers = 0
            self.assertEqual(extractor.active_backend(), "cpu")
        finally:
            extractor._llm, extractor._backend_choice = saved_llm, saved_choice

    def test_lock_is_reentrant(self):
        # load_model() holds the lock and calls _active_backend(), which re-acquires it.
        # A plain Lock deadlocks there, so this is a real regression guard.
        self.assertIsInstance(extractor._model_lock, type(__import__("threading").RLock()))

    @needs_model
    def test_backend_is_reported_not_unknown(self):
        extractor.unload_model()
        self.addCleanup(extractor.unload_model)
        self.assertNotEqual(extractor.active_backend(), "unknown")
        record = extractor.extract_document(SAMPLES / "scan_only.pdf", quality="quick")
        self.assertTrue(record.backend)
        self.assertNotEqual(record.backend, "unknown")


class LineItemAuditTests(unittest.TestCase):
    """quantity x unit_price must close against amount.

    Regression for a real vision failure: the model returned `1000 x 1000 -> 1000`,
    merging the quantity into the unit price while leaving `amount` looking correct.
    The record was still reported as `ok` at confidence 1.0.
    """

    def test_merged_quantity_is_caught(self):
        # Exactly the row the model produced from samples/scan_only.pdf.
        record = extractor.InvoiceRecord(
            line_items=[extractor.LineItem("Hydraulic press HP-200", 1000.0, 1000.0, 1000.0)])
        problems = extractor.audit_line_items(record)
        self.assertEqual(len(problems), 1, problems)
        self.assertIn("does not add up", problems[0])
        self.assertIn("Hydraulic press", problems[0])

    def test_correct_rows_are_accepted(self):
        record = extractor.InvoiceRecord(line_items=[
            extractor.LineItem("Hydraulic press HP-200", 1.0, 1000.0, 1000.0),
            extractor.LineItem("Steel couplings", 5.0, 50.0, 250.0),
        ])
        self.assertEqual(extractor.audit_line_items(record), [])

    def test_partial_rows_are_never_flagged(self):
        record = extractor.InvoiceRecord(line_items=[
            extractor.LineItem("Description only", None, None, None),
            extractor.LineItem("No amount", 3.0, 10.0, None),
        ])
        self.assertEqual(extractor.audit_line_items(record), [])

    def test_rounding_noise_within_tolerance_is_accepted(self):
        record = extractor.InvoiceRecord(
            line_items=[extractor.LineItem("Bulk", 3.0, 33.33, 99.99)])
        self.assertEqual(extractor.audit_line_items(record), [])

    def test_zero_amount_row_is_not_flagged(self):
        record = extractor.InvoiceRecord(
            line_items=[extractor.LineItem("Free item", 5.0, 0.0, 0.0)])
        self.assertEqual(extractor.audit_line_items(record), [])


class ExportTests(unittest.TestCase):
    def test_exports_write_every_readable_format(self):
        record = extractor.InvoiceRecord(
            source=str(SAMPLES / "scan_only.pdf"), vendor="ACME", invoice_number="INV-1",
            invoice_date="2026-03-14", subtotal=1000.0, tax_amount=100.0, grand_total=1100.0,
            currency="USD", source_kind="vision",
            line_items=[extractor.LineItem("Widget", 2, 500.0, 1000.0)])
        with tempfile.TemporaryDirectory() as tmp:
            written = extractor.export_all([record], tmp, stem="batch")
            self.assertEqual(set(written), set(extractor.EXPORT_FORMATS))
            for path in written.values():
                self.assertGreater(Path(path).stat().st_size, 0)
            payload = json.loads(Path(written["json"]).read_text(encoding="utf-8"))
            self.assertEqual(payload["invoices"][0]["source_kind"], "vision")


class BatchTests(unittest.TestCase):
    def test_cancel_event_stops_before_any_work(self):
        cancel = threading.Event()
        cancel.set()
        self.assertEqual(extractor.extract_batch([SAMPLES / "scan_only.pdf"] * 2,
                                                 cancel=cancel), [])

    def test_missing_and_unsupported_files_report_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            docx = Path(tmp) / "invoice.docx"
            docx.write_text("nope", encoding="utf-8")
            for bad in (docx, Path(tmp) / "absent.pdf"):
                record = extractor.extract_document(bad)
                self.assertEqual(record.status, extractor.STATUS_ERROR)
                self.assertIsNone(record.grand_total)


@needs_model
class VisionAccuracyTests(unittest.TestCase):
    """Real inference on a document the other editions cannot read at all."""

    def test_scanned_pdf_is_read_from_pixels(self):
        record = extractor.extract_document(SAMPLES / "scan_only.pdf")
        self.assertEqual(record.source_kind, "vision")
        self.assertEqual(record.vendor, "ACME INDUSTRIAL SUPPLY")
        self.assertEqual(record.invoice_number, "INV-2026-0042")
        self.assertEqual(record.invoice_date, "2026-03-14")
        self.assertAlmostEqual(record.grand_total, 1375.0, places=2)
        self.assertAlmostEqual(record.tax_amount, 125.0, places=2)
        # `ok` is only correct if the line-item arithmetic closes. The vision model has
        # been observed to merge quantity into unit_price, which demotes the record.
        if extractor.audit_line_items(record):
            self.assertEqual(record.status, extractor.STATUS_PARTIAL)
            self.assertLessEqual(record.confidence, 0.75)
        else:
            self.assertEqual(record.status, extractor.STATUS_OK)

    def test_line_item_arithmetic_closes_or_is_flagged(self):
        record = extractor.extract_document(SAMPLES / "scan_only.pdf")
        problems = extractor.audit_line_items(record)
        if not record.line_items:
            self.skipTest("model returned no line items on this run")
        for problem in problems:
            # Every fault must be visible to the user, not silently tolerated.
            self.assertIn(problem, record.notes)

    def test_line_items_survive_the_vision_path(self):
        record = extractor.extract_document(SAMPLES / "scan_only.pdf")
        joined = " ".join(item.description.lower() for item in record.line_items)
        self.assertIn("press", joined)
        self.assertIn("coupling", joined)

    def test_selftest_report_is_green(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = extractor.run_selftest(SAMPLES / "scan_only.pdf", tmp)
        self.assertTrue(report["ok"], report.get("error") or report.get("record"))
        self.assertEqual(report["record"]["source_kind"], "vision")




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

class ModelPathsResolutionTests(unittest.TestCase):
    """A custom model *folder* must resolve both required files (weights + projector).

    Regression: load_model() used to build the paths tuple from the folder argument
    but _load_with_layers() re-resolved through _model_paths() with no directory, so
    the probe - and therefore the load - silently used the default locations instead.
    """

    def test_directory_resolves_both_required_files(self):
        import model_downloader
        with tempfile.TemporaryDirectory() as tmp:
            expected = []
            for model in model_downloader.REQUIRED_MODELS:
                target = Path(tmp) / model.filename
                target.write_bytes(b"placeholder")
                expected.append(target)
            weights, projector = extractor._model_paths(Path(tmp))
            self.assertEqual(weights, expected[0])
            self.assertEqual(projector, expected[1])

    def test_missing_files_raise_model_not_ready(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(extractor.ModelNotReady):
                extractor._model_paths(Path(tmp))


if __name__ == "__main__":
    unittest.main(verbosity=2)