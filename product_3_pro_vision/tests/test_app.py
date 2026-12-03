"""GUI-level tests for Zero-Cloud Pro Vision: real window, real inference, real exports.

These build the actual CustomTkinter window (withdrawn) and drive it like a user would.
Settings/history are redirected to a temporary directory so the real
%APPDATA%\\ZeroCloudSuite state is never touched.

Note: these tests run **real LLM inference**, so a batch takes several seconds per document.
The generous timeouts below are deliberate - do not "optimise" them into flaky failures.

Run with::

    ..\\.venvs\\pro\\Scripts\\python.exe -m unittest discover -s tests -v
"""

from __future__ import annotations

import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PRODUCT = ROOT / "product_3_pro_vision"
SAMPLES = ROOT / "samples"
for extra in (str(PRODUCT), str(ROOT / "tools")):
    if extra not in sys.path:
        sys.path.insert(0, extra)

import app as app_module                            # noqa: E402
import extractor                                    # noqa: E402
import make_sample_docs as corpus                   # noqa: E402

MODEL_READY = extractor.model_status().get("ready", False)
needs_model = unittest.skipUnless(
    MODEL_READY, "GGUF weights not downloaded - run model_downloader.py first")


class ProductIdentityTests(unittest.TestCase):
    """A product must describe *itself*, never another edition.

    This suite shipped a Pro Vision build whose source announced "Standard Edition" and
    whose licence box asked for a ZC-STANDARD key. These guard against a future
    copy-paste reintroducing the same class of bug.
    """

    def test_title_is_consistent_across_the_module(self):
        self.assertEqual(app_module.APP_NAME, app_module.PRODUCT_TITLE)
        self.assertIn(app_module.PRODUCT_EDITION, app_module.PRODUCT_TITLE)

    def test_exe_and_spec_match_the_edition(self):
        # The exe name must carry the edition token ("PRO", "LITE", "STANDARD") in order,
        # because "Pro Vision" and "Standard" share leading letters.
        expected = {"Lite": "LITE", "Standard": "STANDARD", "Pro Vision": "PRO"}
        token = expected[app_module.PRODUCT_EDITION]
        self.assertIn(token, app_module.PRODUCT_EXE.upper())
        self.assertEqual(app_module.PRODUCT_SPEC, f"{app_module.PRODUCT_EXE}.spec")
        self.assertEqual(app_module.PRODUCT_ISS, f"{app_module.PRODUCT_EXE}.iss")

    def test_licence_prefix_is_this_products_own(self):
        self.assertTrue(app_module.LICENCE_PREFIX.startswith("ZC-"))
        # The token after ZC- must identify this edition: LITE / STANDARD / PRO.
        expected = {"Lite": "LITE", "Standard": "STANDARD", "Pro Vision": "PRO"}
        self.assertEqual(app_module.LICENCE_PREFIX,
                         f"ZC-{expected[app_module.PRODUCT_EDITION]}")

    def test_no_other_edition_is_named_anywhere(self):
        source = Path(app_module.__file__).read_text(encoding="utf-8")
        # Build-installer docstring and licence placeholder are the usual copy-paste victims.
        others = {"lite", "standard", "pro"} - {app_module.PRODUCT}
        for other in others:
            self.assertNotIn(f'"ZC-{other.upper()}', source,
                             f"hardcoded ZC-{other.upper()} prefix in a "
                             f"{app_module.PRODUCT} product")

    def test_crash_handler_is_installed_by_main(self):
        self.assertTrue(callable(app_module.install_crash_handler))
        self.assertTrue(callable(app_module.report_crash))

    def test_crash_log_is_written(self):
        # The crash handler and its log path live in the shared zc_ui module; app.py only
        # re-exports the names, so the owner - not the re-export - must be patched.
        owner = getattr(app_module, "zc_ui", app_module)
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "crash.log"
            saved, owner.CRASH_LOG = owner.CRASH_LOG, target
            try:
                app_module.report_crash("Test", "boom\ndetail")
            finally:
                owner.CRASH_LOG = saved
            self.assertTrue(target.exists())
            self.assertIn("boom", target.read_text(encoding="utf-8"))


class PreviewPanelTests(unittest.TestCase):
    """The preview panel: Pro Vision only, and it must survive image swaps.

    Regression guard for the CustomTkinter #2636 trap: CTkImage.configure() re-validates
    after every keyword, so resizing an existing instance while the other image is stale
    raises ValueError. Zoom/rotate/page-change must each build a *new* CTkImage.
    """

    @classmethod
    def setUpClass(cls):  # noqa: N802 - unittest naming
        corpus.ensure_samples()
        cls.tmp = tempfile.TemporaryDirectory()
        base = Path(cls.tmp.name)
        app_module.APP_DIR = base
        app_module.zc_ui.APP_DIR = base
        app_module.CONFIG_FILE = base / "config.json"
        app_module.zc_ui.CONFIG_FILE = base / "config.json"
        app_module.HISTORY_FILE = base / "history.json"
        app_module.zc_ui.HISTORY_FILE = base / "history.json"
        cls.window = app_module.ZeroCloudLiteApp()
        cls.window.withdraw()
        cls.window.update()

    @classmethod
    def tearDownClass(cls):  # noqa: N802 - unittest naming
        try:
            cls.window.destroy()
        except Exception:  # noqa: BLE001 - window may already be gone
            pass
        cls.tmp.cleanup()

    def test_preview_is_offered_by_this_edition_only(self):
        self.assertTrue(self.window.SHOW_PREVIEW, "Pro Vision must offer the preview")
        self.assertIn("preview", self.window.nav_buttons)

    def test_pdf_page_count_is_reported(self):
        self.window._preview_load(SAMPLES / "multipage_totals.pdf")
        self.assertGreater(self.window.preview_pages, 1,
                           "multi-page PDF should report more than one page")

    def test_page_navigation_moves_through_the_document(self):
        self.window._preview_load(SAMPLES / "multipage_totals.pdf")
        first = self.window.preview_image
        self.window._preview_next()
        self.window.update()
        self.assertEqual(self.window.preview_page_index, 1)
        self.assertIsNot(self.window.preview_image, first,
                         "page change must build a NEW CTkImage")
        self.window._preview_prev()
        self.assertEqual(self.window.preview_page_index, 0)

    def test_zoom_rotate_and_image_swap_do_not_raise(self):
        # Each of these would raise ValueError if the existing CTkImage were mutated.
        self.window._preview_load(SAMPLES / "acme_digital.pdf")
        for action in (self.window._preview_zoom_in, self.window._preview_zoom_out,
                       self.window._preview_rotate, self.window._preview_rotate):
            action()
            self.window.update()
        self.assertEqual(self.window.preview_edge, 900)

    def test_zoom_is_clamped(self):
        self.window._preview_load(SAMPLES / "acme_digital.pdf")
        for _ in range(20):
            self.window._preview_zoom_in()
        self.assertEqual(self.window.preview_edge, self.window.PREVIEW_MAX_EDGE)
        for _ in range(40):
            self.window._preview_zoom_out()
        self.assertEqual(self.window.preview_edge, self.window.PREVIEW_MIN_EDGE)

    def test_image_input_previews_as_a_single_page(self):
        self.window._preview_load(SAMPLES / "photo_invoice.jpg")
        self.window.update()
        self.assertEqual(self.window.preview_pages, 1)
        self.assertIn("photo_invoice.jpg",
                      self.window.preview_status.cget("text"))

    def test_missing_file_is_reported_not_fatal(self):
        self.window._preview_load(SAMPLES / "does_not_exist.pdf")
        self.window.update()
        self.assertIn("Select a file",
                      self.window.preview_status.cget("text"))


class LiteAppFlowTests(unittest.TestCase):
    """One window for the whole class: Tk state is expensive and order-sensitive."""

    window: app_module.ZeroCloudLiteApp
    tmp: tempfile.TemporaryDirectory
    out_dir: Path

    @classmethod
    def setUpClass(cls):  # noqa: N802 - unittest naming
        corpus.ensure_samples()
        cls.tmp = tempfile.TemporaryDirectory()
        base = Path(cls.tmp.name)
        app_module.APP_DIR = base
        app_module.CONFIG_FILE = base / "config.json"
        app_module.HISTORY_FILE = base / "history.json"
        cls.out_dir = base / "exports"

        settings = app_module.Settings(output_dir=str(cls.out_dir),
                                       formats=["csv", "json"], date_order="dmy")
        cls.window = app_module.ZeroCloudLiteApp(settings=settings)
        cls.window.withdraw()
        cls.window.update()

    @classmethod
    def tearDownClass(cls):  # noqa: N802 - unittest naming
        try:
            cls.window.destroy()
        except Exception:  # noqa: BLE001 - window may already be gone
            pass
        cls.tmp.cleanup()

    # -------------------------------------------------------------- helpers
    def pump(self, until=None, seconds: float = 180.0) -> bool:
        """Drive the Tk event loop. The budget allows several real LLM inferences."""
        deadline = time.time() + seconds
        while time.time() < deadline:
            self.window.update()
            if until is not None and until():
                return True
            time.sleep(0.02)
        return until is None

    def run_queue(self, names) -> None:
        """Queue PDFs, start a batch and wait for the worker to hand control back."""
        self.window.clear_queue()
        self.window.add_paths([str(SAMPLES / name) for name in names])
        self.window.start_batch()
        finished = self.pump(
            until=lambda: (self.window.cancel_button.cget("state") == "disabled"
                           and len(self.window.records) >= len(names)))
        if not finished:
            # Surface the log: a worker exception shows up here, not as a bare timeout.
            self.fail("batch did not finish in time.\nrecords: "
                      f"{sorted(self.window.records)}\nlog tail:\n  "
                      + "\n  ".join(self.log_lines()[-12:]))

    def log_lines(self) -> list[str]:
        return self.window.log_box.get("1.0", "end").splitlines()

    def wait_for_log(self, needle: str, seconds: float = 3.0) -> bool:
        """The log text box is flushed by the 90 ms after() pump, so we must wait for it."""
        return self.pump(until=lambda: any(needle in line for line in self.log_lines()),
                         seconds=seconds)

    # ---------------------------------------------------------------- tests
    def test_window_built_with_every_page_and_sidebar(self):
        # Pro Vision has two extra pages: the document preview and the document tools.
        self.assertEqual(sorted(self.window.pages),
                         ["documents", "history", "home", "preview", "settings"])
        self.assertEqual(len(self.window.nav_buttons), 5)
        for page in ("history", "settings", "home", "preview", "documents"):
            self.window.show_page(page)
            self.window.update()
            self.assertEqual(self.window.current_page, page)
            # winfo_ismapped() is always 0 for a withdrawn window, so assert the
            # geometry manager instead: show_page() grids one page and removes the rest.
            self.assertEqual(self.window.pages[page].winfo_manager(), "grid")
        for page in ("history", "settings", "home", "preview"):
            self.assertEqual(self.window.pages[page].winfo_manager(), "")
        # "documents" was shown last, so it is the one still gridded.
        self.assertEqual(self.window.pages["documents"].winfo_manager(), "grid")

    def test_documents_page_switches_panels(self):
        self.window.show_page("documents")
        self.window.update()
        self.assertIn("documents", self.window.pages)
        self.assertIn("documents", self.window.nav_buttons)
        # The Analyze panel is visible by default; switching must not raise.
        self.window.doc_mode.set("Search")
        self.window._on_doc_mode("Search")
        self.window.update()
        self.assertEqual(self.window._doc_mode_current, "search")
        self.assertEqual(self.window._doc_panels["search"].winfo_manager(), "grid")
        self.window.doc_mode.set("Analyze")
        self.window._on_doc_mode("Analyze")
        self.window.update()
        self.assertEqual(self.window._doc_mode_current, "analyze")

    def test_documents_settings_round_trip(self):
        self.window.settings.search_root = "D:\\docs"
        self.window.settings.analyzer_fields = "policy number"
        self.window.settings.save()
        reloaded = app_module.Settings.load()
        self.assertEqual(reloaded.search_root, "D:\\docs")
        self.assertEqual(reloaded.analyzer_fields, "policy number")

    def test_offline_licence_verification(self):
        key = app_module.issue_license("pro", "20991231")
        valid, message = app_module.verify_license(key, "pro")
        self.assertTrue(valid, message)

        tampered = key[:-1] + ("0" if key.endswith("1") else "1")
        self.assertFalse(app_module.verify_license(tampered, "pro")[0])
        self.assertFalse(app_module.verify_license("ZC-PRO-20000101-ABCDEF1234", "pro")[0])
        self.assertFalse(app_module.verify_license("nonsense", "pro")[0])
        self.assertFalse(app_module.verify_license("", "pro")[0])
        other = app_module.verify_license(app_module.issue_license("lite", "20991231"), "pro")
        self.assertTrue(other[0])
        self.assertTrue(other[1].startswith("Valid key"))

    @needs_model
    def test_model_status_is_reported(self):
        status = extractor.model_status()
        self.assertTrue(status["ready"], status)
        self.window.show_page("settings")
        self.window.refresh_model_status()
        self.window.update()
        self.assertIn("READY", self.window.model_status_label.cget("text"))

    @needs_model
    def test_batch_populates_table_and_exports(self):
        # One document only: a vision read is ~2 minutes on this hardware, so a multi-file
        # batch here would dominate the suite runtime without testing anything new.
        self.run_queue(["acme_digital.pdf"])

        self.assertEqual(len(self.window.records), 1)
        rows = self.window.queue_tree.get_children()
        self.assertEqual(len(rows), 1)

        first = self.window.queue_tree.item(rows[0], "values")
        self.assertEqual(first[0], "acme_digital.pdf")
        self.assertEqual(first[1], "ACME INDUSTRIAL SUPPLY")
        self.assertEqual(first[2], "INV-2026-0042")
        self.assertEqual(first[3], "2026-03-14")
        self.assertIn("1,375.00", first[4])
        self.assertEqual(int(first[5]), 2)         # line items (Treeview yields strings)
        self.assertEqual(first[7], "Extracted")     # status (after the Items column)
        self.assertAlmostEqual(self.window.progress.get(), 1.0, places=3)

        self.window.export_results()
        self.window.update()
        written = self.window.last_export
        self.assertEqual(set(written), {"csv", "json"})
        for path in written.values():
            self.assertTrue(Path(path).exists())
            self.assertGreater(Path(path).stat().st_size, 0)
        self.assertTrue(any("exported CSV" in line for line in self.log_lines()) or
                        self.wait_for_log("exported CSV"))

    @needs_model
    def test_scan_document_is_actually_read(self):
        """Pro Vision is the edition that *can* read a scan, so it must return data."""
        self.run_queue(["scan_only.pdf"])
        record = next(iter(self.window.records.values()))
        self.assertEqual(record.status, "ok")
        self.assertEqual(record.source_kind, "vision")
        self.assertEqual(record.vendor, "ACME INDUSTRIAL SUPPLY")
        self.assertAlmostEqual(record.grand_total, 1375.0, places=2)
        rows = self.window.queue_tree.get_children()
        self.assertEqual(self.window.queue_tree.item(rows[0], "values")[7], "Extracted")

    @needs_model
    def test_multipage_invoice_reads_totals_from_last_page(self):
        self.run_queue(["multipage_totals.pdf"])
        record = next(iter(self.window.records.values()))
        self.assertEqual(record.pages, 2)
        self.assertAlmostEqual(record.grand_total, 4200.0, places=2)

    @needs_model
    def test_history_records_filters_and_exports(self):
        # History accumulates for the lifetime of the window, so start from a clean slate
        # (it is persisted to the temp HISTORY_FILE for every batch that completes).
        self.window.history.clear()
        self.run_queue(["acme_digital.pdf"])
        self.assertEqual(len([row for row in self.window.history
                              if "acme" in row["file"].lower()]), 1)
        matches = [row for row in self.window.history if "acme" in row["file"].lower()]
        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0]["vendor"], "ACME INDUSTRIAL SUPPLY")

        self.window.history_search.delete(0, "end")
        self.window.history_search.insert(0, "acme")
        self.window._refresh_history_table()
        self.window.update()
        self.assertTrue(self.window.history_tree.get_children())

        self.window.history_search.delete(0, "end")
        self.window.history_search.insert(0, "no-such-vendor")
        self.window._refresh_history_table()
        self.window.update()
        self.assertEqual(self.window.history_tree.get_children(), ())

        self.window.history_search.delete(0, "end")
        self.window._refresh_history_table()
        self.window.export_history()
        self.window.update()
        self.assertTrue(list(self.out_dir.glob("zero_cloud_history_*.csv")))

    def test_appearance_and_date_order_round_trip(self):
        self.window._on_appearance_changed("light")
        self.window.update()
        self.window._on_appearance_changed("dark")
        self.window.update()

        self.window._on_date_order_changed("mdy")
        self.window.update()
        self.assertEqual(self.window.settings.date_order, "mdy")
        self.assertEqual(self.window.date_menu.get(), "mdy")
        self.assertEqual(self.window.settings_date.get(), "mdy")
        self.window._on_date_order_changed("dmy")
        self.window.update()
        self.assertEqual(self.window.settings.date_order, "dmy")

    def test_format_checkboxes_sync_between_pages(self):
        self.window._on_formats_changed()
        self.window.update()
        self.assertEqual(sorted(self.window.settings.formats), ["csv", "json"])
        for fmt in ("csv", "json"):
            self.assertEqual(self.window.settings_formats[fmt].get(), "on")
        self.assertEqual(self.window.settings_formats["xlsx"].get(), "off")

    @needs_model
    def test_engine_selftest_button_reports_pass(self):
        self.window.run_engine_selftest()
        self.window.update()
        self.assertTrue(self.window.selftest_status.cget("text").startswith("PASS"))

    @needs_model
    def test_clear_queue_resets_state(self):
        self.run_queue(["acme_digital.pdf"])
        self.window.clear_queue()
        self.window.update()
        self.assertEqual(self.window.files, [])
        self.assertEqual(self.window.queue_tree.get_children(), ())
        self.assertEqual(self.window.export_button.cget("state"), "disabled")
        self.assertAlmostEqual(self.window.progress.get(), 0.0, places=3)

    def test_duplicate_files_are_queued_once(self):
        self.window.clear_queue()
        path = str(SAMPLES / "acme_digital.pdf")
        self.window.add_paths([path, path, path])
        self.window.update()
        self.assertEqual(len(self.window.files), 1)

    def test_images_are_accepted_and_other_types_are_rejected(self):
        """Pro Vision is the image edition, so a photo must queue - a .docx must not."""
        self.window.clear_queue()
        self.window.add_paths([str(SAMPLES / "photo_invoice.jpg")])
        self.window.update()
        self.assertEqual([p.name for p in self.window.files], ["photo_invoice.jpg"])

        with tempfile.TemporaryDirectory() as tmp:
            docx = Path(tmp) / "invoice.docx"
            docx.write_text("not an invoice", encoding="utf-8")
            self.window.add_paths([str(docx)])
            self.window.update()
        self.assertEqual(len(self.window.files), 1)
        self.assertTrue(self.wait_for_log("skipped unsupported file"))

    def test_drag_and_drop_status_is_reported(self):
        # Regression: the settings page renders this flag, and it used to be read before
        # drag & drop had been enabled, so it always displayed "unavailable".
        self.window.show_page("settings")
        self.window.update()
        text = self.window.dnd_status_label.cget("text")
        self.assertIn("Drag & drop:", text)
        self.assertEqual("active" in text, self.window.dnd_ready)


class ExtractBatchKwargsTests(unittest.TestCase):
    """Regression: Pro's read controls must reach the engine.

    vision_mode / read_quality / max_pages / time_budget_min were saved to
    config.json but never passed to extract_batch(), so the Settings dropdowns
    changed nothing.
    """

    def _kwargs(self, **overrides):
        from types import SimpleNamespace
        fields = dict(model_path="", vision_mode="auto", read_quality="balanced",
                      max_pages=3, time_budget_min=5)
        fields.update(overrides)
        stub = SimpleNamespace(settings=app_module.Settings(**fields))
        return app_module.ZeroCloudLiteApp._extract_batch_kwargs(stub, "dmy")

    def test_read_controls_are_passed_through(self):
        kwargs = self._kwargs()
        self.assertEqual(kwargs["vision_mode"], "auto")
        self.assertEqual(kwargs["quality"], "balanced")
        self.assertEqual(kwargs["max_pages"], 3)
        self.assertEqual(kwargs["time_budget"], 300)   # minutes -> seconds
        self.assertIsNone(kwargs["model_path"])

    def test_zero_pages_falls_back_to_one_not_all_pages(self):
        # A falsy max_pages must never reach the engine: it reads every page there.
        kwargs = self._kwargs(max_pages=0, time_budget_min=0)
        self.assertEqual(kwargs["max_pages"], 1)
        self.assertIsNone(kwargs["time_budget"])


class DocumentsPageTests(unittest.TestCase):
    """Pro Vision's Documents page must exist and its panels must toggle."""

    def test_documents_page_and_nav_exist(self):
        # Uses the shared window built by LiteAppFlowTests via a fresh instance is
        # expensive; instead assert the manifest and hook contract directly.
        self.assertIn("documents", app_module.zc_ui.EXPECTED_PAGES)
        items = app_module.ZeroCloudLiteApp._extra_nav_items(
            app_module.ZeroCloudLiteApp.__new__(app_module.ZeroCloudLiteApp))
        self.assertIn(("documents", "Documents"), items)

    def test_settings_have_search_and_analyzer_fields(self):
        settings = app_module.Settings()
        self.assertEqual(settings.search_root, "")
        self.assertEqual(settings.analyzer_fields, "")


if __name__ == "__main__":
    unittest.main(verbosity=2)
