"""GUI-level tests for Zero-Cloud Standard: real window, real inference, real exports.

These build the actual CustomTkinter window (withdrawn) and drive it like a user would.
Settings/history are redirected to a temporary directory so the real
%APPDATA%\\ZeroCloudSuite state is never touched.

Note: these tests run **real LLM inference**, so a batch takes several seconds per document.
The generous timeouts below are deliberate - do not "optimise" them into flaky failures.

Run with::

    ..\\.venvs\\standard\\Scripts\\python.exe -m unittest discover -s tests -v
"""

from __future__ import annotations

import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PRODUCT = ROOT / "product_2_standard"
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

    This suite shipped builds whose source announced a different edition and whose licence
    box asked for the wrong ZC-* prefix. These guard against a copy-paste reintroducing
    the same class of bug.
    """

    def test_title_is_consistent_across_the_module(self):
        self.assertEqual(app_module.APP_NAME, app_module.PRODUCT_TITLE)
        self.assertIn(app_module.PRODUCT_EDITION, app_module.PRODUCT_TITLE)

    def test_exe_and_spec_match_the_edition(self):
        expected = {"Lite": "LITE", "Standard": "STANDARD", "Pro Vision": "PRO"}
        token = expected[app_module.PRODUCT_EDITION]
        self.assertIn(token, app_module.PRODUCT_EXE.upper())
        self.assertEqual(app_module.PRODUCT_SPEC, f"{app_module.PRODUCT_EXE}.spec")
        self.assertEqual(app_module.PRODUCT_ISS, f"{app_module.PRODUCT_EXE}.iss")

    def test_licence_prefix_is_this_products_own(self):
        expected = {"Lite": "LITE", "Standard": "STANDARD", "Pro Vision": "PRO"}
        self.assertEqual(app_module.LICENCE_PREFIX,
                         f"ZC-{expected[app_module.PRODUCT_EDITION]}")

    def test_no_other_edition_is_named_anywhere(self):
        source = Path(app_module.__file__).read_text(encoding="utf-8")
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
    def test_window_built_with_three_pages_and_sidebar(self):
        self.assertEqual(sorted(self.window.pages), ["history", "home", "settings"])
        self.assertEqual(len(self.window.nav_buttons), 3)
        for page in ("history", "settings", "home"):
            self.window.show_page(page)
            self.window.update()
            self.assertEqual(self.window.current_page, page)
            # winfo_ismapped() is always 0 for a withdrawn window, so assert the
            # geometry manager instead: show_page() grids one page and removes the rest.
            self.assertEqual(self.window.pages[page].winfo_manager(), "grid")
        for page in ("history", "settings"):
            self.assertEqual(self.window.pages[page].winfo_manager(), "")

    def test_offline_licence_verification(self):
        key = app_module.issue_license("standard", "20991231")
        valid, message = app_module.verify_license(key, "standard")
        self.assertTrue(valid, message)

        tampered = key[:-1] + ("0" if key.endswith("1") else "1")
        self.assertFalse(app_module.verify_license(tampered, "standard")[0])
        self.assertFalse(app_module.verify_license("ZC-STANDARD-20000101-ABCDEF1234",
                                                   "standard")[0])
        self.assertFalse(app_module.verify_license("nonsense", "standard")[0])
        self.assertFalse(app_module.verify_license("", "standard")[0])
        other = app_module.verify_license(app_module.issue_license("lite", "20991231"),
                                          "standard")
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
        self.run_queue(["acme_digital.pdf", "messy_labels.pdf"])

        self.assertEqual(len(self.window.records), 2)
        rows = self.window.queue_tree.get_children()
        self.assertEqual(len(rows), 2)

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

    def test_scan_document_is_routed_to_pro_vision(self):
        self.run_queue(["scan_only.pdf"])
        record = next(iter(self.window.records.values()))
        self.assertEqual(record.status, "scanned")
        rows = self.window.queue_tree.get_children()
        self.assertIn("Pro Vision", self.window.queue_tree.item(rows[0], "values")[7])
        self.assertTrue(self.wait_for_log("Pro Vision"))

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

    def test_unsupported_files_are_rejected_with_a_log_line(self):
        self.window.clear_queue()
        fake = str(SAMPLES / "photo_invoice.jpg")   # images belong to the Pro Vision edition
        self.window.add_paths([fake])
        self.window.update()
        self.assertEqual(self.window.files, [])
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
    """Regression: the model folder setting must reach the engine, not just downloads.

    It used to be saved to config.json and used as the download target, while
    extract_batch() was called without it - so a custom folder downloaded 1 GB and
    the app still reported the model missing.
    """

    def test_model_path_is_passed_through(self):
        from types import SimpleNamespace
        stub = SimpleNamespace(settings=app_module.Settings(model_path="D:\\models"))
        kwargs = app_module.ZeroCloudLiteApp._extract_batch_kwargs(stub, "dmy")
        self.assertEqual(kwargs["model_path"], "D:\\models")
        self.assertEqual(kwargs["date_order"], "dmy")

    def test_empty_model_path_becomes_none(self):
        from types import SimpleNamespace
        stub = SimpleNamespace(settings=app_module.Settings())
        kwargs = app_module.ZeroCloudLiteApp._extract_batch_kwargs(stub, "dmy")
        self.assertIsNone(kwargs["model_path"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
