"""GUI-level tests for Zero-Cloud Lite: real window, real batch, real exports.

These build the actual CustomTkinter window (withdrawn) and drive it the way a user would -
queue files, start a batch, let the worker thread finish, export, then inspect the tables.
Settings/history are redirected into a temporary directory so the user's real
%APPDATA%\\ZeroCloudSuite state is never touched.

Run with::

    ..\\.venvs\\lite\\Scripts\\python.exe -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PRODUCT = ROOT / "product_1_lite"
SAMPLES = ROOT / "samples"
for extra in (str(PRODUCT), str(ROOT / "tools")):
    if extra not in sys.path:
        sys.path.insert(0, extra)

import app as app_module                            # noqa: E402
import make_sample_docs as corpus                   # noqa: E402

#: The module that owns the crash handler, the dialog helpers and ``_gui_root``. ``app``
#: only re-exports these names, so the owner - not the re-export - is what must be patched.
shell = sys.modules["zc_ui"]


def setUpModule() -> None:  # noqa: N802 - unittest naming
    """Suppress modal dialogs for this module.

    Tests here deliberately drive failure paths that pop a message box: the crash reporter,
    and saving settings/history into an unwritable location. A modal dialog blocks until a
    human clicks OK, so in a non-interactive run the suite hangs forever rather than
    failing, and the window can sit unnoticed behind other windows.

    Suppressing centrally (instead of per test) is deliberate. This trap has now been hit
    three times - a stubbed ``main()``, the launch check, and a class-level window - and each
    time the fix was local, so the next test could reintroduce it. The flag makes it
    structurally impossible: no test in this module can raise a blocking dialog, whatever it
    does with ``_gui_root``.
    """
    shell.SILENT_DIALOGS = True
    shell._gui_root = None


def tearDownModule() -> None:  # noqa: N802 - unittest naming
    shell.SILENT_DIALOGS = False
    shell._gui_root = None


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
        # The window is gone but a stale _gui_root would still look "live" to
        # report_crash/_warn_once, which is exactly the state that makes a later failure-path
        # test pop a modal dialog.
        shell._gui_root = None
        cls.tmp.cleanup()

    # -------------------------------------------------------------- helpers
    def pump(self, until=None, seconds: float = 30.0) -> bool:
        """Drive the Tk event loop (the app only updates its widgets from the main thread)."""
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
        self.assertTrue(finished, "batch did not finish within the timeout")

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
        key = app_module.issue_license("lite", "20991231")
        valid, message = app_module.verify_license(key, "lite")
        self.assertTrue(valid, message)

        tampered = key[:-1] + ("0" if key.endswith("1") else "1")
        self.assertFalse(app_module.verify_license(tampered, "lite")[0])
        self.assertFalse(app_module.verify_license("ZC-LITE-20000101-ABCDEF1234", "lite")[0])
        self.assertFalse(app_module.verify_license("nonsense", "lite")[0])
        self.assertFalse(app_module.verify_license("", "lite")[0])
        other = app_module.verify_license(app_module.issue_license("pro", "20991231"), "lite")
        self.assertTrue(other[0])
        self.assertTrue(other[1].startswith("Valid key"))

    def test_batch_populates_table_and_exports(self):
        self.run_queue(["acme_digital.pdf", "euro_vat.pdf", "messy_labels.pdf"])

        self.assertEqual(len(self.window.records), 3)
        rows = self.window.queue_tree.get_children()
        self.assertEqual(len(rows), 3)

        first = self.window.queue_tree.item(rows[0], "values")
        self.assertEqual(first[0], "acme_digital.pdf")
        self.assertEqual(first[1], "ACME INDUSTRIAL SUPPLY")
        self.assertEqual(first[2], "INV-2026-0042")
        self.assertEqual(first[3], "2026-03-14")
        self.assertIn("1,375.00", first[4])
        self.assertEqual(first[6], "Extracted")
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
        self.assertIn("Pro Vision", self.window.queue_tree.item(rows[0], "values")[6])
        self.assertTrue(self.wait_for_log("Pro Vision"))

    def test_multipage_invoice_reads_totals_from_last_page(self):
        self.run_queue(["multipage_totals.pdf"])
        record = next(iter(self.window.records.values()))
        self.assertEqual(record.pages, 2)
        self.assertAlmostEqual(record.grand_total, 4200.0, places=2)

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

    def test_engine_selftest_button_reports_pass(self):
        self.window.run_engine_selftest()
        self.window.update()
        self.assertTrue(self.window.selftest_status.cget("text").startswith("PASS"))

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


class MainEntryPointTests(unittest.TestCase):
    """``main()`` must *instantiate* the app class before using it.

    Regression: ``main()`` did ``app = resolve_app_class()`` and then called
    ``app.mainloop()`` on the *class*, so the shipped frozen build died instantly with
    ``CTk.mainloop() missing 1 required positional argument: 'self'``. Customers saw
    "nothing happens" after install. ``--launch-check`` still passed because that path
    correctly called ``app_class()`` - so the bug survived a green build.
    """

    def test_resolve_app_class_returns_an_instantiable_subclass(self):
        cls = app_module.resolve_app_class()
        self.assertTrue(isinstance(cls, type), "resolve_app_class must return a class")
        self.assertTrue(issubclass(cls, app_module.ZeroCloudLiteApp))

    def test_main_instantiates_rather_than_using_the_bare_class(self):
        # Drive main() with a stub class and a stub instance factory so no real window
        # is created; the assertion is on *how* main() uses the resolved class.
        created = []

        class FakeApp:
            def __init__(self):
                created.append(self)
                self.looped = False
                self.paths = None

            def add_paths(self, paths):
                self.paths = paths

            def mainloop(self):
                self.looped = True

        # main() lives in zc_ui, so the patch must land on *its* globals - patching the
        # app_module re-export would be silently ignored and build a real window.
        original_resolve = shell.resolve_app_class
        original_crash = shell.install_crash_handler
        original_gate = shell.licence_gate
        original_root = shell._gui_root
        shell.resolve_app_class = lambda: FakeApp
        shell.install_crash_handler = lambda: None
        shell.licence_gate = lambda: True
        try:
            rc = app_module.main(["sample.pdf"])
        finally:
            shell.resolve_app_class = original_resolve
            shell.install_crash_handler = original_crash
            shell.licence_gate = original_gate
            # main() publishes the app as _gui_root, so a stub would be left looking like a
            # live GUI. Restore it rather than relying on SILENT_DIALOGS to cover for us.
            shell._gui_root = original_root

        self.assertEqual(rc, 0)
        self.assertEqual(len(created), 1, "main() must construct exactly one app instance")
        self.assertTrue(created[0].looped, "main() must mainloop on the instance")
        self.assertEqual(created[0].paths, ["sample.pdf"])


class LaunchCheckTests(unittest.TestCase):
    """``--launch-check`` and the real launch path must agree.

    The launch check is the gate that is supposed to prove the shipped binary opens a
    window. It previously instantiated the class correctly while ``main()`` did not, so
    it reported success on a build that could not actually start. These keep the two
    paths in step.
    """

    def test_launch_check_reports_ok_and_all_expected_pages(self):
        report = {}
        # This builds a *real* window and publishes it as zc_ui._gui_root. The module-level
        # SILENT_DIALOGS flag means a stale reference here cannot pop a blocking dialog in a
        # later test; _gui_root is still reset so no test inherits a dead window.
        try:
            app_module.run_launch_check()
            report = json.loads((app_module.app_base_dir() / "launch_check.json")
                                .read_text(encoding="utf-8"))
        finally:
            shell._gui_root = None
            (app_module.app_base_dir() / "launch_check.json").unlink(missing_ok=True)

        self.assertTrue(report.get("ok"), f"launch check failed: {report}")
        # NB: report["subclass"] is False for Lite by design - Lite *is* the base class.
        # It only distinguishes Standard/Pro, which subclass it. Asserting it here would
        # be wrong, so just check the right class was launched.
        self.assertEqual(report.get("app_class"), "zc_ui.ZeroCloudLiteApp", report)
        self.assertEqual(report.get("missing_pages"), [], report)
        self.assertIn("home", report.get("pages", []), report)


class DialogSuppressionTests(unittest.TestCase):
    """Failure-path tests must never raise a blocking dialog, however the GUI state leaks.

    Three separate hangs all had the same shape: a test set (or left set) ``_gui_root`` and a
    later failure-path test popped a *modal* messagebox that waits for a click. On a machine
    with nobody to dismiss it the suite hangs forever. The module-level ``SILENT_DIALOGS``
    flag is what makes that structurally impossible; these assert the flag and the behaviour.
    """

    def test_module_runs_with_dialogs_suppressed(self):
        self.assertTrue(shell.SILENT_DIALOGS,
                        "setUpModule must suppress dialogs for the test run")

    def test_no_modal_can_appear_even_with_a_live_gui_root(self):
        import tkinter.messagebox as mbox

        calls: list[str] = []
        original_warn = mbox.showwarning
        original_error = mbox.showerror
        mbox.showwarning = lambda *a, **k: calls.append("warning") or "ok"  # type: ignore[assignment]
        mbox.showerror = lambda *a, **k: calls.append("error") or "ok"  # type: ignore[assignment]
        self.addCleanup(setattr, mbox, "showwarning", original_warn)
        self.addCleanup(setattr, mbox, "showerror", original_error)

        # Worst case on purpose: a live-looking GUI root. Suppress anyway.
        saved_root = shell._gui_root
        shell._gui_root = object()
        unique = f"probe {time.monotonic_ns()} (silenced, no dialog went up)"
        try:
            shell._warn_once(unique)
            with tempfile.TemporaryDirectory() as tmp:
                target = Path(tmp) / "crash.log"
                saved_log, shell.CRASH_LOG = shell.CRASH_LOG, target
                # noqa: E402,E501 - deliberate long names in this test only
                try:
                    shell.report_crash("TestProbe", unique)
                finally:
                    shell.CRASH_LOG = saved_log
                self.assertTrue(target.exists(), "the crash must still be logged")
                self.assertIn(unique, target.read_text(encoding="utf-8"))
        finally:
            shell._gui_root = saved_root
        self.assertIn(unique, shell._warned, "the warning must still be surfaced")
        self.assertEqual(calls, [], "no modal dialog may block the test run")


class ExtractBatchKwargsTests(unittest.TestCase):
    """The batch worker must pass engine kwargs through the product hook."""

    def test_lite_passes_only_date_order(self):
        from types import SimpleNamespace
        stub = SimpleNamespace(settings=app_module.Settings())
        kwargs = app_module.ZeroCloudLiteApp._extract_batch_kwargs(stub, "mdy")
        self.assertEqual(kwargs, {"date_order": "mdy"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
