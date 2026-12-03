"""Zero-Cloud Standard Edition - local LLM invoice extraction desktop app.

The UI, settings store, licence check, crash handler and entry point live in :mod:`zc_ui`,
shared by all three editions. This file is what makes Standard *Standard*: its identity
manifest, plus the model download / verification controls that only an edition with local
weights needs. The engine is the sibling ``extractor.py``.

Run with ``python app.py``. ``--selftest`` exercises the engine and writes
``selftest_report.json`` next to the executable.
"""

from __future__ import annotations

import sys
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import zc_ui                                                    # noqa: E402
import extractor                                               # noqa: E402
import model_downloader                                        # noqa: E402
from dataclasses import dataclass                               # noqa: E402

# ------------------------------------------------------------------ product identity
PRODUCT = "standard"
PRODUCT_TITLE = "Zero-Cloud Standard"
PRODUCT_EDITION = "Standard"
PRODUCT_EXE = "ZeroCloudStandard"
PRODUCT_SPEC = "ZeroCloudStandard.spec"
PRODUCT_ISS = "ZeroCloudStandard.iss"
LICENCE_PREFIX = "ZC-STANDARD"
ENGINE_SUMMARY = "local LLM extraction (Qwen2.5-1.5B GGUF, grammar-constrained JSON)"
ENGINE_LIMITATION = (
    "PDFs with a text layer only. Image-only scans are reported as 'scanned' and "
    "routed to Pro Vision rather than being fed empty text to the model.")
APP_VERSION = "1.0.0"

@dataclass
class Settings(zc_ui.Settings):
    """Standard adds the location of the local GGUF weights."""

    model_path: str = ""


zc_ui.configure(
    SETTINGS_CLASS=Settings,
    PRODUCT=PRODUCT, PRODUCT_TITLE=PRODUCT_TITLE, PRODUCT_EDITION=PRODUCT_EDITION,
    PRODUCT_EXE=PRODUCT_EXE, PRODUCT_SPEC=PRODUCT_SPEC, PRODUCT_ISS=PRODUCT_ISS,
    LICENCE_PREFIX=LICENCE_PREFIX, ENGINE_SUMMARY=ENGINE_SUMMARY,
    ENGINE_LIMITATION=ENGINE_LIMITATION, APP_VERSION=APP_VERSION,
    REQUIRE_LICENSE=True,
)

# Colours and widgets used by the model section below come from the shared module.
ACCENT = zc_ui.ACCENT
ACCENT_HOVER = zc_ui.ACCENT_HOVER
ACCENT_ALT = zc_ui.ACCENT_ALT
CARD_ALT = zc_ui.CARD_ALT
TEXT_MUTED = zc_ui.TEXT_MUTED
OK_GREEN = zc_ui.OK_GREEN
WARN_AMBER = zc_ui.WARN_AMBER
ERR_RED = zc_ui.ERR_RED
ctk = zc_ui.ctk


class ZeroCloudLiteApp(zc_ui.ZeroCloudLiteApp):
    """Standard: the shared shell plus local-model management.

    The class name is kept unchanged because the shared shell, the tests and
    ``build_installer.py`` all refer to it.
    """

    #: Standard's engine returns line items, so the queue table gets an Items column.
    SHOW_ITEMS_COLUMN = True

    def _build_model_section(self, holder, section, note, state) -> None:
        section("Model")
        self.model_status_label = ctk.CTkLabel(
            holder, text="", text_color=TEXT_MUTED, justify="left", wraplength=760)
        self.model_status_label.grid(row=state["row"], column=0, sticky="w", padx=16)
        state["row"] += 1
        model_row = ctk.CTkFrame(holder, fg_color="transparent")
        model_row.grid(row=state["row"], column=0, sticky="ew", padx=16, pady=(6, 0))
        model_row.grid_columnconfigure(0, weight=1)
        state["row"] += 1
        self.model_entry = ctk.CTkEntry(model_row, placeholder_text="Model folder (optional)")
        self.model_entry.grid(row=0, column=0, sticky="ew")
        if self.settings.model_path:
            self.model_entry.insert(0, self.settings.model_path)
        ctk.CTkButton(model_row, text="Save path", width=110, fg_color=CARD_ALT,
                      hover_color=ACCENT, command=self._save_model_path).grid(
            row=0, column=1, padx=(8, 0))
        ctk.CTkButton(model_row, text="Download / verify", width=150, fg_color=ACCENT,
                      hover_color=ACCENT_HOVER, command=self.download_model).grid(
            row=0, column=2, padx=(8, 0))
        self.model_progress = ctk.CTkProgressBar(holder, progress_color=ACCENT_ALT)
        self.model_progress.grid(row=state["row"], column=0, sticky="ew", padx=16, pady=(10, 0))
        self.model_progress.set(0)
        state["row"] += 1
        note(f"Engine: {extractor.ENGINE_NAME}. Weights are fetched once from Hugging Face "
             f"and cached in {model_downloader.models_dir()}; after that the app runs fully "
             f"offline. Drop a .gguf next to the executable to deploy without any download.")
        self.after(120, self.refresh_model_status)




    def _extract_batch_kwargs(self, date_order: str) -> dict:
        """Pass the configured model folder through to the engine.

        Without this the "Model folder" setting only chose where downloads land;
        extraction always searched the default locations and reported the model
        missing even after a successful download into the custom folder.
        """
        return {"date_order": date_order,
                "model_path": self.settings.model_path or None}

    def _on_model_event(self, kind: str, payload) -> None:
            if kind == "model_progress":
                fraction, message = payload
                self.model_progress.set(fraction)
                self.model_status_label.configure(text=message, text_color=TEXT_MUTED)
            elif kind == "model_status":
                self.model_status_label.configure(text=payload, text_color=TEXT_MUTED)
            elif kind == "model_done":
                self.model_progress.set(1)
                self.model_status_label.configure(text=f"READY  {payload}", text_color=OK_GREEN)
                self.log(f"model ready: {payload}")
            elif kind == "model_error":
                self.model_status_label.configure(text=f"FAILED  {payload}", text_color=ERR_RED)
                self.log(f"model download failed: {payload}")
    def _save_model_path(self) -> None:
            path = self.model_entry.get().strip()
            if path and not Path(path).expanduser().exists():
                self.log(f"model folder not found: {path}")
            self.settings.model_path = str(Path(path).expanduser()) if path else ""
            self.settings.save()
            self.log(f"model folder set to {self.settings.model_path or '(default)'}")
    def cancel_model_download(self) -> None:
            if self.model_worker and self.model_worker.is_alive():
                self.model_cancel.set()
                self.log("model download cancellation requested")
    def download_model(self) -> None:
            """Download (or verify) the weights on a worker thread with live progress."""
            if self.model_worker and self.model_worker.is_alive():
                self.log("a model operation is already running")
                return
            self.model_status_label.configure(text="downloading ...", text_color=TEXT_MUTED)
            self.model_progress.set(0)
            def report(done: int, total: int, message: str) -> None:
                if total:
                    self.events.put(("model_progress", (done / total, message)))
                else:
                    self.events.put(("model_status", message))
            def work() -> None:
                try:
                    path = model_downloader.ensure_model(
                        model_downloader.TEXT_MODEL,
                        Path(self.settings.model_path) if self.settings.model_path else None,
                        progress=report, cancel=self.model_cancel)
                    self.events.put(("model_done", str(path)))
                except model_downloader.ModelError as exc:
                    self.events.put(("model_error", str(exc)))
            self.model_cancel.clear()
            self.model_worker = threading.Thread(target=work, daemon=True)
            self.model_worker.start()
    def refresh_model_status(self) -> None:
            """Read engine state without loading the model (safe to call from the UI thread)."""
            status = extractor.model_status()
            ready = bool(status.get("ready"))
            message = status.get("message", "")
            if ready and status.get("size_mb"):
                message = f"{message} ({status['size_mb']} MB)"
            self.model_status_label.configure(
                text=("READY  " if ready else "MISSING  ") + message,
                text_color=OK_GREEN if ready else WARN_AMBER)
from zc_ui import (                                                # noqa: E402,F401
    APP_DIR, APP_NAME, CONFIG_FILE, CRASH_LOG, DND_AVAILABLE, HISTORY_FILE,
    app_base_dir, bundled_sample, engine_versions, fmt_money, install_crash_handler,
    issue_license, load_history, main, report_crash, run_selftest_cli, save_history,
    verify_license,
)

if __name__ == "__main__":
    sys.exit(main())
