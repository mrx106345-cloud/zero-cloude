"""Zero-Cloud Pro Vision Edition - local vision invoice extraction desktop app.

The UI, settings store, licence check, crash handler and entry point live in :mod:`zc_ui`,
shared by all three editions. This file is what makes Pro Vision *Pro Vision*: its identity
manifest, plus the controls that only a vision edition needs - downloading the model and
its projector, and the read-quality / page-count selectors that bound a pixel-level read.
The engine is the sibling ``extractor.py``.

Run with ``python app.py``. ``--selftest`` exercises the engine and writes
``selftest_report.json`` next to the executable.
"""

from __future__ import annotations

import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import zc_ui                                                    # noqa: E402
import cuda_runtime                                             # noqa: E402
import extractor                                               # noqa: E402
import model_downloader                                        # noqa: E402

# ------------------------------------------------------------------ product identity
PRODUCT = "pro"
PRODUCT_TITLE = "Zero-Cloud Pro Vision"
PRODUCT_EDITION = "Pro Vision"
PRODUCT_EXE = "ZeroCloudPro"
PRODUCT_SPEC = "ZeroCloudPro.spec"
PRODUCT_ISS = "ZeroCloudPro.iss"
LICENCE_PREFIX = "ZC-PRO"
ENGINE_SUMMARY = "local vision extraction (Qwen2.5-VL-3B GGUF + projector)"
ENGINE_LIMITATION = (
    "Reads scans and photos from pixels. Maximum 8 pages per document; a longer "
    "document is summarised rather than fully itemised.")
APP_VERSION = "1.0.0"


@dataclass
class Settings(zc_ui.Settings):
    """Pro adds the model location and the controls that bound a vision read."""

    model_path: str = ""
    auto_download_model: bool = True
    vision_mode: str = "auto"
    read_quality: str = "balanced"
    max_pages: int = 1
    time_budget_min: int = 0


zc_ui.configure(
    SETTINGS_CLASS=Settings,
    # Pro reads scans and photos, and can emit a QuickBooks import file alongside the
    # plain exports, so its file pickers and format picker differ from Lite's.
    SUPPORTED_SUFFIXES=(".pdf", ".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"),
    DEFAULT_FORMATS=("csv", "xlsx", "json", "quickbooks"),
    FILE_DIALOG_TYPES=[("Invoices and scans",
                        "*.pdf *.png *.jpg *.jpeg *.bmp *.webp *.tif *.tiff"),
                       ("PDF documents", "*.pdf"),
                       ("Images", "*.png *.jpg *.jpeg *.bmp *.webp"),
                       ("All files", "*.*")],
    SCAN_GLOBS=("*.pdf", "*.png", "*.jpg", "*.jpeg", "*.bmp", "*.webp", "*.tif", "*.tiff"),
    PRODUCT=PRODUCT, PRODUCT_TITLE=PRODUCT_TITLE, PRODUCT_EDITION=PRODUCT_EDITION,
    PRODUCT_EXE=PRODUCT_EXE, PRODUCT_SPEC=PRODUCT_SPEC, PRODUCT_ISS=PRODUCT_ISS,
    LICENCE_PREFIX=LICENCE_PREFIX, ENGINE_SUMMARY=ENGINE_SUMMARY,
    ENGINE_LIMITATION=ENGINE_LIMITATION, APP_VERSION=APP_VERSION,
    # Pro is the only edition with the document preview, so the build gate must
    # require its page to exist - that is what catches a launch falling back to the
    # shared base class.
    EXPECTED_PAGES=("history", "home", "preview", "settings"),
)

ACCENT = zc_ui.ACCENT
ACCENT_HOVER = zc_ui.ACCENT_HOVER
ACCENT_ALT = zc_ui.ACCENT_ALT
CARD_ALT = zc_ui.CARD_ALT
TEXT_MAIN = zc_ui.TEXT_MAIN
TEXT_MUTED = zc_ui.TEXT_MUTED
OK_GREEN = zc_ui.OK_GREEN
WARN_AMBER = zc_ui.WARN_AMBER
ERR_RED = zc_ui.ERR_RED
DATE_ORDERS = zc_ui.DATE_ORDERS
ctk = zc_ui.ctk


class ZeroCloudLiteApp(zc_ui.ZeroCloudLiteApp):
    """Pro Vision: the shared shell plus model management and read controls.

    The class name is unchanged so the shared shell, the tests and
    ``build_installer.py`` keep referring to it.
    """

    #: Pro's engine returns line items, so the queue table gets an Items column.
    SHOW_ITEMS_COLUMN = True

    #: Pro is the only edition that reads images, so it is the only one that can show the
    #: user the page the model will actually read.
    SHOW_PREVIEW = True

    def _build_model_section(self, holder, section, note, state) -> None:
        section("Model")
        self.model_status_label = ctk.CTkLabel(
            holder, text="", text_color=TEXT_MUTED, justify="left", wraplength=760,
            font=ctk.CTkFont(family="Consolas", size=11))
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
        note(f"Engine: {extractor.ENGINE_NAME}. Two files are required (the model and the "
             f"multimodal projector); both are fetched once from Hugging Face and cached in "
             f"{model_downloader.models_dir()}. After that the app runs fully offline - drop "
             f"the .gguf files into a models folder beside the executable to deploy with no "
             f"download at all.")

        section("Reading")
        quality_row = ctk.CTkFrame(holder, fg_color="transparent")
        quality_row.grid(row=state["row"], column=0, sticky="ew", padx=16)
        quality_row.grid_columnconfigure(1, weight=1)
        state["row"] += 1
        ctk.CTkLabel(quality_row, text="Read quality", text_color=TEXT_MAIN).grid(
            row=0, column=0, sticky="w")
        self.quality_menu = ctk.CTkOptionMenu(
            quality_row, values=list(extractor.READ_QUALITY), width=140,
            command=self._on_quality_changed)
        self.quality_menu.grid(row=0, column=1, sticky="w", padx=(10, 0))
        if self.settings.read_quality in extractor.READ_QUALITY:
            self.quality_menu.set(self.settings.read_quality)
        ctk.CTkLabel(
            quality_row, text="quick = fastest (about half the time), accurate = best detail",
            text_color=TEXT_MUTED, font=ctk.CTkFont(size=11)).grid(
            row=0, column=2, sticky="w", padx=(12, 0))

        pages_row = ctk.CTkFrame(holder, fg_color="transparent")
        pages_row.grid(row=state["row"], column=0, sticky="ew", padx=16, pady=(8, 0))
        pages_row.grid_columnconfigure(1, weight=1)
        state["row"] += 1
        ctk.CTkLabel(pages_row, text="Pages to read", text_color=TEXT_MAIN).grid(
            row=0, column=0, sticky="w")
        self.pages_menu = ctk.CTkOptionMenu(
            pages_row, values=[str(n) for n in range(1, extractor.MAX_PAGES + 1)], width=140,
            command=self._on_pages_changed)
        self.pages_menu.grid(row=0, column=1, sticky="w", padx=(10, 0))
        self.pages_menu.set(str(self.settings.max_pages or 1))
        ctk.CTkLabel(
            pages_row, text="pages read per document; the rest are reported as not read",
            text_color=TEXT_MUTED, font=ctk.CTkFont(size=11)).grid(
            row=0, column=2, sticky="w", padx=(12, 0))
        note("Vision reading on a CPU is slow: expect roughly 2 minutes per page, because "
             "the model writes a lot of JSON. Use 'quick' quality and the default 1 page for "
             "a fast first look, then raise 'Pages to read' when you need the whole bill. "
             "A normal text PDF is far quicker in Standard, and instantaneous in Lite.")
        self.after(120, self.refresh_model_status)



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
                    ready = model_downloader.ensure_models(
                        Path(self.settings.model_path) if self.settings.model_path else None,
                        progress=report, cancel=self.model_cancel)
                    self.events.put(("model_done", ", ".join(ready.values())))
                except model_downloader.ModelError as exc:
                    self.events.put(("model_error", str(exc)))

            self.model_cancel.clear()
            self.model_worker = threading.Thread(target=work, daemon=True)
            self.model_worker.start()
    def refresh_model_status(self) -> None:
            """Read engine state without loading the model (safe to call from the UI thread)."""
            status = extractor.model_status()
            ready = bool(status.get("ready"))
            lines = []
            for name, info in (status.get("files") or {}).items():
                if not info.get("present"):
                    lines.append(f"MISSING  {name} - {info.get('message', '')}")
                else:
                    size = f" ({info['size_mb']} MB)" if info.get("size_mb") else ""
                    lines.append(f"{'OK' if info.get('ok') else 'BAD'}  {info['message']}{size}")
            lines.append("GPU  " + ("CUDA available" if status.get("gpu")
                                   else "NOT DETECTED - Pro Vision needs an NVIDIA GPU"))
            # Lead with one word so the answer is obvious at a glance: READY only when
            # every required file is present and checksum-verified.
            lines.insert(0, "READY - both the model and the projector are verified"
                         if ready else "NOT READY - see the file list below")
            self.model_status_label.configure(
                text="\n".join(lines) if lines else "not found",
                text_color=OK_GREEN if ready else WARN_AMBER)
    def _on_quality_changed(self, value: str) -> None:
            if value in extractor.READ_QUALITY:
                self.settings.read_quality = value
                self.settings.save()
                self.log(f"read quality set to {value}")
    def _on_pages_changed(self, value: str) -> None:
            try:
                pages = max(1, int(value))
            except (TypeError, ValueError):
                return
            self.settings.max_pages = pages
            self.settings.save()
            self.log(f"pages to read set to {pages}")


from zc_ui import (                                                # noqa: E402,F401
    APP_DIR, APP_NAME, CONFIG_FILE, CRASH_LOG, DND_AVAILABLE, HISTORY_FILE,
    app_base_dir, bundled_sample, engine_versions, fmt_money, install_crash_handler,
    issue_license, load_history, main, report_crash, run_selftest_cli, save_history,
    verify_license,
)

if __name__ == "__main__":
    sys.exit(main())
