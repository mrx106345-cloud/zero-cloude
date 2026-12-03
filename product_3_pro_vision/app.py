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

import json
import queue
import sys
import threading
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from tkinter import filedialog                                      # noqa: E402

import zc_ui                                                    # noqa: E402
import analyzer                                                 # noqa: E402
import cuda_runtime                                             # noqa: E402
import docsearch                                                # noqa: E402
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
    search_root: str = ""
    analyzer_fields: str = ""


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
    REQUIRE_LICENSE=True,
    # Pro is the only edition with the document preview, so the build gate must
    # require its page to exist - that is what catches a launch falling back to the
    # shared base class.
    EXPECTED_PAGES=("documents", "history", "home", "preview", "settings"),
)

ACCENT = zc_ui.ACCENT
ACCENT_HOVER = zc_ui.ACCENT_HOVER
ACCENT_ALT = zc_ui.ACCENT_ALT
CARD_BG = zc_ui.CARD_BG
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
        note("Vision reading speed depends on the backend: about 10 s per page when the "
             "GPU is used, several minutes per page on CPU. Use 'quick' quality and the "
             "default 1 page for a fast first look, then raise 'Pages to read' when you "
             "need the whole bill. A normal text PDF is far quicker in Standard, and "
             "instantaneous in Lite.")
        self.after(120, self.refresh_model_status)



    def _extract_batch_kwargs(self, date_order: str) -> dict:
        """Pass the read controls saved on the Settings page through to the engine.

        These settings previously only persisted to config.json - extraction always
        ran on the engine defaults, so "Read quality" and "Pages to read" changed
        nothing. ``time_budget_min`` is stored in minutes; the engine wants seconds.
        """
        budget = self.settings.time_budget_min or 0
        return {"date_order": date_order,
                "model_path": self.settings.model_path or None,
                "vision_mode": self.settings.vision_mode,
                # Never pass None/0: the engine treats a falsy max_pages as "read every
                # page", which is the opposite of the safe default.
                "max_pages": max(1, int(self.settings.max_pages or 1)),
                "quality": self.settings.read_quality,
                "time_budget": budget * 60 or None}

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

    # ------------------------------------------------------------ documents page
    # Pro-only surface: general document analysis and name search. Everything runs on
    # worker threads posting to self._doc_events - the shared event queue only knows
    # batch kinds, so this page keeps its own.

    def _extra_nav_items(self):
        return [("documents", "Documents")]

    def _build_extra_pages(self) -> None:
        self._doc_events: "queue.Queue[tuple]" = queue.Queue()
        self._doc_cancel = threading.Event()
        self._build_documents_page()
        self.after(120, self._drain_doc_events)

    def _build_documents_page(self) -> None:
        page = ctk.CTkFrame(self, fg_color="transparent")
        page.grid_columnconfigure(0, weight=1)
        page.grid_rowconfigure(1, weight=1)
        self.pages["documents"] = page

        header = ctk.CTkFrame(page, fg_color=CARD_BG, corner_radius=12)
        header.grid(row=0, column=0, sticky="ew")
        header.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(header, text="Document tools",
                     font=ctk.CTkFont(size=15, weight="bold")).grid(
            row=0, column=0, sticky="w", padx=14, pady=10)
        self.doc_mode = ctk.CTkSegmentedButton(
            header, values=["Analyze", "Search"], command=self._on_doc_mode)
        self.doc_mode.set("Analyze")
        self.doc_mode.grid(row=0, column=1, padx=10)
        self.doc_status = ctk.CTkLabel(header, text="", text_color=TEXT_MUTED,
                                       font=ctk.CTkFont(size=11))
        self.doc_status.grid(row=0, column=2, padx=(0, 14))

        holder = ctk.CTkFrame(page, fg_color="transparent")
        holder.grid(row=1, column=0, sticky="nsew", pady=(12, 0))
        holder.grid_columnconfigure(0, weight=1)
        holder.grid_rowconfigure(0, weight=1)
        self._doc_panels: dict[str, ctk.CTkFrame] = {}
        self._search_rows: list[dict] = []
        self._search_row_map: dict[str, dict] = {}
        self._batch_results: list[dict] = []
        self._doc_mode_current = "analyze"
        self._build_analyze_panel(holder)
        self._build_search_panel(holder)
        self._doc_panels["analyze"].grid(row=0, column=0, sticky="nsew")
        self._doc_panels["search"].grid_remove()

    def _on_doc_mode(self, value: str) -> None:
        self._doc_mode_current = value.lower()
        for key, panel in self._doc_panels.items():
            if key == value.lower():
                panel.grid(row=0, column=0, sticky="nsew")
            else:
                panel.grid_remove()

    # ------------------------------------------------------------- analyze panel
    def _build_analyze_panel(self, holder) -> None:
        panel = ctk.CTkScrollableFrame(holder, fg_color=CARD_BG, corner_radius=12)
        self._doc_panels["analyze"] = panel

        file_row = ctk.CTkFrame(panel, fg_color="transparent")
        file_row.pack(fill="x", padx=14, pady=(14, 4))
        file_row.grid_columnconfigure(0, weight=1)
        self.analyze_file = ctk.CTkEntry(file_row, placeholder_text="Document to analyse (PDF or image)")
        self.analyze_file.grid(row=0, column=0, sticky="ew")
        ctk.CTkButton(file_row, text="Browse", width=80, fg_color=CARD_ALT,
                      hover_color=ACCENT, command=self._pick_analyze_file).grid(
            row=0, column=1, padx=(8, 0))

        fields_row = ctk.CTkFrame(panel, fg_color="transparent")
        fields_row.pack(fill="x", padx=14, pady=4)
        fields_row.grid_columnconfigure(0, weight=1)
        self.analyze_fields = ctk.CTkEntry(
            fields_row, placeholder_text="Custom fields, comma separated (e.g. policy number, id number)")
        self.analyze_fields.grid(row=0, column=0, sticky="ew")
        self.analyze_fields.insert(0, self.settings.analyzer_fields)
        ctk.CTkLabel(panel, text="The model fills these keys; leave empty for type + summary only.",
                     text_color=TEXT_MUTED, font=ctk.CTkFont(size=11),
                     wraplength=700, justify="left").pack(anchor="w", padx=14)

        folder_row = ctk.CTkFrame(panel, fg_color="transparent")
        folder_row.pack(fill="x", padx=14, pady=4)
        folder_row.grid_columnconfigure(0, weight=1)
        self.analyze_folder = ctk.CTkEntry(
            folder_row, placeholder_text="Folder to analyse every document in (optional)")
        self.analyze_folder.grid(row=0, column=0, sticky="ew")
        ctk.CTkButton(folder_row, text="Browse", width=80, fg_color=CARD_ALT,
                      hover_color=ACCENT, command=self._pick_analyze_folder).grid(
            row=0, column=1, padx=(8, 0))

        btn_row = ctk.CTkFrame(panel, fg_color="transparent")
        btn_row.pack(fill="x", padx=14, pady=(4, 10))
        ctk.CTkButton(btn_row, text="Analyse document", width=140, fg_color=ACCENT,
                      hover_color=ACCENT_HOVER, command=self._run_analysis).pack(
            side="left")
        ctk.CTkButton(btn_row, text="Analyse folder", width=120, fg_color=CARD_ALT,
                      hover_color=ACCENT, command=self._run_folder_analysis).pack(
            side="left", padx=(8, 0))
        self.analyze_cancel = ctk.CTkButton(btn_row, text="Cancel", width=80,
                                            fg_color=CARD_ALT, hover_color=ACCENT,
                                            state="disabled",
                                            command=self._cancel_doc_work)
        self.analyze_cancel.pack(side="left", padx=(8, 0))
        self.batch_save = ctk.CTkButton(btn_row, text="Save batch JSON", width=120,
                                        fg_color=CARD_ALT, hover_color=ACCENT,
                                        state="disabled",
                                        command=self._save_batch_json)
        self.batch_save.pack(side="right")

        self.analyze_output = ctk.CTkTextbox(panel, height=320, wrap="word",
                                             font=ctk.CTkFont(size=12))
        self.analyze_output.pack(fill="both", expand=True, padx=14, pady=(0, 14))
        self.analyze_output.insert("0.0",
            "Pick a document and press Analyse. The read uses the same engine controls "
            "as invoice extraction (quality, pages, time budget from Settings).")
        self.analyze_output.configure(state="disabled")

    def _pick_analyze_file(self) -> None:
        path = filedialog.askopenfilename(
            title="Document to analyse",
            filetypes=[("Documents", "*.pdf *.png *.jpg *.jpeg *.bmp *.webp *.tif *.tiff"),
                       ("All files", "*.*")])
        if path:
            self.analyze_file.delete(0, "end")
            self.analyze_file.insert(0, path)

    def _run_analysis(self) -> None:
        source = self.analyze_file.get().strip()
        if not source or not Path(source).exists():
            self.doc_status.configure(text="pick an existing document first")
            return
        self.settings.analyzer_fields = self.analyze_fields.get().strip()
        self.settings.save()

        fields = analyzer.sanitize_field_names(self.settings.analyzer_fields)
        self._doc_cancel.clear()
        self.doc_status.configure(text="analysing...")

        def progress(done, total, message):
            self._doc_events.put(("doc_progress", f"{message} ({done}/{total})"))

        def work() -> None:
            try:
                result = analyzer.analyze_document(
                    source,
                    model_path=self.settings.model_path or None,
                    custom_fields=fields,
                    vision_mode=self.settings.vision_mode,
                    max_pages=self.settings.max_pages,
                    quality=self.settings.read_quality,
                    time_budget=(self.settings.time_budget_min * 60
                                 if self.settings.time_budget_min else None),
                    progress=progress,
                    cancel=self._doc_cancel)
                self._doc_events.put(("doc_analysis", result.to_dict()))
            except Exception as exc:  # noqa: BLE001
                self._doc_events.put(("doc_error", f"{type(exc).__name__}: {exc}"))

        threading.Thread(target=work, daemon=True).start()

    def _pick_analyze_folder(self) -> None:
        folder = filedialog.askdirectory(title="Folder to analyse")
        if folder:
            self.analyze_folder.delete(0, "end")
            self.analyze_folder.insert(0, folder)

    def _run_folder_analysis(self) -> None:
        folder = self.analyze_folder.get().strip()
        if not folder or not Path(folder).is_dir():
            self.doc_status.configure(text="pick a folder to analyse first")
            return
        fields = analyzer.sanitize_field_names(self.settings.analyzer_fields)
        docs = docsearch.expand_search_root(folder)
        if not docs:
            self.doc_status.configure(text="no supported documents in that folder")
            return
        self._doc_cancel.clear()
        self._batch_results = []
        self.analyze_cancel.configure(state="normal")
        self.batch_save.configure(state="disabled")
        self.doc_status.configure(text=f"analysing {len(docs)} document(s)...")

        def progress(done, total, message):
            self._doc_events.put(("doc_progress", f"{message} ({done}/{total})"))

        def work() -> None:
            done = 0
            for doc in docs:
                if self._doc_cancel.is_set():
                    break
                try:
                    result = analyzer.analyze_document(
                        doc,
                        model_path=self.settings.model_path or None,
                        custom_fields=fields,
                        vision_mode=self.settings.vision_mode,
                        max_pages=self.settings.max_pages,
                        quality=self.settings.read_quality,
                        time_budget=(self.settings.time_budget_min * 60
                                     if self.settings.time_budget_min else None),
                        progress=progress,
                        cancel=self._doc_cancel)
                    self._doc_events.put(("doc_batch_row",
                                          (Path(doc).name, result.to_dict())))
                except Exception as exc:  # noqa: BLE001
                    self._doc_events.put(("doc_batch_row", (Path(doc).name, {
                        "source": str(doc), "status": "error",
                        "document_type": "other", "summary": "",
                        "fields": {}, "extracted": {}, "quality": {},
                        "insights": [], "notes": f"{type(exc).__name__}: {exc}",
                        "elapsed_ms": 0})))
                done += 1
                self._doc_events.put(("doc_progress",
                                      f"document {done}/{len(docs)}"))
            self._doc_events.put(("doc_batch_done", done))

        threading.Thread(target=work, daemon=True).start()

    def _save_batch_json(self) -> None:
        if not self._batch_results:
            return
        target = filedialog.asksaveasfilename(
            title="Save batch analysis",
            defaultextension=".json",
            initialfile=f"zero_cloud_analyses_{datetime.now():%Y%m%d_%H%M%S}.json",
            filetypes=[("JSON", "*.json")])
        if not target:
            return
        try:
            Path(target).write_text(
                json.dumps({"analyses": self._batch_results}, indent=2),
                encoding="utf-8")
            self.doc_status.configure(text=f"saved {len(self._batch_results)} analysis(es)")
            self.log(f"batch analysis saved -> {target}")
        except OSError as exc:
            self.doc_status.configure(text=f"save failed: {exc}")

    def _show_analysis(self, data: dict) -> None:
        lines = [
            f"Status: {data.get('status', '?')}",
            f"Type:   {data.get('document_type', 'other')}",
            "",
            "Summary:",
            data.get("summary") or "(none)",
            "",
        ]
        fields = data.get("fields") or {}
        if fields:
            lines.append("Custom fields:")
            lines += [f"  {name}: {value}" for name, value in fields.items()]
            lines.append("")
        extracted = data.get("extracted") or {}
        if extracted:
            lines.append(f"Extracted fields ({data.get('document_type', 'doc')}):")
            lines += [f"  {name}: {value}" for name, value in extracted.items()]
            lines.append("")
        quality = data.get("quality") or {}
        if quality:
            lines.append("Quality:")
            for key in ("resolution", "skew_deg", "contrast", "text_layer_chars",
                        "page_count", "backend", "read_via"):
                if key in quality:
                    lines.append(f"  {key}: {quality[key]}")
            lines.append("")
        insights = data.get("insights") or []
        if insights:
            lines.append("Insights:")
            lines += [f"  - {item}" for item in insights]
            lines.append("")
        if data.get("notes"):
            lines.append(f"Notes: {data['notes']}")
        lines.append(f"Elapsed: {data.get('elapsed_ms', 0)} ms")

        self.analyze_output.configure(state="normal")
        self.analyze_output.delete("0.0", "end")
        self.analyze_output.insert("0.0", "\n".join(lines))
        self.analyze_output.configure(state="disabled")
        self.doc_status.configure(text=f"analysis {data.get('status', '?')}")
        self.log(f"document analysis: {data.get('document_type')} "
                 f"({data.get('elapsed_ms', 0)} ms)")

    def _flush_batch_output(self) -> None:
        """Render every batch result into the analyse box, one compact block each."""
        lines: list[str] = [f"Batch analysis - {len(self._batch_results)} document(s)",
                            "=" * 60, ""]
        for data in self._batch_results:
            name = Path(data.get("source", "?")).name
            lines.append(f"{name}  ->  {data.get('document_type', '?')} "
                         f"({data.get('status', '?')})")
            if data.get("summary"):
                lines.append(f"    {data['summary'][:300]}")
            extracted = data.get("extracted") or {}
            interesting = {k: v for k, v in extracted.items() if v}
            if interesting:
                preview = "; ".join(f"{k}: {v}" for k, v in
                                    list(interesting.items())[:4])
                lines.append(f"    {preview[:300]}")
            if data.get("notes"):
                lines.append(f"    note: {data['notes'][:160]}")
            lines.append("")
        self.analyze_output.configure(state="normal")
        self.analyze_output.delete("0.0", "end")
        self.analyze_output.insert("0.0", "\n".join(lines))
        self.analyze_output.configure(state="disabled")

    # -------------------------------------------------------------- search panel
    def _build_search_panel(self, holder) -> None:
        panel = ctk.CTkFrame(holder, fg_color=CARD_BG, corner_radius=12)
        self._doc_panels["search"] = panel
        panel.grid_columnconfigure(0, weight=1)
        panel.grid_rowconfigure(3, weight=1)

        query_row = ctk.CTkFrame(panel, fg_color="transparent")
        query_row.grid(row=0, column=0, sticky="ew", padx=14, pady=(14, 4))
        query_row.grid_columnconfigure(0, weight=1)
        self.search_query = ctk.CTkEntry(query_row, placeholder_text="Name to search for")
        self.search_query.grid(row=0, column=0, sticky="ew")
        self.search_scope = ctk.CTkOptionMenu(
            query_row, values=["Filename", "Content", "Records"], width=110,
            fg_color=ACCENT)
        self.search_scope.set("Filename")
        self.search_scope.grid(row=0, column=1, padx=(8, 0))

        root_row = ctk.CTkFrame(panel, fg_color="transparent")
        root_row.grid(row=1, column=0, sticky="ew", padx=14, pady=4)
        root_row.grid_columnconfigure(0, weight=1)
        self.search_root_entry = ctk.CTkEntry(
            root_row, placeholder_text="Folder to search (Filename/Content scopes)")
        self.search_root_entry.grid(row=0, column=0, sticky="ew")
        if self.settings.search_root:
            self.search_root_entry.insert(0, self.settings.search_root)
        ctk.CTkButton(root_row, text="Browse", width=80, fg_color=CARD_ALT,
                      hover_color=ACCENT, command=self._pick_search_root).grid(
            row=0, column=1, padx=(8, 0))

        btn_row = ctk.CTkFrame(panel, fg_color="transparent")
        btn_row.grid(row=2, column=0, sticky="ew", padx=14, pady=(4, 8))
        ctk.CTkButton(btn_row, text="Search", width=110, fg_color=ACCENT,
                      hover_color=ACCENT_HOVER, command=self._run_search).pack(side="left")
        self.search_cancel = ctk.CTkButton(btn_row, text="Cancel", width=90,
                                           fg_color=CARD_ALT, hover_color=ACCENT,
                                           state="disabled",
                                           command=self._cancel_doc_work)
        self.search_cancel.pack(side="left", padx=(8, 0))
        ctk.CTkButton(btn_row, text="Export CSV", width=100, fg_color=CARD_ALT,
                      hover_color=ACCENT, command=self._export_search_results).pack(
            side="right")

        self.search_tree = zc_ui.ttk.Treeview(
            panel, style="ZC.Treeview", show="headings", height=14,
            columns=("name", "where", "detail"))
        for key, label, width, anchor in (
                ("name", "Name", 240, "w"), ("where", "Location / match", 320, "w"),
                ("detail", "Detail", 380, "w")):
            self.search_tree.heading(key, text=label)
            self.search_tree.column(key, width=width, anchor=anchor)
        self.search_tree.grid(row=3, column=0, sticky="nsew", padx=(14, 0), pady=(0, 4))
        self.search_tree.tag_configure("vision", foreground=WARN_AMBER)
        self.search_tree.bind("<Double-1>", self._open_search_result)
        ctk.CTkLabel(panel, text="Double-click a result to open it. Vision-read matches "
                     "are marked amber - the transcription can be imperfect.",
                     text_color=TEXT_MUTED, font=ctk.CTkFont(size=11)).grid(
            row=4, column=0, sticky="w", padx=14, pady=(0, 12))

    def _pick_search_root(self) -> None:
        folder = filedialog.askdirectory(title="Folder to search")
        if folder:
            self.search_root_entry.delete(0, "end")
            self.search_root_entry.insert(0, folder)

    def _cancel_doc_work(self) -> None:
        self._doc_cancel.set()
        self.doc_status.configure(text="cancelling...")

    def _run_search(self) -> None:
        query = self.search_query.get().strip()
        scope = self.search_scope.get().lower()
        if not query:
            self.doc_status.configure(text="enter a name to search for")
            return
        root = self.search_root_entry.get().strip()
        if scope in ("filename", "content") and not root:
            self.doc_status.configure(text="choose a folder for this search scope")
            return
        self.settings.search_root = root
        self.settings.save()

        self._doc_cancel.clear()
        self.search_cancel.configure(state="normal")
        self.doc_status.configure(text="searching...")
        self._doc_events.put(("doc_search_clear", None))

        def progress(done, total, message):
            self._doc_events.put(("doc_progress", f"{message} ({done}/{total})"))

        def on_row(row):
            self._doc_events.put(("doc_search_row", row))

        def work() -> None:
            try:
                if scope == "records":
                    rows = docsearch.search_records(self.history, query)
                    for row in rows:
                        on_row({
                            "path": row.get("file") or row.get("source", ""),
                            "name": row.get("vendor") or Path(
                                row.get("file") or row.get("source", "?")).name,
                            "folder": row.get("file") or row.get("source", ""),
                            "match": "record",
                            "engine": row.get("status", ""),
                            "snippet": (row.get("invoice_number") or "") + " " +
                                       (row.get("notes") or ""),
                        })
                    self._doc_events.put(("doc_search_done", len(rows)))
                elif scope == "filename":
                    rows = docsearch.search_filenames(root, query)
                    for row in rows:
                        on_row(row)
                    self._doc_events.put(("doc_search_done", len(rows)))
                else:  # content
                    docs = docsearch.expand_search_root(root)
                    rows = docsearch.search_content(
                        docs, query,
                        model_path=self.settings.model_path or None,
                        quality="quick",
                        progress=progress,
                        on_result=on_row,
                        cancel=self._doc_cancel)
                    self._doc_events.put(("doc_search_done", len(rows)))
            except Exception as exc:  # noqa: BLE001
                self._doc_events.put(("doc_error", f"{type(exc).__name__}: {exc}"))

        threading.Thread(target=work, daemon=True).start()

    def _drain_doc_events(self) -> None:
        try:
            while True:
                kind, payload = self._doc_events.get_nowait()
                if kind == "doc_progress":
                    self.doc_status.configure(text=str(payload)[:160])
                elif kind == "doc_analysis":
                    self._show_analysis(payload)
                elif kind == "doc_batch_row":
                    name, data = payload
                    self._batch_results.append(data)
                    self.doc_status.configure(
                        text=f"analysed {len(self._batch_results)}: {name}")
                elif kind == "doc_batch_done":
                    self.analyze_cancel.configure(state="disabled")
                    if self._batch_results:
                        self.batch_save.configure(state="normal")
                        self._flush_batch_output()
                    self.doc_status.configure(
                        text=f"batch analysis done: {payload} document(s)")
                elif kind == "doc_search_clear":
                    self._search_rows = []
                    self._search_row_map = {}
                    for item in self.search_tree.get_children():
                        self.search_tree.delete(item)
                elif kind == "doc_search_row":
                    row = payload
                    self._search_rows.append(row)
                    tag = "vision" if row.get("engine") == "vision" else ()
                    iid = self.search_tree.insert(
                        "", "end", tags=(tag,) if tag else (),
                        values=(row.get("name", ""),
                                f"{row.get('folder', '')}  [{row.get('match', '')}]",
                                row.get("snippet", "")))
                    self._search_row_map[iid] = row
                elif kind == "doc_search_done":
                    self.search_cancel.configure(state="disabled")
                    self.doc_status.configure(text=f"{payload} result(s)")
                elif kind == "doc_error":
                    self.search_cancel.configure(state="disabled")
                    self.doc_status.configure(text=f"error: {payload}")
                    self.log(f"document tool error: {payload}")
        except queue.Empty:
            pass
        try:
            self.after(120, self._drain_doc_events)
        except Exception:  # noqa: BLE001 - window destroyed; stop rescheduling
            pass

    def _open_search_result(self, _event=None) -> None:
        selection = self.search_tree.selection()
        if not selection:
            return
        row = self._search_row_map.get(selection[0], {})
        target = row.get("path") or ""
        if target and Path(target).exists():
            try:
                os_startfile(target)
            except Exception as exc:  # noqa: BLE001
                self.log(f"could not open {target}: {exc}")

    def _export_search_results(self) -> None:
        rows = []
        for item in self.search_tree.get_children():
            values = self.search_tree.item(item, "values")
            rows.append({"name": values[0], "location": values[1],
                         "detail": values[2]})
        if not rows:
            self.doc_status.configure(text="no results to export")
            return
        import csv as _csv
        target = Path(self.settings.output_dir or ".")
        target.mkdir(parents=True, exist_ok=True)
        out = target / f"zero_cloud_search_{datetime.now():%Y%m%d_%H%M%S}.csv"
        with out.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = _csv.DictWriter(handle, fieldnames=["name", "location", "detail"])
            writer.writeheader()
            writer.writerows(rows)
        self.doc_status.configure(text=f"exported {len(rows)} row(s)")
        self.log(f"search results exported -> {out}")


def os_startfile(path: str) -> None:
    """os.startfile exists only on Windows; keep the call in one place."""
    import os
    os.startfile(str(path))                                   # noqa: S606


from zc_ui import (                                                # noqa: E402,F401
    APP_DIR, APP_NAME, CONFIG_FILE, CRASH_LOG, DND_AVAILABLE, HISTORY_FILE,
    app_base_dir, bundled_sample, engine_versions, fmt_money, install_crash_handler,
    issue_license, load_history, main, report_crash, run_selftest_cli, save_history,
    verify_license,
)

if __name__ == "__main__":
    sys.exit(main())
