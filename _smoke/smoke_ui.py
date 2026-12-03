"""Phase 0 smoke test for the Zero-Cloud suite.

Purpose: prove that the GUI widget surface the three products rely on actually works on
*this* machine, where Python 3.14 ships Tcl/Tk 9.0 (CustomTkinter 5.2.x is known to break
on Tk 9, see TomSchimansky/CustomTkinter#2636).

It exercises the real constructs used by app.py: sidebar navigation, dropzone card,
dark ttk.Treeview, CTkProgressBar (determinate AND indeterminate - the exact call that
broke on Tk 9), CTkTextbox log terminal, CTkScrollableFrame, CTkImage/PIL, appearance-mode
switching, responsive grid weights, and the worker-thread -> queue -> after() polling
pattern. Results are written as JSON; a non-zero exit code means a *fatal* check failed.

Usage:
    python smoke_ui.py            # interactive (hold window open, then close)
    python smoke_ui.py --auto     # run all checks, write report, exit
"""

from __future__ import annotations

import json
import os
import queue
import sys
import threading
import time
from tkinter import ttk

import customtkinter as ctk
from PIL import Image, ImageDraw

WINDOW_BG = "#1E1E2E"
CARD_BG = "#2A2A3C"
ACCENT = "#7952B3"
ACCENT_ALT = "#3B82F6"
FATAL = "fatal"
ADVISORY = "advisory"


def report_path() -> str:
    """Where to write the JSON report (works both from source and from a frozen exe)."""
    if getattr(sys, "frozen", False):
        base = os.path.dirname(os.path.abspath(sys.executable))
    else:
        base = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(base, "smoke_ui_report.json")


class SmokeApp(ctk.CTk):
    def __init__(self) -> None:
        super().__init__(fg_color=WINDOW_BG)
        self.checks: list[dict] = []
        self.fatal_failures = 0
        self.advisory_failures = 0
        self.virtual_event_hits = 0
        self._queue: queue.Queue = queue.Queue()
        self._pumped: list[str] = []
        self._worker_started = threading.Event()

        self.title("Zero-Cloud Suite - Phase 0 Smoke Test")
        self.geometry("1100x700")
        self.minsize(880, 560)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        self._build_sidebar()
        self._build_content()
        self.bind("<<ZCProbe>>", self._on_probe)

    # ---------------------------------------------------------------- widgets
    def _build_sidebar(self) -> None:
        self.sidebar = ctk.CTkFrame(self, width=200, corner_radius=0, fg_color=CARD_BG)
        self.sidebar.grid(row=0, column=0, sticky="nsw")
        self.sidebar.grid_rowconfigure(4, weight=1)

        self.brand = ctk.CTkLabel(
            self.sidebar, text="ZERO-CLOUD", text_color=ACCENT_ALT,
            font=ctk.CTkFont(size=16, weight="bold"),
        )
        self.brand.grid(row=0, column=0, padx=16, pady=(18, 14), sticky="w")

        self.nav_buttons = []
        for row, label in enumerate(
            ("Home / Dropzone", "Extraction History", "Settings / License"), start=1
        ):
            btn = ctk.CTkButton(
                self.sidebar, text=label, anchor="w", width=168, corner_radius=8,
                fg_color="transparent", hover_color=ACCENT,
                command=lambda name=label: self._log(f"nav -> {name}"),
            )
            btn.grid(row=row, column=0, padx=16, pady=4, sticky="ew")
            self.nav_buttons.append(btn)

        self.mode_switch = ctk.CTkSwitch(self.sidebar, text="Dark mode", command=self._toggle_mode)
        self.mode_switch.grid(row=5, column=0, padx=16, pady=14, sticky="w")
        self.mode_switch.select()

    def _build_content(self) -> None:
        content = ctk.CTkFrame(self, fg_color="transparent")
        content.grid(row=0, column=1, sticky="nsew", padx=16, pady=16)
        content.grid_columnconfigure(0, weight=1)
        content.grid_rowconfigure(3, weight=3)
        content.grid_rowconfigure(6, weight=2)
        self.content = content

        self.tabs = ctk.CTkTabview(content, fg_color=CARD_BG)
        self.tabs.grid(row=0, column=0, sticky="ew")
        for name in ("Queue", "History", "Settings"):
            self.tabs.add(name)
        self.tabs.set("Queue")
        self.seg = ctk.CTkSegmentedButton(self.tabs.tab("Queue"), values=["CSV", "Excel", "JSON"])
        self.seg.pack(padx=8, pady=8)
        self.seg.set("Excel")

        self.dropzone = ctk.CTkFrame(
            content, fg_color=CARD_BG, border_width=2, border_color=ACCENT, corner_radius=12
        )
        self.dropzone.grid(row=1, column=0, sticky="ew", pady=(12, 0))
        self.dropzone.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(self.dropzone, text="Drop invoices here", font=ctk.CTkFont(size=15)).grid(
            row=0, column=0, pady=(14, 6)
        )
        self.browse_btn = ctk.CTkButton(
            self.dropzone, text="Add Files", fg_color=ACCENT, hover_color="#5E3F8C",
            command=lambda: self._log("browse clicked"),
        )
        self.browse_btn.grid(row=1, column=0, pady=(0, 14))

        row = ctk.CTkFrame(content, fg_color="transparent")
        row.grid(row=2, column=0, sticky="ew", pady=(12, 0))
        row.grid_columnconfigure(0, weight=1)
        self.output_var = ctk.StringVar(value="C:/temp/out")
        self.output_entry = ctk.CTkEntry(row, placeholder_text="Output directory",
                                         textvariable=self.output_var)
        self.output_entry.grid(row=0, column=0, sticky="ew", padx=(0, 8))
        self.fmt_menu = ctk.CTkOptionMenu(row, values=["CSV", "Excel", "JSON"], fg_color=ACCENT)
        self.fmt_menu.grid(row=0, column=1, padx=8)
        self.date_combo = ctk.CTkComboBox(row, values=["dmy", "mdy", "ymd"])
        self.date_combo.grid(row=0, column=2)

        self.tree = ttk.Treeview(
            content, style="ZC.Treeview", columns=("file", "vendor", "total", "status"),
            show="headings", height=8,
        )
        for col, width in (("file", 260), ("vendor", 200), ("total", 110), ("status", 130)):
            self.tree.heading(col, text=col.title())
            self.tree.column(col, width=width, anchor="w")
        self.tree.grid(row=3, column=0, sticky="nsew", pady=(12, 0))

        row2 = ctk.CTkFrame(content, fg_color="transparent")
        row2.grid(row=4, column=0, sticky="ew", pady=(12, 0))
        row2.grid_columnconfigure(0, weight=1)
        self.progress = ctk.CTkProgressBar(row2, progress_color=ACCENT)
        self.progress.grid(row=0, column=0, sticky="ew", padx=(0, 10))
        self.progress.set(0)
        self.start_btn = ctk.CTkButton(row2, text="Start Batch", fg_color=ACCENT,
                                       command=self._start_worker)
        self.start_btn.grid(row=0, column=1)
        self.slider = ctk.CTkSlider(row2, from_=0, to=100, command=lambda v: None)
        self.slider.grid(row=0, column=2, padx=(10, 0))
        self.slider.set(40)

        self.scroll = ctk.CTkScrollableFrame(content, fg_color=CARD_BG, height=90)
        self.scroll.grid(row=5, column=0, sticky="ew", pady=(12, 0))
        self.scroll_labels = []
        for i in range(25):
            lbl = ctk.CTkLabel(self.scroll, text=f"queued invoice {i + 1:02d}.pdf")
            lbl.grid(row=i, column=0, sticky="w", padx=8)
            self.scroll_labels.append(lbl)

        img = Image.new("RGB", (160, 100), CARD_BG)
        ImageDraw.Draw(img).rectangle((10, 10, 150, 90), outline=ACCENT_ALT, width=3)
        self.preview = ctk.CTkImage(light_image=img, dark_image=img, size=(160, 100))
        self.preview_label = ctk.CTkLabel(content, text="", image=self.preview)
        self.preview_label.grid(row=6, column=0, sticky="w", pady=(10, 0))

        self.logbox = ctk.CTkTextbox(content, height=130)
        self.logbox.grid(row=7, column=0, sticky="nsew", pady=(10, 0))
        self.logbox.configure(state="disabled")

    # --------------------------------------------------------------- helpers
    def _log(self, message: str) -> None:
        try:
            self.logbox.configure(state="normal")
            self.logbox.insert("end", message + "\n")
            self.logbox.see("end")
            self.logbox.configure(state="disabled")
            self.update_idletasks()
        except Exception:  # noqa: BLE001 - logging must never break the run
            pass
        print(f"[smoke] {message}", flush=True)

    def _pump(self, iterations: int = 6, delay: float = 0.04) -> None:
        for _ in range(iterations):
            self.update()
            time.sleep(delay)

    def _on_probe(self, _event=None) -> None:
        self.virtual_event_hits += 1

    def _toggle_mode(self) -> None:
        ctk.set_appearance_mode("dark" if self.mode_switch.get() else "light")
        self._pump(2)

    def _check(self, name: str, severity: str, fn) -> None:
        try:
            fn()
            status, detail = "pass", ""
            self._log(f"[PASS] {name}")
        except Exception as exc:  # noqa: BLE001 - smoke test records everything
            status, detail = "fail", f"{type(exc).__name__}: {exc}"
            if severity == FATAL:
                self.fatal_failures += 1
            else:
                self.advisory_failures += 1
            self._log(f"[FAIL] {name} :: {detail}")
        self.checks.append({"name": name, "severity": severity, "status": status,
                            "detail": detail})

    # ------------------------------------------- worker thread -> queue pattern
    def _start_worker(self) -> None:
        def work() -> None:
            self._worker_started.set()
            for step in range(1, 11):
                time.sleep(0.02)
                self._queue.put(("progress", step / 10))
                self._queue.put(("log", f"worker step {step}/10"))
            self._queue.put(("done", 10))

        threading.Thread(target=work, daemon=True).start()
        self._poll_queue()

    def _poll_queue(self) -> None:
        try:
            while True:
                kind, payload = self._queue.get_nowait()
                if kind == "progress":
                    self.progress.set(float(payload))
                elif kind == "log":
                    self._log(str(payload))
                else:
                    self._pumped.append("done")
                    return
        except queue.Empty:
            pass
        self.after(50, self._poll_queue)

    def _check_worker(self) -> None:
        self._pumped.clear()
        self._start_worker()
        deadline = time.time() + 15
        while "done" not in self._pumped and time.time() < deadline:
            self.update()
            time.sleep(0.03)
        if "done" not in self._pumped:
            raise TimeoutError("worker never delivered its completion sentinel")
        if abs(self.progress.get() - 1.0) > 0.05:
            raise AssertionError(f"progress not applied from queue: {self.progress.get()}")

    # ------------------------------------------------------- concrete checks
    def _check_layout(self) -> None:
        self.geometry("980x640")
        self._pump(3)
        self.geometry("1240x760")
        self._pump(3)
        if self.content.winfo_width() <= self.sidebar.winfo_width():
            raise AssertionError("content area did not expand with the window")

    def _check_progress_set(self) -> None:
        self.progress.set(0.42)
        self._pump(2)
        if abs(self.progress.get() - 0.42) > 0.02:
            raise AssertionError(f"progress.get()={self.progress.get()}")

    def _check_progress_indeterminate(self) -> None:
        self.progress.configure(mode="indeterminate")
        self.progress.start()
        self._pump(6, 0.05)
        self.progress.stop()
        self.progress.configure(mode="determinate")
        self.progress.set(1.0)

    def _check_textbox(self) -> None:
        self.logbox.configure(state="normal")
        self.logbox.delete("1.0", "end")
        self.logbox.insert("end", "line one\nline two\n")
        self.logbox.see("end")
        self.logbox.configure(state="disabled")
        if "line two" not in self.logbox.get("1.0", "end"):
            raise AssertionError("textbox content missing")

    def _check_entry(self) -> None:
        self.output_var.set("D:/zero_cloud/exports")
        self._pump(2)
        if self.output_entry.get() != "D:/zero_cloud/exports":
            raise AssertionError(f"entry={self.output_entry.get()!r}")

    def _check_menus(self) -> None:
        self.fmt_menu.set("CSV")
        self.date_combo.set("mdy")
        self._pump(2)
        if (self.fmt_menu.get(), self.date_combo.get()) != ("CSV", "mdy"):
            raise AssertionError("option menu / combo box state mismatch")

    def _check_segmented(self) -> None:
        self.seg.set("JSON")
        self._pump(2)
        if self.seg.get() != "JSON":
            raise AssertionError(f"segmented={self.seg.get()!r}")

    def _check_scrollable(self) -> None:
        if len(self.scroll.winfo_children()) != 25:
            raise AssertionError("scrollable frame children missing")
        self.scroll._parent_canvas.yview_moveto(0.6)
        self._pump(3)

    def _check_modes(self) -> None:
        self.mode_switch.toggle()
        ctk.set_appearance_mode("light")
        self._pump(3)
        ctk.set_appearance_mode("dark")
        self._pump(3)
        self.mode_switch.select()

    def _check_tree(self) -> None:
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("ZC.Treeview", background=CARD_BG, fieldbackground=CARD_BG,
                        foreground="#E4E4EF", rowheight=26, borderwidth=0)
        style.configure("ZC.Treeview.Heading", background="#232336", foreground="#C9C9DC")
        style.map("ZC.Treeview", background=[("selected", ACCENT)])
        self.tree.configure(style="ZC.Treeview")
        self.tree.tag_configure("ok", foreground="#7ED7A0")
        self.tree.tag_configure("warn", foreground="#F0C674")
        for i in range(3):
            self.tree.insert("", "end", iid=f"row{i}",
                             values=(f"invoice_{i}.pdf", "ACME", "1,375.00", "OK"), tags=("ok",))
        self._pump(3)
        if len(self.tree.get_children()) != 3:
            raise AssertionError("treeview rows missing")
        if self.tree.item("row1", "values")[3] != "OK":
            raise AssertionError("treeview values mismatch")
        self.tree.delete("row2")

    def _check_image(self) -> None:
        img = Image.new("RGB", (240, 150), "#101018")
        ImageDraw.Draw(img).text((12, 12), "page 1", fill="#FFFFFF")
        # Upstream quirk (customtkinter 6.0.0): CTkImage.configure() re-validates after each
        # keyword, so passing light_image AND dark_image in the same call raises. Product 3's
        # preview panel must therefore either construct a new CTkImage or use split calls.
        self.preview = ctk.CTkImage(light_image=img, dark_image=img, size=(240, 150))
        self.preview_label.configure(image=self.preview)
        self._pump(3)
        if not self.preview_label.cget("image"):
            raise AssertionError("CTkImage not applied to label")
        zoomed = ctk.CTkImage(light_image=img.resize((480, 300)),
                              dark_image=img.resize((480, 300)), size=(480, 300))
        self.preview_label.configure(image=zoomed)
        self.preview = zoomed
        self._pump(3)
        if self.preview.cget("size") != (480, 300):
            raise AssertionError(f"zoom swap failed: {self.preview.cget('size')}")

    @staticmethod
    def _check_image_configure_quirk() -> str:
        """Document upstream behaviour: resizing must go through a new CTkImage."""
        small = Image.new("RGB", (10, 10), "#000000")
        bigger = Image.new("RGB", (20, 20), "#000000")
        image = ctk.CTkImage(light_image=small, dark_image=small, size=(10, 10))
        try:
            image.configure(light_image=bigger)  # validates against stale dark_image -> raises
        except ValueError as exc:
            return f"resize-via-configure rejected as expected ({exc})"
        return "upstream behaviour changed: configure() accepted a resized image"

    def _check_virtual_event(self) -> None:
        self.event_generate("<<ZCProbe>>", when="tail")
        self._pump(3)
        if self.virtual_event_hits < 1:
            raise AssertionError("bound virtual event handler never fired")

    def _check_dnd(self) -> None:
        import tkinterdnd2

        if not hasattr(tkinterdnd2, "TkinterDnD"):
            raise AssertionError("tkinterdnd2.TkinterDnD missing")
        return getattr(tkinterdnd2, "__version__", "unknown")

    # ---------------------------------------------------------------- runner
    def _check_list(self) -> list[tuple[str, str, object]]:
        return [
            ("window + responsive grid weights", FATAL, self._check_layout),
            ("CTkFont + CTkLabel", FATAL, lambda: self.brand.cget("text_color")),
            ("CTkButton.invoke() command path", FATAL, self.browse_btn.invoke),
            ("CTkProgressBar determinate set() [Tk9 regression]", FATAL, self._check_progress_set),
            ("CTkProgressBar indeterminate start()/stop()", FATAL,
             self._check_progress_indeterminate),
            ("CTkTextbox insert/state/scroll", FATAL, self._check_textbox),
            ("CTkEntry textvariable round-trip", FATAL, self._check_entry),
            ("CTkOptionMenu / CTkComboBox set+cget", FATAL, self._check_menus),
            ("CTkSegmentedButton set/get", ADVISORY, self._check_segmented),
            ("CTkTabview add/set", FATAL,
             lambda: (self.tabs.set("History"), self.tabs.set("Queue"))),
            ("CTkSlider set/get", ADVISORY, lambda: self.slider.set(70)),
            ("CTkScrollableFrame + 25 children + canvas scroll", FATAL, self._check_scrollable),
            ("CTkSwitch + appearance mode switch", FATAL, self._check_modes),
            ("ttk.Treeview dark styling + rows + tags", FATAL, self._check_tree),
            ("CTkImage from PIL image", FATAL, self._check_image),
            ("CTkImage resize-via-configure quirk (advisory)", ADVISORY,
             self._check_image_configure_quirk),
            ("worker thread -> queue -> after() polling", FATAL, self._check_worker),
            ("virtual event round-trip (Tk9 probe)", ADVISORY, self._check_virtual_event),
            ("tkinterdnd2 drag&drop import", ADVISORY, self._check_dnd),
        ]

    def run_auto(self) -> None:
        try:
            self._pump(3)
            self._log(f"env: python {sys.version.split()[0]} | "
                      f"tk {self.tk.call('info', 'patchlevel')} | ctk {ctk.__version__}")
            for name, severity, fn in self._check_list():
                self._check(name, severity, fn)
        except Exception as exc:  # noqa: BLE001 - harness must always produce a report
            self.fatal_failures += 1
            self.checks.append({"name": "harness", "severity": FATAL, "status": "fail",
                                "detail": f"{type(exc).__name__}: {exc}"})
            self._log(f"[FAIL] harness :: {type(exc).__name__}: {exc}")
        finally:
            self.finish()

    def finish(self) -> None:
        if getattr(self, "_finished", False):
            return
        self._finished = True
        tk_patch = ""
        try:
            tk_patch = str(self.tk.call("info", "patchlevel"))
        except Exception:  # noqa: BLE001 - best effort, window may already be gone
            pass
        report = {
            "python": sys.version.split()[0],
            "tk_patchlevel": tk_patch,
            "customtkinter": ctk.__version__,
            "frozen": bool(getattr(sys, "frozen", False)),
            "checks": self.checks,
            "fatal_failures": self.fatal_failures,
            "advisory_failures": self.advisory_failures,
            "ok": self.fatal_failures == 0 and bool(self.checks),
        }
        try:
            with open(report_path(), "w", encoding="utf-8") as fh:
                json.dump(report, fh, indent=2)
            print(f"[smoke] report -> {report_path()}", flush=True)
        except OSError as exc:
            print(f"[smoke] could not write report: {exc}", flush=True)
        print(json.dumps({k: report[k] for k in ("fatal_failures", "advisory_failures", "ok")}),
              flush=True)
        self.destroy()


def main() -> int:
    auto = "--auto" in sys.argv
    app = SmokeApp()
    app.after(250, app.run_auto)
    if auto:
        app.after(180000, app.finish)  # safety net: the harness can never hang
    else:
        app.protocol("WM_DELETE_WINDOW", app.finish)
    app.mainloop()
    try:
        with open(report_path(), encoding="utf-8") as fh:
            report = json.load(fh)
    except OSError as exc:
        print(f"no report written: {exc}")
        return 2
    return 0 if report.get("ok") else 2


if __name__ == "__main__":
    sys.exit(main())
