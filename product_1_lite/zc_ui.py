"""Shared CustomTkinter shell for every Zero-Cloud edition.

This module holds the UI, the settings store, the offline licence check, the crash
handler and the entry point. It is identical across products on purpose: the three
editions differ only in their *engine* (their own ``extractor.py``, resolved from this
same directory) and their identity, which the product supplies through :func:`configure`
before the app is constructed.

It used to be copy-pasted into all three ``app.py`` files - 97% identical - which is how
Pro Vision came to describe itself as "Standard Edition" and to ask for a ZC-STANDARD
licence key. One copy makes that class of bug impossible.
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import hmac
import io
import json
import os
import queue
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, ttk

import customtkinter as ctk

import extractor

#: Populated by :func:`configure` from the product's own manifest. The defaults exist so
#: that importing this module never explodes if something reads them early.
PRODUCT = "lite"
PRODUCT_TITLE = "Zero-Cloud"
PRODUCT_EDITION = ""
PRODUCT_EXE = "ZeroCloud"
PRODUCT_SPEC = ""
PRODUCT_ISS = ""
LICENCE_PREFIX = "ZC-LITE"
ENGINE_SUMMARY = ""
ENGINE_LIMITATION = ""
#: Pages this edition must build. Pro Vision adds the document preview, so a build
#: that launched the bare base class would be caught here instead of at a customer
#: desk. Set per product via configure().
EXPECTED_PAGES = ("history", "home", "settings")
APP_NAME = PRODUCT_TITLE
APP_VERSION = "1.0.0"
#: When True the app refuses to start without a valid ZC2 licence key bound to
#: this machine, this product and this exact version. Set per product via configure().
REQUIRE_LICENSE = False

_MANIFEST_KEYS = frozenset({
    "PRODUCT", "PRODUCT_TITLE", "PRODUCT_EDITION", "PRODUCT_EXE", "PRODUCT_SPEC",
    "PRODUCT_ISS", "LICENCE_PREFIX", "ENGINE_SUMMARY", "ENGINE_LIMITATION", "APP_VERSION",
    "SETTINGS_CLASS", "SUPPORTED_SUFFIXES", "DEFAULT_FORMATS", "FILE_DIALOG_TYPES",
    "SCAN_GLOBS", "EXPECTED_PAGES", "REQUIRE_LICENSE"})


def configure(**manifest):
    """Copy a product's identity manifest into this module.

    Called by the product's ``app.py`` before anything reads these names. Kept explicit
    rather than a wildcard import so it is obvious which names a product owns.
    """
    for key, value in manifest.items():
        if key not in _MANIFEST_KEYS:
            raise KeyError(f"unknown manifest key: {key}")
        globals()[key] = value
    globals()["APP_NAME"] = PRODUCT_TITLE
    _rebuild_paths()
    return APP_NAME


def _rebuild_paths() -> None:
    """Recompute the per-product paths after :func:`configure` changed PRODUCT."""
    global APP_DIR, CONFIG_FILE, HISTORY_FILE, CRASH_LOG
    APP_DIR = Path(os.environ.get("APPDATA") or Path.home()) / "ZeroCloudSuite" / PRODUCT
    CONFIG_FILE = APP_DIR / "config.json"
    HISTORY_FILE = APP_DIR / "history.json"
    CRASH_LOG = APP_DIR / "crash.log"


# Palette (dark-mode first).
WINDOW_BG = "#1E1E2E"
CARD_BG = "#2A2A3C"
CARD_ALT = "#232336"
ACCENT = "#7952B3"
ACCENT_HOVER = "#5E3F8C"
ACCENT_ALT = "#3B82F6"
TEXT_MAIN = "#E4E4EF"
TEXT_MUTED = "#A6A6C1"
OK_GREEN = "#7ED7A0"
WARN_AMBER = "#F0C674"
ERR_RED = "#F08A8A"

SUPPORTED_SUFFIXES = (".pdf",)
DEFAULT_FORMATS = ("csv", "xlsx", "json")
FILE_DIALOG_TYPES = [("PDF documents", "*.pdf"), ("All files", "*.*")]
SCAN_GLOBS = ("*.pdf",)
DATE_ORDERS = ("dmy", "mdy", "ymd")

APP_DIR = Path(os.environ.get("APPDATA") or Path.home()) / "ZeroCloudSuite" / PRODUCT
CONFIG_FILE = APP_DIR / "config.json"
HISTORY_FILE = APP_DIR / "history.json"
DEFAULT_OUTPUT_DIR = Path.home() / "Documents" / "ZeroCloudExports"

#: Offline license verification secret. Keys are self-issued (zero-cloud: no server).
LICENSE_SECRET = b"zero-cloud-suite-offline-2026"

DND_IMPORT_ERROR = ""
try:                                                    # pragma: no cover - env dependent
    from tkinterdnd2 import DND_FILES, TkinterDnD

    DND_AVAILABLE = True
except Exception as exc:                                # noqa: BLE001
    DND_FILES = "DND_Files"
    TkinterDnD = None
    DND_AVAILABLE = False
    DND_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"


# ------------------------------------------------------------------------- settings

@dataclass
class Settings:
    output_dir: str = field(default_factory=lambda: str(DEFAULT_OUTPUT_DIR))
    date_order: str = "dmy"
    formats: list[str] = field(default_factory=lambda: list(DEFAULT_FORMATS))
    appearance: str = "dark"
    license_key: str = ""
    last_input_dir: str = ""

    @classmethod
    def load(cls) -> "Settings":
        settings = cls()
        try:
            stored = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return settings
        for key, value in stored.items():
            if hasattr(settings, key):
                setattr(settings, key, value)
        settings.formats = [f for f in settings.formats if f in DEFAULT_FORMATS] or \
            list(DEFAULT_FORMATS)
        if settings.date_order not in DATE_ORDERS:
            settings.date_order = "dmy"
        return settings

    def save(self) -> bool:
        """Write the config. Returns False (and warns) rather than raising.

        A read-only %APPDATA% or a full disk must not raise out of a Tk callback - the
        preference is simply not persisted and the user is told why.
        """
        try:
            APP_DIR.mkdir(parents=True, exist_ok=True)
            CONFIG_FILE.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
            return True
        except OSError as exc:
            _warn_once(f"could not save settings: {exc}")
            return False

#: The Settings dataclass the app instantiates. Standard and Pro Vision swap in a subclass
#: carrying their own fields (model_path, read_quality, max_pages); because Settings.load
#: copies keys via hasattr, those extra fields load from config.json and persist without
#: the shared store knowing anything about them.
SETTINGS_CLASS = Settings


def verify_license(key: str, product: str = PRODUCT) -> tuple[bool, str]:
    """Validate an offline licence key of the form ``ZC-<PRODUCT>-<YYYYMMDD>-<sig>``.

    The Lite edition is free, so this is informational: it reports whether a supplied key
    is genuine without ever contacting a server.
    """
    raw = (key or "").strip().upper()
    if not raw:
        return False, f"No licence key entered (the {PRODUCT_EDITION} edition does not require one)."
    parts = raw.split("-")
    if len(parts) != 4 or parts[0] != "ZC":
        return False, "Malformed key: expected ZC-<PRODUCT>-<YYYYMMDD>-<SIGNATURE>."
    _, key_product, expiry, signature = parts
    if len(expiry) == 8 and expiry.isdigit() and expiry < datetime.now().strftime("%Y%m%d"):
        return False, f"Key expired on {expiry[:4]}-{expiry[4:6]}-{expiry[6:]}."
    expected = hmac.new(LICENSE_SECRET, f"{key_product}|{expiry}".encode(),
                        hashlib.sha256).hexdigest()[:10].upper()
    if not hmac.compare_digest(expected, signature):
        return False, "Signature mismatch: this key was not issued by Zero-Cloud."
    if key_product != product.upper():
        return True, f"Valid key, but issued for the {key_product.title()} edition."
    return True, "Licence verified offline - thanks for supporting local-first software."


def issue_license(product: str, expiry: str) -> str:
    """Mint a key for ``product``/``expiry`` (used by tests and support)."""
    signature = hmac.new(LICENSE_SECRET, f"{product.upper()}|{expiry}".encode(),
                         hashlib.sha256).hexdigest()[:10].upper()
    return f"ZC-{product.upper()}-{expiry}-{signature}"


# ------------------------------------------------------------ licence v2 (ZC2-)
#
# Keys are bound to product + exact version + machine fingerprint + expiry. The
# canonical implementation lives in tools/licence_core.py (Pryonx generator); this
# copy must stay self-contained because zc_ui ships inside every product. Parity is
# proven by shared test vectors in the product test suites.

_LICENCE_PARTS = (
    b"\x9f\x3c\x71\xa2\x55\x0e\xd8\x44\x6b\x19\xf0\x82",
    b"\x4d\x77\x2e\xb9\x31\xc6\x05\x9a\xd2\x88\x1f\x63",
    b"\xd1\x05\xac\x40\x7e\xf6\x23\xcb\x56\x90\x4a\x7d",
)
_LICENCE_KEY_PREFIX = "ZC2"
_LICENCE_LIFETIME = "LIFETIME"
_LICENCE_MCH_LEN = 12
_LICENCE_SIG_LEN = 20
_LICENCE_PRODUCTS = ("LITE", "STANDARD", "PRO")


def _licence_secret() -> bytes:
    out = bytearray(_LICENCE_PARTS[0])
    for part in _LICENCE_PARTS[1:]:
        for i, b in enumerate(part):
            out[i] ^= b
    return bytes(out)


def machine_guid() -> str:
    """Raw machine identifier: Windows MachineGuid, else a MAC/hostname fallback."""
    try:
        import winreg  # noqa: PLC0415 - Windows-only, guarded
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"SOFTWARE\Microsoft\Cryptography") as key:
            value, _ = winreg.QueryValueEx(key, "MachineGuid")
            if value:
                return str(value)
    except Exception:  # noqa: BLE001 - non-Windows or restricted registry
        pass
    import platform
    import uuid
    return f"{uuid.getnode():x}|{platform.node()}|{platform.machine()}"


def machine_fingerprint() -> str:
    """12-hex machine ID shown on the licence dialog and embedded in keys."""
    digest = hashlib.sha256(f"ZC-MCH|{machine_guid()}".encode()).hexdigest()
    return digest[:_LICENCE_MCH_LEN].upper()


def format_machine_id(code: str) -> str:
    return "-".join(code[i:i + 4] for i in range(0, _LICENCE_MCH_LEN, 4))


def _licence_signature(product: str, version: str, mch: str, expiry: str) -> str:
    payload = f"{product}|{version}|{mch}|{expiry}".encode()
    return hmac.new(_licence_secret(), payload,
                    hashlib.sha256).hexdigest()[:_LICENCE_SIG_LEN].upper()


def _parse_licence_key(key: str):
    import re
    parts = (key or "").strip().upper().split("-")
    if len(parts) != 6 or parts[0] != _LICENCE_KEY_PREFIX:
        return None
    _, product, version, mch, expiry, sig = parts
    if product not in _LICENCE_PRODUCTS:
        return None
    if not re.fullmatch(r"[0-9A-F]{%d}" % _LICENCE_MCH_LEN, mch):
        return None
    if expiry != _LICENCE_LIFETIME and not re.fullmatch(r"\d{8}", expiry):
        return None
    if not re.fullmatch(r"[0-9A-F]{%d}" % _LICENCE_SIG_LEN, sig):
        return None
    return product, version, mch, expiry, sig


def verify_license_v2(key: str) -> tuple[bool, str]:
    """Strict ZC2 verification against this product's PRODUCT/APP_VERSION/machine."""
    parsed = _parse_licence_key(key)
    if parsed is None:
        return False, ("Malformed key: expected "
                       "ZC2-<PRODUCT>-<VERSION>-<MACHINE>-<EXPIRY>-<SIGNATURE>.")
    key_product, key_version, mch, expiry, sig = parsed
    product = PRODUCT.upper()
    if key_product != product:
        return False, (f"Key was issued for the {key_product.title()} edition, "
                       f"not {product.title()}.")
    if key_version != APP_VERSION:
        return False, (f"Key was issued for version {key_version}; this product "
                       f"is {APP_VERSION}. Request a new key from Pryonx.")
    if machine_fingerprint() != mch:
        return False, ("Key is bound to a different machine. Send your current "
                       "Machine ID to Pryonx for a new key.")
    if expiry != _LICENCE_LIFETIME:
        today = datetime.now().strftime("%Y%m%d")
        if today > expiry:
            return False, f"Key expired on {expiry[:4]}-{expiry[4:6]}-{expiry[6:]}."
    expected = _licence_signature(key_product, key_version, mch, expiry)
    if not hmac.compare_digest(expected, sig):
        return False, "Signature mismatch: this key was not issued by Pryonx."
    return True, "Licence verified offline."


def licence_gate() -> bool:
    """Block startup until a valid licence is activated. Returns True to proceed.

    Only consulted by main() for GUI launches - --selftest/--launch-check exit
    earlier so the build pipeline never needs a key.
    """
    if not REQUIRE_LICENSE:
        return True
    settings = SETTINGS_CLASS.load()
    if settings.license_key:
        valid, message = verify_license_v2(settings.license_key)
        if valid:
            return True
    machine = machine_fingerprint()

    import tkinter as tk
    dialog = tk.Tk()
    dialog.title(f"{APP_NAME} - Licence required")
    dialog.configure(bg=WINDOW_BG)
    dialog.resizable(False, False)
    dialog.attributes("-topmost", True)

    tk.Label(dialog, text=f"{APP_NAME} {APP_VERSION}", bg=WINDOW_BG, fg=TEXT_MAIN,
             font=("Segoe UI", 13, "bold")).pack(anchor="w", padx=18, pady=(16, 4))
    tk.Label(dialog,
             text="This product needs a licence key before it can run.",
             bg=WINDOW_BG, fg=TEXT_MUTED).pack(anchor="w", padx=18)
    tk.Label(dialog,
             text="Send this Machine ID and Product Version to the Pryonx team "
                  "- info@pryonx.in - and they will reply with your key.",
             bg=WINDOW_BG, fg=TEXT_MUTED, wraplength=430,
             justify="left").pack(anchor="w", padx=18, pady=(8, 0))

    tk.Label(dialog, text="Machine ID", bg=WINDOW_BG, fg=TEXT_MUTED,
             font=("Segoe UI", 10)).pack(anchor="w", padx=18, pady=(12, 2))
    code_var = tk.StringVar(value=format_machine_id(machine))
    code_entry = tk.Entry(dialog, textvariable=code_var, state="readonly",
                          bg=CARD_BG, fg=TEXT_MAIN, relief="flat",
                          font=("Consolas", 12), justify="center")
    code_entry.pack(fill="x", padx=18, ipady=4)

    def _copy() -> None:
        dialog.clipboard_clear()
        dialog.clipboard_append(machine)
        copy_btn.configure(text="Copied!")
        dialog.after(1500, lambda: copy_btn.configure(text="Copy"))

    copy_btn = tk.Button(dialog, text="Copy", command=_copy, bg=CARD_ALT,
                         fg=TEXT_MAIN, relief="flat", cursor="hand2")
    copy_btn.pack(pady=(4, 0))

    tk.Label(dialog, text="Licence key", bg=WINDOW_BG, fg=TEXT_MUTED,
             font=("Segoe UI", 10)).pack(anchor="w", padx=18, pady=(12, 2))
    key_var = tk.StringVar()
    key_entry = tk.Entry(dialog, textvariable=key_var, bg=CARD_BG, fg=TEXT_MAIN,
                         insertbackground=TEXT_MAIN, relief="flat",
                         font=("Consolas", 10))
    key_entry.pack(fill="x", padx=18, ipady=4)
    key_entry.focus_set()

    status_var = tk.StringVar()
    tk.Label(dialog, textvariable=status_var, bg=WINDOW_BG, fg=WARN_AMBER,
             wraplength=430, justify="left").pack(anchor="w", padx=18, pady=(6, 0))

    buttons = tk.Frame(dialog, bg=WINDOW_BG)
    buttons.pack(fill="x", padx=18, pady=14)
    activated = {"ok": False}

    def _activate() -> None:
        valid, message = verify_license_v2(key_var.get())
        if valid:
            settings.license_key = key_var.get().strip()
            settings.save()
            activated["ok"] = True
            dialog.destroy()
        else:
            status_var.set(message)

    tk.Button(buttons, text="Activate", command=_activate, bg=ACCENT,
              fg="white", relief="flat", padx=18, pady=6,
              cursor="hand2").pack(side="left")
    tk.Button(buttons, text="Exit", command=dialog.destroy, bg=CARD_ALT,
              fg=TEXT_MAIN, relief="flat", padx=18, pady=6,
              cursor="hand2").pack(side="left", padx=(8, 0))

    dialog.bind("<Return>", lambda _e: _activate())
    dialog.protocol("WM_DELETE_WINDOW", dialog.destroy)
    dialog.mainloop()
    return activated["ok"]


def app_base_dir() -> Path:
    """Directory holding bundled extras: next to the exe when frozen, else this file."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def _icon_path() -> Path | None:
    """Return the path to the window/taskbar icon (.ico).

    When frozen, the .ico was bundled under 'assets/' by the spec and lives next to the
    executable. In source mode it lives at SUITE_ROOT/assets/zero_cloud.ico.
    """
    base = app_base_dir()
    for candidate in (base / "assets" / "zero_cloud.ico",
                      base.parent / "assets" / "zero_cloud.ico"):
        if candidate.is_file():
            return candidate
    return None


def _splash_path() -> Path | None:
    """Return the path to the launch splash image (PNG with PX logo)."""
    base = app_base_dir()
    for candidate in (base / "assets" / "zero_cloud-splash.png",
                      base.parent / "assets" / "zero_cloud-splash.png"):
        if candidate.is_file():
            return candidate
    return None


def show_splash(duration_ms: int = 1500) -> None:
    """Display the PX-branded splash briefly before the main window appears.

    A borderless Toplevel centred on the screen. If the splash asset is missing or
    anything goes wrong (e.g. no display), fail silently so the main app still starts.
    """
    try:
        from PIL import Image, ImageTk
        import tkinter as tk
    except Exception:
        return
    splash_img_path = _splash_path()
    if not splash_img_path:
        return
    try:
        img = Image.open(splash_img_path)
        w, h = img.size
        splash = tk.Toplevel()
        splash.overrideredirect(True)
        splash.attributes("-topmost", True)
        # Centre on the primary monitor.
        sw = splash.winfo_screenwidth()
        sh = splash.winfo_screenheight()
        x, y = (sw - w) // 2, (sh - h) // 2
        splash.geometry(f"{w}x{h}+{x}+{y}")
        photo = ImageTk.PhotoImage(img)
        label = tk.Label(splash, image=photo, bd=0)
        label.pack()
        splash.update_idletasks()
        splash.after(duration_ms, splash.destroy)
        # Keep a reference so the image isn't GC'd.
        splash._photo = photo
        splash.wait_window()
    except Exception:
        pass


def bundled_sample() -> Path | None:
    candidates = []
    if hasattr(sys, "_MEIPASS"):
        candidates.append(Path(sys._MEIPASS) / "samples" / "acme_digital.pdf")
    base = app_base_dir()
    candidates += [
        base / "samples" / "acme_digital.pdf",
        base.parent / "samples" / "acme_digital.pdf",
    ]
    return next((path for path in candidates if path.exists()), None)


def load_history() -> list[dict]:
    try:
        data = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (OSError, ValueError):
        return []



#: When True, user-facing message boxes are suppressed; the log line and the crash file are
#: still written, so no diagnostic information is lost.
#:
#: This exists because a *modal* dialog blocks its thread until a human clicks OK. In a
#: non-interactive run (CI, or an automated test) that means one test which intentionally
#: drives a failure path turns into a permanently hung suite - and the dialog can go
#: unnoticed behind other windows. Several tests deliberately trigger "could not save" and
#: crash-reporting paths, so the test modules set this in setUpModule.
#:
#: Product code must never set this: a real user needs to see these warnings.
SILENT_DIALOGS = False


_warned: set[str] = set()


def _warn_once(message: str) -> None:
    """Surface a persistence problem to the user, without spamming every call site.

    A customer whose disk is full should be told once, clearly, instead of seeing a
    dialog per autosave - or, worse, seeing nothing at all.
    """
    if message in _warned:
        return
    _warned.add(message)
    try:
        from tkinter import messagebox

        if sys.stdout is not None:                # console builds can see the detail
            print(f"[warn] {message}", flush=True)
        if _gui_root is not None and not SILENT_DIALOGS:
            messagebox.showwarning("Zero-Cloud", message)
    except Exception:  # noqa: BLE001 - never let the warning itself raise
        pass

def save_history(rows: list[dict]) -> bool:
    """Persist the history. Returns False (and warns) instead of raising.

    A read-only %APPDATA% or a full disk must not raise out of a Tk callback: losing the
    history is survivable, a dialog-less exception the user never sees is not.
    """
    try:
        APP_DIR.mkdir(parents=True, exist_ok=True)
        HISTORY_FILE.write_text(json.dumps(rows[-500:], indent=2), encoding="utf-8")
        return True
    except OSError as exc:
        _warn_once(f"could not save history: {exc}")
        return False


def fmt_money(value, currency: str = "") -> str:
    if value is None:
        return ""
    text = f"{value:,.2f}"
    return f"{currency} {text}".strip() if currency else text


def engine_versions() -> dict[str, str]:
    from importlib import metadata

    versions: dict[str, str] = {}
    for name in ("pdfplumber", "pdfminer.six", "pypdfium2", "openpyxl", "customtkinter",
                 "tkinterdnd2", "pyinstaller"):
        try:
            versions[name] = metadata.version(name)
        except Exception:  # noqa: BLE001 - informational only
            versions[name] = "n/a"
    return versions


# ------------------------------------------------------------------------ main app

class ZeroCloudLiteApp(ctk.CTk):
    """Main application window."""

    def __init__(self, settings: Settings | None = None) -> None:
        super().__init__(fg_color=WINDOW_BG)
        self.settings = settings or SETTINGS_CLASS.load()
        ctk.set_appearance_mode(self.settings.appearance)

        icon = _icon_path()
        if icon:
            try:
                self.iconbitmap(str(icon))
            except Exception:  # pragma: no cover - platform-dependent
                pass

        self.title(f"{APP_NAME} {APP_VERSION} - local invoice extraction")
        self.geometry("1240x780")
        self.minsize(1010, 640)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        self.files: list[Path] = []
        self.records: dict[str, extractor.InvoiceRecord] = {}
        self.history: list[dict] = load_history()
        self.events: queue.Queue = queue.Queue()
        self.cancel_event = threading.Event()
        self.worker: threading.Thread | None = None
        self.dnd_ready = False
        self.last_export: dict[str, str] = {}
        self.current_page = "home"

        self._configure_tree_style()
        self._build_sidebar()
        self.pages: dict[str, ctk.CTkFrame] = {}
        self._build_home_page()
        # Drag & drop must be enabled before the settings page is built: that page renders
        # `self.dnd_ready` as a status line, so it has to read the final value.
        self._enable_drag_and_drop()
        if self.SHOW_PREVIEW:
            self._build_preview_page()
        self._build_history_page()
        self._build_settings_page()
        self._build_extra_pages()
        self.show_page("home")
        self._refresh_queue_table()
        self._refresh_history_table()
        self.after(90, self._drain_events)
        self.log(f"{APP_NAME} {APP_VERSION} ready - zero-cloud mode, no network calls")

    # ------------------------------------------------------------- shell / chrome
    def _configure_tree_style(self) -> None:
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except Exception:  # noqa: BLE001 - theme availability varies by Tk build
            pass
        style.configure("ZC.Treeview", background=CARD_ALT, fieldbackground=CARD_ALT,
                        foreground=TEXT_MAIN, rowheight=26, borderwidth=0)
        style.configure("ZC.Treeview.Heading", background=CARD_BG, foreground=TEXT_MUTED,
                        relief="flat", padding=(6, 4))
        style.map("ZC.Treeview", background=[("selected", ACCENT)],
                  foreground=[("selected", "#FFFFFF")])

    def _build_sidebar(self) -> None:
        sidebar = ctk.CTkFrame(self, width=212, corner_radius=0, fg_color=CARD_BG)
        sidebar.grid(row=0, column=0, sticky="nsw")
        sidebar.grid_rowconfigure(5, weight=1)
        self.sidebar = sidebar

        ctk.CTkLabel(sidebar, text="ZERO-CLOUD", font=ctk.CTkFont(size=17, weight="bold"),
                     text_color=ACCENT_ALT).grid(row=0, column=0, padx=18, pady=(20, 2),
                                                 sticky="w")
        ctk.CTkLabel(sidebar, text=f"{PRODUCT_EDITION} v{APP_VERSION}",
                     font=ctk.CTkFont(size=11),
                     text_color=TEXT_MUTED).grid(row=1, column=0, padx=18, pady=(0, 16),
                                                 sticky="w")

        self.nav_buttons: dict[str, ctk.CTkButton] = {}
        # Lite and Standard read PDFs only, so they get no preview page; Pro Vision
        # sets SHOW_PREVIEW and gains one that renders the queued document.
        nav_items = [("home", "Home / Dropzone")]
        if self.SHOW_PREVIEW:
            nav_items.append(("preview", "Document Preview"))
        nav_items += self._extra_nav_items()
        nav_items += [("history", "Extraction History"), ("settings", "Settings / License")]
        for row, (key, label) in enumerate(nav_items, start=2):
            button = ctk.CTkButton(sidebar, text=label, anchor="w", width=176, corner_radius=8,
                                   fg_color="transparent", hover_color=ACCENT,
                                   text_color=TEXT_MAIN,
                                   command=lambda name=key: self.show_page(name))
            button.grid(row=row, column=0, padx=18, pady=4, sticky="ew")
            self.nav_buttons[key] = button

        self.sidebar_status = ctk.CTkLabel(sidebar, text="Engine idle", font=ctk.CTkFont(size=11),
                                           text_color=TEXT_MUTED, wraplength=172, justify="left")
        self.sidebar_status.grid(row=6, column=0, padx=18, pady=(10, 18), sticky="sw")

    def show_page(self, name: str) -> None:
        for key, page in self.pages.items():
            if key == name:
                page.grid(row=0, column=1, sticky="nsew", padx=18, pady=18)
                self.nav_buttons[key].configure(fg_color=ACCENT)
            else:
                page.grid_remove()
                self.nav_buttons[key].configure(fg_color="transparent")
        self.current_page = name
        if name == "preview" and self.SHOW_PREVIEW:
            # Load the selection each time so the preview follows what the user picked.
            self._preview_load(self._preview_selected_source())

    # -------------------------------------------------------------- drag & drop
    def _enable_drag_and_drop(self) -> None:
        if not DND_AVAILABLE:
            self.drop_hint.configure(
                text="Drag & drop unavailable here - use Add Files / Add Folder")
            return
        try:
            TkinterDnD.require(self)          # documented CustomTkinter integration path
            for widget in (self.dropzone, self.drop_title, self.queue_tree):
                widget.drop_target_register(DND_FILES)
                widget.dnd_bind("<<Drop>>", self._on_drop)
            self.dnd_ready = True
            self.drop_hint.configure(text="Drag PDF invoices here, or use the buttons below")
        except Exception as exc:  # noqa: BLE001 - DnD support must never break the app
            self.dnd_ready = False
            self.drop_hint.configure(text=f"Drag & drop unavailable: {exc}")

    def _on_drop(self, event) -> None:
        try:
            paths = list(self.tk.splitlist(event.data))
        except Exception:  # noqa: BLE001
            paths = [str(getattr(event, "data", ""))]
        self.add_paths(paths)

    # --------------------------------------------------------- thread-safe plumbing
    def log(self, message: str) -> None:
        """Queue a log line; safe to call from worker threads."""
        self.sidebar_status.configure(text=message[:120])
        self.events.put(("log", f"{datetime.now():%H:%M:%S}  {message}"))

    def _drain_events(self) -> None:
        try:
            while True:
                kind, payload = self.events.get_nowait()
                if kind == "log":
                    self._append_log(payload)
                elif kind == "row":
                    self._apply_record(payload)
                elif kind == "progress":
                    done, total = payload
                    self.progress.set(done / total if total else 0)
                    self.progress_label.configure(text=f"{done} / {total}")
                elif kind == "batch_done":
                    self._on_batch_finished(payload)
        except queue.Empty:
            pass
        try:
            self.after(90, self._drain_events)
        except Exception:  # noqa: BLE001 - window destroyed; stop rescheduling
            pass

    def _append_log(self, line: str) -> None:
        self.log_box.configure(state="normal")
        self.log_box.insert("end", line + "\n")
        self.log_box.see("end")
        self.log_box.configure(state="disabled")

    # ------------------------------------------------------------------ home page
    def _build_home_page(self) -> None:
        page = ctk.CTkFrame(self, fg_color="transparent")
        page.grid_columnconfigure(0, weight=1)
        page.grid_rowconfigure(3, weight=3)
        page.grid_rowconfigure(6, weight=2)
        self.pages["home"] = page

        dropzone = ctk.CTkFrame(page, fg_color=CARD_BG, corner_radius=14, border_width=2,
                                border_color=ACCENT, height=132)
        dropzone.grid(row=0, column=0, sticky="ew")
        dropzone.grid_columnconfigure(0, weight=1)
        dropzone.grid_propagate(False)
        self.dropzone = dropzone

        self.drop_title = ctk.CTkLabel(dropzone, text="Drop invoices here",
                                       font=ctk.CTkFont(size=18, weight="bold"))
        self.drop_title.grid(row=0, column=0, pady=(16, 2))
        self.drop_hint = ctk.CTkLabel(dropzone, text="PDF invoices with a text layer",
                                      font=ctk.CTkFont(size=11), text_color=TEXT_MUTED)
        self.drop_hint.grid(row=1, column=0)
        buttons = ctk.CTkFrame(dropzone, fg_color="transparent")
        buttons.grid(row=2, column=0, pady=(10, 14))
        ctk.CTkButton(buttons, text="Add Files", fg_color=ACCENT, hover_color=ACCENT_HOVER,
                      command=self.browse_files).grid(row=0, column=0, padx=4)
        ctk.CTkButton(buttons, text="Add Folder", fg_color=CARD_ALT, hover_color=ACCENT,
                      command=self.browse_folder).grid(row=0, column=1, padx=4)
        ctk.CTkButton(buttons, text="Clear Queue", fg_color=CARD_ALT, hover_color=ACCENT,
                      command=self.clear_queue).grid(row=0, column=2, padx=4)

        options = ctk.CTkFrame(page, fg_color=CARD_BG, corner_radius=12)
        options.grid(row=1, column=0, sticky="ew", pady=(12, 0))
        options.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(options, text="Output", text_color=TEXT_MUTED).grid(
            row=0, column=0, padx=(14, 8), pady=12)
        self.output_entry = ctk.CTkEntry(options, placeholder_text="Choose an export folder")
        self.output_entry.grid(row=0, column=1, sticky="ew", pady=12)
        self.output_entry.insert(0, self.settings.output_dir)
        ctk.CTkButton(options, text="Browse", width=80, fg_color=CARD_ALT, hover_color=ACCENT,
                      command=self.browse_output).grid(row=0, column=2, padx=8)

        self.format_vars: dict[str, ctk.StringVar] = {}
        for column, (fmt, label) in enumerate((("csv", "CSV"), ("xlsx", "Excel"),
                                               ("json", "JSON")), start=3):
            var = ctk.StringVar(value="on" if fmt in self.settings.formats else "off")
            ctk.CTkCheckBox(options, text=label, variable=var, onvalue="on", offvalue="off",
                            width=68, command=self._on_formats_changed).grid(
                row=0, column=column, padx=2)
            self.format_vars[fmt] = var

        ctk.CTkLabel(options, text="Dates", text_color=TEXT_MUTED).grid(
            row=0, column=6, padx=(12, 6))
        self.date_menu = ctk.CTkOptionMenu(options, values=list(DATE_ORDERS), width=92,
                                           fg_color=ACCENT, command=self._on_date_order_changed)
        self.date_menu.set(self.settings.date_order)
        self.date_menu.grid(row=0, column=7, padx=(0, 14))

        head = ctk.CTkFrame(page, fg_color="transparent")
        head.grid(row=2, column=0, sticky="ew", pady=(14, 4))
        head.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(head, text="Extraction queue",
                     font=ctk.CTkFont(size=13, weight="bold")).grid(row=0, column=0, sticky="w")
        self.queue_summary = ctk.CTkLabel(head, text="0 files", text_color=TEXT_MUTED)
        self.queue_summary.grid(row=0, column=1, sticky="e")

        columns = [key for key, _label, _w, _a in self._queue_columns()]
        self.queue_tree = ttk.Treeview(
            page, style="ZC.Treeview", height=8, show="headings", columns=tuple(columns))
        for key, label, width, anchor in self._queue_columns():
            self.queue_tree.heading(key, text=label)
            self.queue_tree.column(key, width=width, anchor=anchor)
        self.queue_tree.tag_configure("ok", foreground=OK_GREEN)
        self.queue_tree.tag_configure("partial", foreground=WARN_AMBER)
        self.queue_tree.tag_configure("scanned", foreground=ACCENT_ALT)
        self.queue_tree.tag_configure("error", foreground=ERR_RED)
        self.queue_tree.grid(row=3, column=0, sticky="nsew")
        self.queue_tree.bind("<Double-1>", self._on_queue_double_click)

        actions = ctk.CTkFrame(page, fg_color="transparent")
        actions.grid(row=4, column=0, sticky="ew", pady=(12, 0))
        actions.grid_columnconfigure(0, weight=1)
        self.progress = ctk.CTkProgressBar(actions, progress_color=ACCENT)
        self.progress.grid(row=0, column=0, sticky="ew", padx=(0, 10))
        self.progress.set(0)
        self.progress_label = ctk.CTkLabel(actions, text="0 / 0", text_color=TEXT_MUTED, width=72)
        self.progress_label.grid(row=0, column=1)
        self.start_button = ctk.CTkButton(actions, text="Start Batch", width=130,
                                          fg_color=ACCENT, hover_color=ACCENT_HOVER,
                                          command=self.start_batch)
        self.start_button.grid(row=0, column=2, padx=(10, 0))
        self.cancel_button = ctk.CTkButton(actions, text="Cancel", width=90, state="disabled",
                                           fg_color=CARD_ALT, hover_color=ACCENT,
                                           command=self.cancel_batch)
        self.cancel_button.grid(row=0, column=3, padx=(8, 0))
        self.export_button = ctk.CTkButton(actions, text="Export Results", width=140,
                                           state="disabled", fg_color=ACCENT_ALT,
                                           hover_color="#2563EB", command=self.export_results)
        self.export_button.grid(row=0, column=4, padx=(8, 0))

        log_card = ctk.CTkFrame(page, fg_color=CARD_BG, corner_radius=12)
        log_card.grid(row=6, column=0, sticky="nsew", pady=(12, 0))
        log_card.grid_columnconfigure(0, weight=1)
        log_card.grid_rowconfigure(1, weight=1)
        ctk.CTkLabel(log_card, text="Live log", text_color=TEXT_MUTED).grid(
            row=0, column=0, sticky="w", padx=12, pady=(8, 0))
        self.log_box = ctk.CTkTextbox(log_card, height=150, fg_color=CARD_ALT,
                                      text_color=TEXT_MAIN, wrap="none")
        self.log_box.grid(row=1, column=0, sticky="nsew", padx=10, pady=(4, 10))
        self.log_box.configure(state="disabled")

    # ------------------------------------------------------- file queue handling
    def browse_files(self) -> None:
        selected = filedialog.askopenfilenames(
            title="Select invoice PDFs",
            initialdir=self.settings.last_input_dir or str(Path.home()),
            filetypes=[("PDF invoices", "*.pdf"), ("All files", "*.*")])
        self.add_paths(selected)

    def browse_folder(self) -> None:
        folder = filedialog.askdirectory(
            title="Select a folder containing invoice PDFs",
            initialdir=self.settings.last_input_dir or str(Path.home()))
        if not folder:
            return
        found = sorted(Path(folder).rglob("*.pdf"))
        self.add_paths([str(path) for path in found])
        self.log(f"scanned {folder}: {len(found)} PDF(s) found")

    def browse_output(self) -> None:
        folder = filedialog.askdirectory(title="Choose the export folder",
                                         initialdir=self.output_entry.get() or str(Path.home()))
        if folder:
            self.output_entry.delete(0, "end")
            self.output_entry.insert(0, folder)
            self.settings.output_dir = folder
            self.settings.save()

    def add_paths(self, paths) -> None:
        added = 0
        for raw in paths:
            candidate = Path(str(raw).strip().strip('"'))
            if candidate.is_dir():
                for nested in sorted(candidate.rglob("*.pdf")):
                    added += self._queue_one(nested)
                continue
            if candidate.suffix.lower() not in SUPPORTED_SUFFIXES:
                self.log(f"skipped unsupported file: {candidate.name}")
                continue
            added += self._queue_one(candidate)
        self.settings.last_input_dir = str(Path(str(paths[0])).parent) if paths else ""
        self._refresh_queue_table()
        if added:
            self.log(f"queued {added} file(s) - {len(self.files)} total")

    def _queue_one(self, path: Path) -> int:
        try:
            resolved = path.resolve()
        except OSError:
            return 0
        if resolved in self.files:
            return 0
        self.files.append(resolved)
        self.records.pop(str(resolved), None)
        return 1

    def clear_queue(self) -> None:
        self.files.clear()
        self.records.clear()
        self.last_export = {}
        self.export_button.configure(state="disabled")
        self.progress.set(0)
        self.progress_label.configure(text="0 / 0")
        self._refresh_queue_table()
        self.log("queue cleared")

    # ----------------------------------------------------------- table rendering
    def _refresh_queue_table(self) -> None:
        self.queue_tree.delete(*self.queue_tree.get_children())
        for path in self.files:
            record = self.records.get(str(path))
            if record is None:
                blank = ["", "", "", "", "", ""]
                if self.SHOW_ITEMS_COLUMN:
                    blank.append("")
                blank.append("Queued")
                self.queue_tree.insert("", "end", iid=str(path), values=tuple(blank))
            else:
                self._insert_record_row(record)
        self.queue_summary.configure(text=f"{len(self.files)} file(s)")

    #: The shared queue table. Editions whose engine returns line items (Standard and Pro
    #: Vision) set this True to get the extra "Items" column; Lite has no line items.
    SHOW_ITEMS_COLUMN = False

    def _queue_columns(self) -> tuple[tuple[str, str, int, str], ...]:
        if self.SHOW_ITEMS_COLUMN:
            # Editions with line items show the count next to the total, before confidence.
            return (("file", "File", 230, "w"), ("vendor", "Vendor", 190, "w"),
                    ("number", "Invoice #", 120, "w"), ("date", "Date", 92, "center"),
                    ("total", "Total", 105, "e"), ("items", "Items", 52, "center"),
                    ("confidence", "Conf.", 66, "center"), ("status", "Status", 160, "w"))
        return (("file", "File", 250, "w"), ("vendor", "Vendor", 210, "w"),
                ("number", "Invoice #", 130, "w"), ("date", "Date", 95, "center"),
                ("total", "Total", 110, "e"), ("confidence", "Conf.", 70, "center"),
                ("status", "Status", 165, "w"))

    def _insert_record_row(self, record: extractor.InvoiceRecord) -> None:
        values = [Path(record.source).name, record.vendor, record.invoice_number,
                  record.invoice_date, fmt_money(record.grand_total, record.currency)]
        if self.SHOW_ITEMS_COLUMN:
            values.append(len(record.line_items))
        values.append(f"{record.confidence:.0%}")
        values.append(extractor.STATUS_LABELS.get(record.status, record.status))
        values = tuple(values)
        tag = record.status if record.status in ("ok", "partial", "scanned", "error") else ""
        if self.queue_tree.exists(record.source):
            self.queue_tree.item(record.source, values=values, tags=(tag,))
        else:
            self.queue_tree.insert("", "end", iid=record.source, values=values, tags=(tag,))

    def _apply_record(self, record: extractor.InvoiceRecord) -> None:
        self.records[record.source] = record
        self._insert_record_row(record)

    def _on_queue_double_click(self, _event=None) -> None:
        selection = self.queue_tree.selection()
        if selection:
            self._show_record_detail(selection[0])

    def _show_record_detail(self, source: str) -> None:
        record = self.records.get(source)
        if record is None:
            self.log(f"{Path(source).name}: not processed yet")
            return
        self.log(f"--- {Path(source).name} ---")
        for key in ("status", "vendor", "invoice_number", "invoice_date", "subtotal",
                    "tax_amount", "grand_total", "currency", "confidence", "pages",
                    "elapsed_ms", "notes"):
            self.log(f"    {key}: {getattr(record, key)}")

    # ---------------------------------------------------------- batch execution
    def _selected_formats(self) -> list[str]:
        return [fmt for fmt, var in self.format_vars.items() if var.get() == "on"]

    def start_batch(self) -> None:
        if self.worker and self.worker.is_alive():
            self.log("a batch is already running")
            return
        if not self.files:
            self.log("queue is empty - add PDFs first")
            return
        if not self._selected_formats():
            self.log("select at least one export format (CSV / Excel / JSON)")
            return

        self.cancel_event.clear()
        self.records.clear()
        self.last_export = {}
        self.export_button.configure(state="disabled")
        self.start_button.configure(state="disabled")
        self.cancel_button.configure(state="normal")
        self.progress.set(0)
        self.progress_label.configure(text=f"0 / {len(self.files)}")

        paths = list(self.files)
        self.log(f"batch started: {len(paths)} file(s), formats="
                 f"{', '.join(self._selected_formats())}, dates={self.settings.date_order}")
        self.worker = threading.Thread(target=self._batch_worker,
                                       args=(paths, self.settings.date_order), daemon=True)
        self.worker.start()

    def _post(self, message: str) -> None:
        """Worker-thread safe log (never touches Tk from off-thread)."""
        self.events.put(("log", f"{datetime.now():%H:%M:%S}  {message}"))

    def _extract_batch_kwargs(self, date_order: str) -> dict:
        """Engine-specific ``extract_batch`` arguments supplied by the product.

        Lite's engine only understands ``date_order``; Standard and Pro Vision
        override this to pass their model path and read controls through, so a
        setting saved on the Settings page actually reaches the engine.
        """
        return {"date_order": date_order}

    def _batch_worker(self, paths: list[Path], date_order: str) -> None:
        started = time.perf_counter()

        def on_result(record: extractor.InvoiceRecord, done: int, total: int) -> None:
            self.events.put(("row", record))
            summary = (f"[{done}/{total}] {Path(record.source).name}: "
                       f"{extractor.STATUS_LABELS.get(record.status, record.status)}")
            if record.grand_total is not None:
                summary += f" total={fmt_money(record.grand_total, record.currency)}"
            self._post(summary)

        try:
            records = extractor.extract_batch(
                paths, cancel=self.cancel_event,
                progress=lambda done, total, _n: self.events.put(("progress", (done, total))),
                on_result=on_result,
                **self._extract_batch_kwargs(date_order))
        except Exception as exc:  # noqa: BLE001 - reported instead of crashing the UI
            self._post(f"batch failed: {type(exc).__name__}: {exc}")
            records = []

        self.events.put(("batch_done", {
            "records": records,
            "elapsed": time.perf_counter() - started,
            "cancelled": self.cancel_event.is_set(),
        }))

    def cancel_batch(self) -> None:
        if self.worker and self.worker.is_alive():
            self.cancel_event.set()
            self.log("cancellation requested - finishing the current file")

    def _on_batch_finished(self, payload: dict) -> None:
        records = payload["records"]
        self.start_button.configure(state="normal")
        self.cancel_button.configure(state="disabled")
        ok = sum(1 for r in records if r.status == extractor.STATUS_OK)
        # Only the LLM editions route image-only documents to Pro Vision, so the status is
        # absent from some engines. getattr keeps one shared copy of this summary code.
        scanned = sum(1 for r in records
                      if r.status == getattr(extractor, "STATUS_SCANNED", "\0absent"))
        failed = sum(1 for r in records if r.status == extractor.STATUS_ERROR)
        if payload["cancelled"]:
            self.log(f"batch cancelled after {len(records)} file(s)")
        else:
            self.log(f"batch finished in {payload['elapsed']:.2f}s - {len(records)} processed, "
                     f"{ok} extracted, {scanned} scanned, {failed} error(s)")
        if scanned:
            self.log(f"{scanned} file(s) have no text layer - the Pro Vision edition reads them "
                     f"pages for vision-OCR")
        if records:
            self.export_button.configure(state="normal")
            self._append_history(records)
        self._refresh_queue_table()

    # ---------------------------------------------------------------- exporting
    def export_results(self) -> None:
        records = [self.records[str(path)] for path in self.files
                   if str(path) in self.records]
        if not records:
            self.log("nothing to export yet - run a batch first")
            return
        target = self.output_entry.get().strip() or self.settings.output_dir
        formats = self._selected_formats()
        stem = f"zero_cloud_{PRODUCT}_{datetime.now():%Y%m%d_%H%M%S}"
        try:
            written = extractor.export_all(records, target, stem=stem, formats=formats)
        except Exception as exc:  # noqa: BLE001
            self.log(f"export failed: {type(exc).__name__}: {exc}")
            return
        self.last_export = written
        for fmt, path in written.items():
            self.log(f"exported {fmt.upper()} -> {path}")
        self.log(f"{len(records)} row(s) written to {target}")

    # ------------------------------------------------------------------ history
    def _append_history(self, records) -> None:
        stamp = datetime.now().isoformat(timespec="seconds")
        for record in records:
            self.history.append({
                "when": stamp,
                "file": Path(record.source).name,
                "source": record.source,
                "vendor": record.vendor,
                "invoice_number": record.invoice_number,
                "invoice_date": record.invoice_date,
                "grand_total": record.grand_total,
                "currency": record.currency,
                "confidence": round(record.confidence, 3),
                "status": record.status,
                "notes": record.notes,
            })
        save_history(self.history)
        self._refresh_history_table()

    def _refresh_history_table(self) -> None:
        query = ""
        try:
            query = self.history_search.get().strip().lower()
        except Exception:  # noqa: BLE001 - called before the history page exists
            pass
        self.history_tree.delete(*self.history_tree.get_children())
        shown = 0
        for index, row in enumerate(reversed(self.history)):
            haystack = " ".join(str(row.get(key, "")) for key in
                                ("file", "vendor", "invoice_number", "invoice_date",
                                 "status", "notes", "grand_total", "currency")
                                ).lower()
            if query and query not in haystack:
                continue
            self.history_tree.insert("", "end", iid=str(index), values=(
                row.get("when", "").replace("T", " "),
                row.get("file", ""),
                row.get("vendor", ""),
                row.get("invoice_number", ""),
                row.get("invoice_date", ""),
                fmt_money(row.get("grand_total"), row.get("currency", "")),
                f"{float(row.get('confidence') or 0):.0%}",
                extractor.STATUS_LABELS.get(row.get("status", ""), row.get("status", "")),
            ))
            shown += 1
        self.history_summary.configure(
            text=f"{shown} shown / {len(self.history)} stored")

    #: Whether this edition offers the document preview page. Pro Vision reads images, so
    #: a preview of what the model actually sees is the point of the product.
    SHOW_PREVIEW = False

    #: Preview zoom limits and step, applied to the long edge in pixels.
    PREVIEW_MIN_EDGE, PREVIEW_MAX_EDGE, PREVIEW_ZOOM_STEP = 420, 2200, 180

    def _build_preview_page(self) -> None:
        """Render the selected queued document so the user can check the page we will read.

        Pro Vision only. The image is rebuilt as a **new** CTkImage on every change:
        ``CTkImage.configure()`` re-validates after each keyword, so resizing or rotating
        an existing instance raises ValueError once one image is resized and the other is
        still the old size. Constructing fresh avoids that entirely.
        """
        page = ctk.CTkFrame(self, fg_color="transparent")
        page.grid_columnconfigure(0, weight=1)
        page.grid_rowconfigure(2, weight=1)
        self.pages["preview"] = page

        bar = ctk.CTkFrame(page, fg_color="transparent")
        bar.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        self.preview_file_label = ctk.CTkLabel(bar, text="No file selected",
                                               text_color=TEXT_MUTED, anchor="w")
        self.preview_file_label.pack(side="left")
        for label, command in (("< Prev", self._preview_prev),
                               ("Next >", self._preview_next),
                               ("- Zoom", self._preview_zoom_out),
                               ("+ Zoom", self._preview_zoom_in),
                               ("Rotate", self._preview_rotate)):
            ctk.CTkButton(bar, text=label, width=86, height=30, corner_radius=8,
                          fg_color=CARD_ALT, hover_color=ACCENT,
                          command=command).pack(side="right", padx=4)

        card = ctk.CTkFrame(page, fg_color=CARD_BG, corner_radius=12)
        card.grid(row=1, column=0, sticky="ew")
        self.preview_status = ctk.CTkLabel(card, text="Select a file on the Home page",
                                           text_color=TEXT_MUTED)
        self.preview_status.pack(pady=10)

        # CTkImage needs an actual image; a 1x1 blank one keeps the layout stable until
        # a document is actually loaded.
        from PIL import Image as _PILImage

        blank = ctk.CTkImage(_PILImage.new("RGB", (1, 1), WINDOW_BG), size=(1, 1))
        self.preview_image = blank
        self.preview_label = ctk.CTkLabel(page, text="", image=self.preview_image)
        self.preview_label.grid(row=2, column=0, sticky="nsew", pady=(8, 0))

        self.preview_source: Path | None = None
        self.preview_page_index = 0
        self.preview_pages = 0
        self.preview_edge = 900
        self.preview_rotation = 0
        self.preview_cache: dict[int, object] = {}

    # ------------------------------------------------------------ preview helpers
    def _preview_selected_source(self) -> Path | None:
        selection = self.queue_tree.selection()
        if selection:
            return Path(selection[0])
        return self.files[0] if self.files else None

    def _preview_read_image(self, path: Path):
        """Load and clean a standalone image the same way the engine will."""
        from PIL import Image, ImageOps

        with Image.open(str(path)) as handle:
            image = ImageOps.exif_transpose(handle).convert("RGB")
            enhance = getattr(extractor, "enhance_scan", None)
            if enhance is not None:
                image, _notes = enhance(image, deskew=True, contrast=True)
            return image

    def _preview_fit(self, image):
        """Apply zoom then rotation, returning a plain PIL image."""
        from PIL import Image

        long_edge = max(image.size)
        if long_edge and abs(long_edge - self.preview_edge) > 8:
            scale = self.preview_edge / long_edge
            image = image.resize((max(1, int(image.width * scale)),
                                 max(1, int(image.height * scale))),
                                Image.Resampling.LANCZOS)
        if self.preview_rotation:
            image = image.rotate(-self.preview_rotation, resample=Image.Resampling.BICUBIC,
                                 expand=True, fillcolor=WINDOW_BG)
        return image

    def _preview_refresh(self) -> None:
        """Re-render the current page. PDFs come from the page cache; images re-read."""
        from PIL import Image

        source = self.preview_source
        if source is None or not source.exists():
            self.preview_status.configure(text="Select a file on the Home page")
            self.preview_label.configure(image="", text="")
            return

        images = set(getattr(extractor, "IMAGE_SUFFIXES", ()))
        try:
            if source.suffix.lower() in images:
                page_image = self._preview_read_image(source)
                self.preview_pages = 1
                self.preview_page_index = 0
            else:
                if not self.preview_cache:
                    urls = extractor.render_pdf_pages(
                        source, max_pages=getattr(extractor, "MAX_PAGES", 8))
                    self.preview_cache = {
                        index: Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))
                        for index, url in enumerate(urls)}
                    self.preview_pages = len(self.preview_cache)
                page_image = self.preview_cache.get(self.preview_page_index)
        except Exception as exc:  # noqa: BLE001 - never take the window down for a preview
            self.preview_status.configure(text=f"Preview unavailable: {exc}")
            return

        if page_image is None:
            self.preview_status.configure(text="No page to show")
            return

        page_image = self._preview_fit(page_image)
        frame = Image.new("RGB", page_image.size, WINDOW_BG)
        frame.paste(page_image, (0, 0))
        # A brand-new CTkImage every time - see _build_preview_page for why.
        new_image = ctk.CTkImage(frame, size=frame.size)
        self.preview_image = new_image
        self.preview_label.configure(image=new_image, text="")

        where = ("image" if self.preview_pages <= 1
                 else f"page {self.preview_page_index + 1} of {self.preview_pages}")
        self.preview_file_label.configure(text=source.name)
        self.preview_status.configure(text=f"{source.name} - {where}")

    def _preview_prev(self) -> None:
        if self.preview_page_index > 0:
            self.preview_page_index -= 1
            self._preview_refresh()

    def _preview_next(self) -> None:
        if self.preview_pages and self.preview_page_index < self.preview_pages - 1:
            self.preview_page_index += 1
            self._preview_refresh()

    def _preview_zoom_in(self) -> None:
        self.preview_edge = min(self.PREVIEW_MAX_EDGE,
                                self.preview_edge + self.PREVIEW_ZOOM_STEP)
        self._preview_refresh()

    def _preview_zoom_out(self) -> None:
        self.preview_edge = max(self.PREVIEW_MIN_EDGE,
                                self.preview_edge - self.PREVIEW_ZOOM_STEP)
        self._preview_refresh()

    def _preview_rotate(self) -> None:
        self.preview_rotation = (self.preview_rotation + 90) % 360
        self._preview_refresh()

    def _preview_load(self, path) -> None:
        """Point the preview at a document and reset the per-document state."""
        self.preview_source = Path(path) if path else None
        self.preview_page_index = 0
        self.preview_cache = {}
        self.preview_pages = 0
        self.preview_rotation = 0
        self.preview_edge = 900
        self._preview_refresh()

    def _build_history_page(self) -> None:
        page = ctk.CTkFrame(self, fg_color="transparent")
        page.grid_columnconfigure(0, weight=1)
        page.grid_rowconfigure(2, weight=1)
        self.pages["history"] = page

        bar = ctk.CTkFrame(page, fg_color=CARD_BG, corner_radius=12)
        bar.grid(row=0, column=0, sticky="ew")
        bar.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(bar, text="Extraction history",
                     font=ctk.CTkFont(size=15, weight="bold")).grid(
            row=0, column=0, sticky="w", padx=14, pady=12)
        self.history_summary = ctk.CTkLabel(bar, text="0 row(s) stored", text_color=TEXT_MUTED)
        self.history_summary.grid(row=0, column=1, padx=10)
        self.history_search = ctk.CTkEntry(bar, width=240,
                                           placeholder_text="Filter vendor / number / file")
        self.history_search.grid(row=0, column=2, padx=8)
        self.history_search.bind("<KeyRelease>", lambda _event: self._refresh_history_table())
        ctk.CTkButton(bar, text="Export Log", width=110, fg_color=ACCENT_ALT,
                      hover_color="#2563EB", command=self.export_history).grid(
            row=0, column=3, padx=8)
        ctk.CTkButton(bar, text="Clear History", width=110, fg_color=CARD_ALT,
                      hover_color=ACCENT, command=self.clear_history).grid(
            row=0, column=4, padx=(0, 14))

        self.history_tree = ttk.Treeview(
            page, style="ZC.Treeview", show="headings", height=12,
            columns=("when", "file", "vendor", "number", "date", "total", "confidence",
                     "status"))
        for key, label, width, anchor in (
                ("when", "Processed", 145, "w"), ("file", "File", 230, "w"),
                ("vendor", "Vendor", 190, "w"), ("number", "Invoice #", 120, "w"),
                ("date", "Date", 95, "center"), ("total", "Total", 105, "e"),
                ("confidence", "Conf.", 65, "center"), ("status", "Status", 160, "w")):
            self.history_tree.heading(key, text=label)
            self.history_tree.column(key, width=width, anchor=anchor)
        self.history_tree.tag_configure("ok", foreground=OK_GREEN)
        self.history_tree.tag_configure("partial", foreground=WARN_AMBER)
        self.history_tree.tag_configure("scanned", foreground=ACCENT_ALT)
        self.history_tree.tag_configure("error", foreground=ERR_RED)
        self.history_tree.grid(row=2, column=0, sticky="nsew", pady=(12, 0))

        ctk.CTkLabel(page, text_color=TEXT_MUTED, font=ctk.CTkFont(size=11),
                     text=f"History is stored locally in %APPDATA%\\ZeroCloudSuite\\{PRODUCT} - "
                          "double-click a queue row to print every engine field into the log."
                     ).grid(row=3, column=0, sticky="w", pady=(10, 0))

    def export_history(self) -> None:
        if not self.history:
            self.log("history is empty - nothing to export")
            return
        target = Path(self.output_entry.get().strip() or self.settings.output_dir)
        target.mkdir(parents=True, exist_ok=True)
        path = target / f"zero_cloud_history_{datetime.now():%Y%m%d_%H%M%S}.csv"
        columns = ("when", "file", "vendor", "invoice_number", "invoice_date",
                   "grand_total", "currency", "confidence", "status", "notes")
        with path.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="ignore")
            writer.writeheader()
            for row in self.history:
                writer.writerow({key: row.get(key, "") for key in columns})
        self.log(f"history log exported -> {path}")

    def clear_history(self) -> None:
        self.history = []
        save_history(self.history)
        self._refresh_history_table()
        self.log("history cleared")

    # --------------------------------------------------------------- settings page
    def _extra_nav_items(self) -> list[tuple[str, str]]:
        """Product-only sidebar entries, inserted before History.

        Lite and Standard return nothing; Pro Vision overrides this to add its
        Documents page. Kept as a hook so the three zc_ui copies stay identical.
        """
        return []

    def _build_extra_pages(self) -> None:
        """Product-only pages, built after the shared ones. No-op in Lite."""

    def _build_model_section(self, holder, section, note, state) -> None:
        """Extension point for editions that ship a local model. No-op in Lite.

        Standard and Pro Vision override this to render their model-download controls
        (and, in Pro, the read-quality and page-count selectors). The shared page passes
        its own ``section``/``note`` helpers and row counter so an override lays out
        exactly like the sections around it.
        """

    def _build_settings_page(self) -> None:
        page = ctk.CTkFrame(self, fg_color="transparent")
        page.grid_columnconfigure(0, weight=1)
        page.grid_rowconfigure(0, weight=1)
        self.pages["settings"] = page

        holder = ctk.CTkScrollableFrame(page, fg_color=CARD_BG, corner_radius=12)
        holder.grid(row=0, column=0, sticky="nsew")
        holder.grid_columnconfigure(0, weight=1)
        state = {"row": 0}

        def section(title: str) -> None:
            ctk.CTkLabel(holder, text=title, font=ctk.CTkFont(size=13, weight="bold")).grid(
                row=state["row"], column=0, sticky="w", padx=16, pady=(16, 6))
            state["row"] += 1

        def note(text: str) -> ctk.CTkLabel:
            label = ctk.CTkLabel(holder, text=text, text_color=TEXT_MUTED, justify="left",
                                 wraplength=760, font=ctk.CTkFont(size=11))
            label.grid(row=state["row"], column=0, sticky="w", padx=16, pady=(0, 6))
            state["row"] += 1
            return label

        section("Output and defaults")
        output_row = ctk.CTkFrame(holder, fg_color="transparent")
        output_row.grid(row=state["row"], column=0, sticky="ew", padx=16)
        output_row.grid_columnconfigure(0, weight=1)
        state["row"] += 1
        self.settings_output = ctk.CTkEntry(output_row,
                                            placeholder_text="Default export folder")
        self.settings_output.grid(row=0, column=0, sticky="ew")
        self.settings_output.insert(0, self.settings.output_dir)
        ctk.CTkButton(output_row, text="Browse", width=90, fg_color=CARD_ALT,
                      hover_color=ACCENT, command=self._pick_settings_output).grid(
            row=0, column=1, padx=(8, 0))
        ctk.CTkButton(output_row, text="Save", width=90, fg_color=ACCENT,
                      hover_color=ACCENT_HOVER, command=self._save_settings_output).grid(
            row=0, column=2, padx=(8, 0))

        defaults_row = ctk.CTkFrame(holder, fg_color="transparent")
        defaults_row.grid(row=state["row"], column=0, sticky="ew", padx=16, pady=(10, 0))
        state["row"] += 1
        ctk.CTkLabel(defaults_row, text="Default date order").grid(row=0, column=0, padx=(0, 8))
        self.settings_date = ctk.CTkOptionMenu(defaults_row, values=list(DATE_ORDERS),
                                               width=100, fg_color=ACCENT,
                                               command=self._on_date_order_changed)
        self.settings_date.set(self.settings.date_order)
        self.settings_date.grid(row=0, column=1)
        ctk.CTkLabel(defaults_row, text="Default formats").grid(row=0, column=2, padx=(20, 8))
        self.settings_formats: dict[str, ctk.StringVar] = {}
        for index, (fmt, label) in enumerate((("csv", "CSV"), ("xlsx", "Excel"),
                                              ("json", "JSON")), start=3):
            var = ctk.StringVar(value="on" if fmt in self.settings.formats else "off")
            ctk.CTkCheckBox(defaults_row, text=label, variable=var, onvalue="on",
                            offvalue="off", width=68, command=self._on_formats_changed).grid(
                row=0, column=index, padx=2)
            self.settings_formats[fmt] = var
        note("dmy = 14/03/2026, mdy = 03/14/2026, ymd = 2026/03/14. ISO dates are always "
             "recognised; this setting only resolves ambiguous numeric dates.")
        # __SETTINGS_MORE__

        section("Appearance")
        self.appearance_seg = ctk.CTkSegmentedButton(
            holder, values=["dark", "light", "system"], command=self._on_appearance_changed)
        self.appearance_seg.set(self.settings.appearance)
        self.appearance_seg.grid(row=state["row"], column=0, sticky="w", padx=16)
        state["row"] += 1

        # Extension point: Standard and Pro Vision override this to add their model
        # download and read-quality controls. Lite has no model, so it does nothing.
        # It sits here because the shared page uses a running row counter, so an
        # override may consume as many rows as it needs.
        self._build_model_section(holder, section, note, state)

        section("Licence")
        licence_row = ctk.CTkFrame(holder, fg_color="transparent")
        licence_row.grid(row=state["row"], column=0, sticky="ew", padx=16)
        licence_row.grid_columnconfigure(0, weight=1)
        state["row"] += 1
        self.license_entry = ctk.CTkEntry(licence_row,
                                          placeholder_text=f"{LICENCE_PREFIX}-YYYYMMDD-SIGNATURE")
        self.license_entry.grid(row=0, column=0, sticky="ew")
        if self.settings.license_key:
            self.license_entry.insert(0, self.settings.license_key)
        ctk.CTkButton(licence_row, text="Verify", width=90, fg_color=ACCENT,
                      hover_color=ACCENT_HOVER, command=self.verify_license_clicked).grid(
            row=0, column=1, padx=(8, 0))
        self.license_status = ctk.CTkLabel(
            holder, text=f"{PRODUCT_EDITION} edition: no licence required.",
                                           text_color=TEXT_MUTED, justify="left",
                                           wraplength=760)
        self.license_status.grid(row=state["row"], column=0, sticky="w", padx=16, pady=(6, 0))
        state["row"] += 1

        section("Engine")
        note("  |  ".join(f"{name} {value}" for name, value in engine_versions().items()))
        ctk.CTkButton(holder, text="Run engine self-test", width=180, fg_color=ACCENT_ALT,
                      hover_color="#2563EB", command=self.run_engine_selftest).grid(
            row=state["row"], column=0, sticky="w", padx=16)
        state["row"] += 1
        self.selftest_status = ctk.CTkLabel(holder, text="", text_color=TEXT_MUTED,
                                            justify="left", wraplength=760)
        self.selftest_status.grid(row=state["row"], column=0, sticky="w", padx=16, pady=(6, 0))
        state["row"] += 1

        section("Data folders")
        note(f"Settings and history: {APP_DIR}")
        self.dnd_status_label = note(
            "Drag & drop: " + ("active" if self.dnd_ready else "unavailable")
            + (f" ({DND_IMPORT_ERROR})" if DND_IMPORT_ERROR else ""))
        ctk.CTkButton(holder, text="Open data folder", width=180, fg_color=CARD_ALT,
                      hover_color=ACCENT, command=self.open_data_folder).grid(
            row=state["row"], column=0, sticky="w", padx=16, pady=(0, 18))

    # --------------------------------------------------------- settings handlers
    def _on_formats_changed(self) -> None:
        chosen = [fmt for fmt, var in getattr(self, "format_vars", {}).items()
                  if var.get() == "on"]
        for fmt, var in getattr(self, "settings_formats", {}).items():
            var.set("on" if fmt in chosen else "off")
        if chosen:
            self.settings.formats = chosen
            self.settings.save()

    def _on_date_order_changed(self, value: str) -> None:
        self.settings.date_order = value
        for widget in ("date_menu", "settings_date"):
            menu = getattr(self, widget, None)
            if menu is not None and menu.get() != value:
                menu.set(value)
        self.settings.save()
        self.log(f"date order set to {value}")

    def _on_appearance_changed(self, value: str) -> None:
        self.settings.appearance = value
        ctk.set_appearance_mode(value)
        self.settings.save()

    def _pick_settings_output(self) -> None:
        folder = filedialog.askdirectory(
            title="Default export folder",
            initialdir=self.settings_output.get() or str(Path.home()))
        if folder:
            self.settings_output.delete(0, "end")
            self.settings_output.insert(0, folder)

    def _save_settings_output(self) -> None:
        folder = self.settings_output.get().strip()
        if not folder:
            return
        self.settings.output_dir = folder
        self.settings.save()
        self.output_entry.delete(0, "end")
        self.output_entry.insert(0, folder)
        self.log(f"default export folder set to {folder}")

    def verify_license_clicked(self) -> None:
        key = self.license_entry.get().strip()
        if REQUIRE_LICENSE:
            valid, message = verify_license_v2(key)
        else:
            valid, message = verify_license(key, PRODUCT)
        self.settings.license_key = key
        self.settings.save()
        self.license_status.configure(text=message,
                                      text_color=OK_GREEN if valid else WARN_AMBER)
        self.log(f"licence check: {message}")

    def run_engine_selftest(self) -> None:
        sample = bundled_sample()
        if sample is None:
            self.selftest_status.configure(text="bundled sample not found - nothing to test",
                                           text_color=ERR_RED)
            return
        report = extractor.run_selftest(sample, APP_DIR / "selftest_output")
        record = report.get("record", {})
        passed = bool(report.get("ok"))
        self.selftest_status.configure(
            text=f"{'PASS' if passed else 'FAIL'} - {Path(report['sample']).name}: "
                 f"vendor={record.get('vendor')!r} total={record.get('grand_total')} "
                 f"in {report.get('elapsed_ms')} ms",
            text_color=OK_GREEN if passed else ERR_RED)
        self.log(f"engine self-test: {'PASS' if passed else 'FAIL'} "
                 f"({report.get('elapsed_ms')} ms)")

    def open_data_folder(self) -> None:
        APP_DIR.mkdir(parents=True, exist_ok=True)
        try:
            os.startfile(str(APP_DIR))           # noqa: S606 - Windows shell open
        except Exception as exc:  # noqa: BLE001
            self.log(f"could not open data folder: {exc}")


# ------------------------------------------------------------------------ entry

#: Set once the GUI exists, so the crash handler can surface a message box instead of
#: only writing to the log. Kept module level so ``report_callback_exception`` (which Tk
#: calls with no arguments) can reach it.
_gui_root = None

#: Where an unexpected exception is recorded. A --windowed build has no console, so an
#: unhandled error used to kill the window with no message and nothing on disk.
CRASH_LOG = APP_DIR / "crash.log"


def _format_crash(kind: str, exc_type, exc, tb) -> str:
    import traceback

    return "".join(traceback.format_exception(exc_type, exc, tb))


def report_crash(kind: str, text: str) -> None:
    """Record an unexpected failure durably, then tell the user if we can.

    Never raises: a crash reporter that crashes is worse than no crash reporter.
    """
    try:
        CRASH_LOG.parent.mkdir(parents=True, exist_ok=True)
        with CRASH_LOG.open("a", encoding="utf-8") as handle:
            handle.write(f"\n=== {datetime.now().isoformat(timespec='seconds')} "
                         f"{kind} ===\n{text}\n")
    except Exception:  # noqa: BLE001 - logging must not mask the original error
        pass
    try:
        if _gui_root is None or SILENT_DIALOGS:
            return
        from tkinter import messagebox

        # Show the exception's own message when there is one, and point at the log
        # either way - the dialog is small, the file has the full traceback.
        summary = text.strip().splitlines()[-1] if text.strip() else "no details"
        messagebox.showerror(
            f"{APP_NAME} - unexpected error",
            f"{kind} failed:\n\n{summary}\n\n"
            f"The full traceback was written to:\n{CRASH_LOG}",
        )
    except Exception:  # noqa: BLE001 - a destroyed window cannot show a dialog
        pass


def install_crash_handler() -> None:
    """Route Tk callback errors and uncaught exceptions into ``crash.log``.

    Without this a frozen --windowed app dies silently: there is no console to print to
    and no traceback on disk, so the user just sees the window disappear.
    """
    def _tk_handler(exc_type, exc, tb) -> None:
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc, tb)
            return
        report_crash("Tk callback", _format_crash("Tk callback", exc_type, exc, tb))

    def _sys_handler(exc_type, exc, tb) -> None:
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc, tb)
            return
        report_crash("Unhandled", _format_crash("Unhandled", exc_type, exc, tb))

    sys.excepthook = _sys_handler
    try:
        import tkinter

        tkinter.Tk.report_callback_exception = staticmethod(_tk_handler)
    except Exception:  # noqa: BLE001
        pass


def _safe_print(text: str) -> None:
    """Windowed builds have no console; never let a print break the self-test."""
    try:
        if sys.stdout is not None:
            print(text, flush=True)
    except Exception:  # noqa: BLE001
        pass


def run_selftest_cli() -> int:
    """Run the engine against the bundled sample and write selftest_report.json."""
    sample = bundled_sample()
    out_dir = app_base_dir() / "selftest_output"
    if sample is None:
        report: dict = {"ok": False, "error": "bundled sample PDF not found"}
    else:
        report = extractor.run_selftest(sample, out_dir)
    report["app"] = f"{APP_NAME} {APP_VERSION}"
    report["dnd_available"] = DND_AVAILABLE
    report["engine_versions"] = engine_versions()

    report_path = app_base_dir() / "selftest_report.json"
    try:
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    except OSError as exc:
        report["report_write_error"] = str(exc)
    _safe_print(json.dumps(report, indent=2))
    return 0 if report.get("ok") else 2


def resolve_app_class():
    """Return the *product's* app class, not this module's base class.

    app.py subclasses ZeroCloudLiteApp to add its model section, preview page and extra
    settings, but main() lives here. Instantiating the bare base class would silently
    launch a Lite shell inside the Standard and Pro products - a bug this project shipped.
    There is exactly one implementation, used by both the real launch and --launch-check,
    so the two can never drift apart again.
    """
    host = sys.modules.get("app") or sys.modules.get("__main__")
    return getattr(host, "ZeroCloudLiteApp", ZeroCloudLiteApp)


def run_launch_check() -> int:
    """Construct the real GUI once, prove a window maps, then exit.

    ``--selftest`` only exercises the engine, so a build could pass every self-test and
    still die the moment the window is built (wrong Tk image handling, a missing Tcl
    payload, a DnD init failure). This builds the actual window, waits for it to map, and
    reports what it saw - so ``build_installer.py`` gates on the GUI, not just the engine.
    """
    report: dict = {"check": "launch", "ok": False, "app": f"{APP_NAME} {APP_VERSION}"}
    app_class = resolve_app_class()
    report["app_class"] = f"{app_class.__module__}.{app_class.__qualname__}"
    report["expected_pages"] = EXPECTED_PAGES
    report["subclass"] = app_class is not ZeroCloudLiteApp
    app = None
    try:
        install_crash_handler()
        app = app_class()
        globals()["_gui_root"] = app
        app.update_idletasks()
        app.update()
        app.after(700, app.quit)
        app.mainloop()
        report["title"] = app.title()
        report["geometry"] = app.geometry()
        report["pages"] = sorted(app.pages)
        report["missing_pages"] = sorted(set(EXPECTED_PAGES) - set(app.pages))
        report["dnd"] = bool(getattr(app, "dnd_ready", False))
        report["ok"] = (bool(report["pages"]) and bool(report["title"])
                      and not report["missing_pages"])
    except Exception as exc:  # noqa: BLE001 - the whole point is to report the failure
        import traceback

        report["error"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
    finally:
        if app is not None:
            try:
                app.destroy()
            except Exception:  # noqa: BLE001
                pass
        report_path = app_base_dir() / "launch_check.json"
        try:
            report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        except OSError:
            pass
        _safe_print(json.dumps(report, indent=2))
    return 0 if report.get("ok") else 3


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog=PRODUCT_EXE, description=f"{APP_NAME} - fully local invoice extraction")
    parser.add_argument("--selftest", action="store_true",
                        help="run the engine on the bundled sample, write "
                             "selftest_report.json and exit")
    parser.add_argument("--launch-check", action="store_true",
                        help="build the real window, confirm it maps, write "
                             "launch_check.json and exit")
    parser.add_argument("--version", action="version", version=f"{APP_NAME} {APP_VERSION}")
    parser.add_argument("pdfs", nargs="*", help="PDFs to preload into the queue")
    args = parser.parse_args(argv)

    if args.selftest:
        return run_selftest_cli()
    if args.launch_check:
        return run_launch_check()

    if not licence_gate():
        return 0

    install_crash_handler()
    show_splash()
    app = resolve_app_class()()
    global _gui_root
    _gui_root = app
    if args.pdfs:
        app.add_paths(args.pdfs)
    app.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
