"""Pryonx licence generator - internal tool, never shipped inside the products.

Flow: a customer installs an edition, the app shows its Machine ID and version and
asks them to mail both to info@pryonx.in. The operator pastes the Machine ID here,
picks the product/version/duration and clicks Generate; the resulting ZC2- key is
given back to the customer.

Run with any Python 3.11+ (standard library + tkinter only):

    python licence_tool/generator_gui.py
"""

from __future__ import annotations

import sys
import tkinter as tk
from datetime import date, timedelta
from pathlib import Path
from tkinter import messagebox, ttk

TOOLS = Path(__file__).resolve().parents[1] / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import licence_core                                        # noqa: E402

BG = "#1E1E2E"
CARD = "#2A2A3C"
FG = "#E4E4EF"
MUTED = "#A6A6C1"
ACCENT = "#7952B3"

DURATIONS = ("30 days", "90 days", "180 days", "365 days",
             "1 year", "2 years", "3 years", "Custom date...", "Lifetime")


class LicenceGenerator(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Pryonx Licence Generator")
        self.geometry("560x560")
        self.configure(bg=BG)
        self.resizable(False, False)
        self._build()

    # ------------------------------------------------------------------ layout
    def _build(self) -> None:
        card = tk.Frame(self, bg=CARD, padx=18, pady=16)
        card.pack(fill="both", expand=True, padx=16, pady=16)

        tk.Label(card, text="Pryonx Licence Generator", bg=CARD, fg=FG,
                 font=("Segoe UI", 14, "bold")).pack(anchor="w")
        tk.Label(card, text="Internal tool - keys are bound to one machine, one "
                 "product version and an expiry date.", bg=CARD, fg=MUTED,
                 wraplength=480, justify="left").pack(anchor="w", pady=(2, 12))

        self._row(card, "Machine ID (from customer)")
        self.machine_var = tk.StringVar()
        entry = tk.Entry(card, textvariable=self.machine_var, bg=BG, fg=FG,
                         insertbackground=FG, relief="flat", font=("Consolas", 12))
        entry.pack(fill="x", ipady=6)
        entry.focus_set()
        tk.Label(card, text="Paste the 12-character code the customer emailed - "
                 "dashes are fine.", bg=CARD, fg=MUTED,
                 font=("Segoe UI", 9)).pack(anchor="w", pady=(2, 10))

        grid = tk.Frame(card, bg=CARD)
        grid.pack(fill="x")
        grid.columnconfigure(1, weight=1)

        self._label(grid, "Product", 0)
        self.product_var = tk.StringVar(value="PRO")
        ttk.Combobox(grid, textvariable=self.product_var, state="readonly",
                     values=list(licence_core.PRODUCTS), width=12).grid(
            row=0, column=1, sticky="w", pady=3)

        self._label(grid, "Version", 1)
        self.version_var = tk.StringVar(value="1.0.0")
        tk.Entry(grid, textvariable=self.version_var, bg=BG, fg=FG,
                 insertbackground=FG, relief="flat").grid(
            row=1, column=1, sticky="ew", pady=3)

        self._label(grid, "Duration", 2)
        self.duration_var = tk.StringVar(value=DURATIONS[3])
        ttk.Combobox(grid, textvariable=self.duration_var, state="readonly",
                     values=DURATIONS, width=12).grid(
            row=2, column=1, sticky="w", pady=3)

        self.custom_var = tk.StringVar()
        tk.Entry(grid, textvariable=self.custom_var, bg=BG, fg=FG,
                 insertbackground=FG, relief="flat",
                 ).grid(row=3, column=1, sticky="ew", pady=3)
        tk.Label(grid, text="Custom date as YYYY-MM-DD (only for 'Custom date...')",
                 bg=CARD, fg=MUTED, font=("Segoe UI", 9)).grid(
            row=4, column=1, sticky="w")

        buttons = tk.Frame(card, bg=CARD)
        buttons.pack(fill="x", pady=14)
        tk.Button(buttons, text="Generate key", bg=ACCENT, fg="white",
                  relief="flat", padx=18, pady=6, cursor="hand2",
                  command=self._generate).pack(side="left")
        tk.Button(buttons, text="Copy", bg=CARD, fg=FG, relief="flat",
                  padx=14, pady=6, cursor="hand2",
                  command=self._copy).pack(side="left", padx=(8, 0))
        tk.Button(buttons, text="Save record", bg=CARD, fg=FG, relief="flat",
                  padx=14, pady=6, cursor="hand2",
                  command=self._save_record).pack(side="left", padx=(8, 0))

        tk.Label(card, text="Generated key", bg=CARD, fg=FG,
                 font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(4, 2))
        self.key_var = tk.StringVar()
        tk.Entry(card, textvariable=self.key_var, bg=BG, fg=FG,
                 insertbackground=FG, relief="flat",
                 font=("Consolas", 10), state="readonly").pack(fill="x", ipady=6)

        self.status_var = tk.StringVar()
        tk.Label(card, textvariable=self.status_var, bg=CARD, fg=MUTED,
                 font=("Segoe UI", 9), wraplength=480, justify="left").pack(
            anchor="w", pady=(8, 0))

    def _label(self, parent, text, row):
        tk.Label(parent, text=text, bg=CARD, fg=FG, width=12,
                 anchor="w").grid(row=row, column=0, sticky="w", pady=3)

    def _row(self, parent, text):
        tk.Label(parent, text=text, bg=CARD, fg=FG,
                 font=("Segoe UI", 10, "bold")).pack(anchor="w")

    # ------------------------------------------------------------- actions
    def _expiry(self) -> str | None:
        choice = self.duration_var.get()
        if choice == "Lifetime":
            return licence_core.LIFETIME
        if choice == "Custom date...":
            raw = self.custom_var.get().strip()
            try:
                return date.fromisoformat(raw).strftime("%Y%m%d")
            except ValueError:
                self.status_var.set("Custom date must be YYYY-MM-DD.")
                return None
        days = {"30 days": 30, "90 days": 90, "180 days": 180,
                "365 days": 365, "1 year": 365, "2 years": 730,
                "3 years": 1095}[choice]
        return (date.today() + timedelta(days=days)).strftime("%Y%m%d")

    def _generate(self) -> None:
        machine = self.machine_var.get()
        if len(licence_core.normalise_machine_id(machine)) != licence_core.MCH_LENGTH:
            self.status_var.set("Machine ID must be the 12-character code the "
                                "customer sent (letters A-F and digits).")
            return
        expiry = self._expiry()
        if expiry is None:
            return
        try:
            key = licence_core.issue_key(
                self.product_var.get(), self.version_var.get().strip(),
                machine, expiry)
        except ValueError as exc:
            self.status_var.set(str(exc))
            return
        self.key_var.set(key)
        info = licence_core.key_info(key)
        self.status_var.set(
            f"{info['product']} v{info['version']} - machine {info['machine']} - "
            f"expires {info['expiry']}. Send this key to the customer.")

    def _copy(self) -> None:
        key = self.key_var.get()
        if not key:
            return
        self.clipboard_clear()
        self.clipboard_append(key)
        self.status_var.set("Key copied to clipboard.")

    def _save_record(self) -> None:
        key = self.key_var.get()
        info = licence_core.key_info(key)
        if not info:
            self.status_var.set("Generate a key first.")
            return
        try:
            licence_core.save_key_record(info)
            self.status_var.set("Record saved to ~/.pryonx/licence_keys.json")
        except OSError as exc:
            self.status_var.set(f"Could not save record: {exc}")


if __name__ == "__main__":
    LicenceGenerator().mainloop()
