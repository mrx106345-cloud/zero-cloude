# Zero-Cloud Lite

Rule-based invoice and document extraction that runs entirely on your own machine.

No account, no API key, no network calls, no telemetry. Your documents never leave
your computer - the product is a single self-contained executable.

## Licence

Zero-Cloud Lite is free and open-source software released under the
[MIT Licence](../LICENSE). You may use, study, modify and redistribute it.

Only the Lite edition is covered. Standard and Pro Vision are separate commercial
products and are **not** part of this source tree or covered by this licence.

## Third-party components

Lite bundles the Python libraries pinned in `requirements-locked.txt`. Those remain
under their own licences - chiefly:

| Component | Licence |
|---|---|
| [customtkinter](https://github.com/tommyodw/customtkinter) | MIT |
| [pdfplumber](https://github.com/jsvine/pdfplumber) | MIT |
| [pdfminer.six](https://github.com/pdfminer/pdfminer.six) | MIT |
| [pypdfium2](https://github.com/pypdfium2-team/pypdfium2) | Apache-2.0 / BSD-3 / MPL-2.0 |
| [openpyxl](https://foss.heptapod.net/openpyxl/openpyxl) | MIT |
| [Pillow](https://python-pillow.org/) | MIT-CMU |
| [tkinterdnd2](https://github.com/Eliav2/tkinterdnd2) | MIT |
| [fpdf2](https://github.com/py-pdf/fpdf2) | MIT |
| [cryptography](https://github.com/pyca/cryptography) | Apache-2.0 / BSD-3 |
| [PyInstaller](https://pyinstaller.org/) | GPL-2.0-or-later (build-time only, with a bundler exception) |

These are distributed unmodified inside the built executable. Review the linked
projects for the authoritative licence text.

---

## What it does

Drop a PDF invoice into the window (or drag it in), and Lite reads out:

| Field | Example |
|---|---|
| Vendor | ACME INDUSTRIAL SUPPLY |
| Invoice number | INV-2026-0042 |
| Invoice date | 2026-03-14 |
| Subtotal | 1,250.00 |
| Tax | 125.00 |
| Grand total | 1,375.00 |
| Currency | USD |

Then export the batch to **CSV**, **Excel** or **JSON**, one row per document.

## What it deliberately does not do

Being clear about this matters more than a feature list:

- **No OCR.** Lite reads the text layer of a PDF only. If a document is a scan or a
  phone photo with no text layer, Lite reports it as *"Scanned - use Pro Vision"*
  rather than returning blank fields. That is intentional - it never guesses.
- **No line-item tables.** Lite extracts document totals, not itemised rows. If you need
  line items, or you need to read scans and photos, use **Standard** or **Pro Vision**.
- **No model download.** Lite is pure Python by design: about 70 MB installed, no GPU,
  nothing to fetch on first run.

## System requirements

| | |
|---|---|
| Windows | 10 or 11, 64-bit |
| Disk | ~150 MB (the installer is about 28 MB) |
| Memory | 2 GB |
| GPU / CPU | Any - no GPU is used or required |
| Other | **No Python, Node or Java needed.** It is one self-contained executable |

## Install

1. Run `ZeroCloudLite-Setup-1.0.0.exe`.
2. Accept the defaults. It installs to your user profile - **no administrator rights
   required**.
3. Launch **Zero-Cloud Lite** from the Start Menu or the desktop shortcut.

To remove it: *Settings -> Apps -> Zero-Cloud Lite -> Uninstall*.

> **If Windows SmartScreen warns about an unknown publisher**, choose
> *More info -> Run anyway*. The build is not code-signed. See *Trust* below.

## First run

Nothing to configure. Drop a PDF in and press **Start Batch**. Your export folder,
date order and file-type preferences are remembered between sessions, and past
extractions are kept in a local history you can review or clear from the History page.

## If something goes wrong

The app will not fail silently. Problems surface in three places:

| Where | What you will see |
|---|---|
| The results table | A red status per row: `Error`, `Password required`, or `Partial` |
| The activity log (bottom of Home) | The reason, e.g. *"This PDF is password protected"* |
| `%APPDATA%\ZeroCloudSuite\lite\crash.log` | A full traceback if the app itself hit an unexpected fault |

Common cases:

- **"Password required"** - the PDF is encrypted. Remove the password and retry;
  Lite cannot open encrypted documents.
- **"Scanned - use Pro Vision"** - the PDF has no text layer (it is a scan or a photo).
  Use Pro Vision, which reads images.
- **"Partial"** - some fields were not found, the arithmetic did not reconcile, or the
  grand total had to be *calculated* rather than read off the document. Check the log
  line; the total may still be correct, but treat it as needing review.
- **Settings will not save** - you will get a warning, not a silent failure. Usually a
  read-only or full `%APPDATA%`.

You can run a built-in self-check at any time:

```powershell
"C:\Users\<you>\AppData\Local\Programs\ZeroCloudLite\ZeroCloudLite.exe" --selftest
```

It exercises the engine, the exports, and the handling of locked and corrupt files, and
writes `selftest_report.json` next to the executable.

## Trust

- Fully offline. There is no code path that contacts the network.
- Your documents, history and settings stay in `%APPDATA%\ZeroCloudSuite\lite`.
- The build is **not code-signed**, so SmartScreen cannot confirm the publisher. For
  commercial distribution the build should be signed with an Authenticode certificate.

## Licence keys

A key can be entered on the Settings / License page and is verified offline. Keys are
edition-specific and start with `ZC-LITE`. **No feature is currently gated** - the app is
fully usable without a key.