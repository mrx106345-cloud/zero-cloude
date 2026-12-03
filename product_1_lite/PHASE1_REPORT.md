# Product 1 — Zero-Cloud Lite Edition — **COMPLETE ✅**

Rule-based invoice extraction (`pdfplumber` + regex/geometry engine), CustomTkinter UI,
compiled to a working Windows executable and installed.

## Verification summary

| Gate | Result |
|---|---|
| Unit tests (engine) | **18/18 pass** |
| GUI end-to-end tests | **13/13 pass** (real window, real batch, real exports) |
| PyInstaller onedir/windowed build | **OK in ~15 s → 69.9 MB** |
| Frozen `ZeroCloudLite.exe --selftest` | **exit 0, `ok: true`** |
| Extraction from the frozen exe | `vendor='ACME INDUSTRIAL SUPPLY' total=1375.0 USD conf=1.0` |
| Exports written by the frozen exe | CSV 306 B · XLSX 5.5 kB · JSON 718 B |
| Drag & drop inside the frozen build | **active** (`dnd_available: true`) |
| `install.ps1` (sandbox) | install → shortcuts → **uninstall removes all** |
| Real install | `%LOCALAPPDATA%\Programs\ZeroCloudLite` (69.9 MB) |
| Installed GUI launch | window opens, title `Zero-Cloud Lite 1.0.0 - local invoice extraction` |

## Build / run

```powershell
cd zero_cloud_suite\product_1_lite
..\.venvs\lite\Scripts\python.exe build_installer.py          # tests + build + frozen verify
..\.venvs\lite\Scripts\python.exe -m unittest discover -s tests -v
```

Install the built app:

```powershell
powershell -ExecutionPolicy Bypass -File dist\ZeroCloudLite\install.ps1
```

`ZeroCloudLite.iss` is also generated for anyone who installs Inno Setup 6 and wants a
real setup.exe; the project itself does not depend on it.

## Files

| File | Purpose |
|---|---|
| `extractor.py` | Amount/date parsing, label dictionaries, line + geometry passes, reconciliation, confidence scoring, CSV/Excel/JSON exporters, `run_selftest` |
| `app.py` | CustomTkinter shell: sidebar (Home/Dropzone, History, Settings/License), dropzone with tkinterdnd2, dark ttk.Treeview queue + history, progress bar, log terminal, offline HMAC licence, `--selftest` |
| `build_installer.py` | Runs tests → generates spec → PyInstaller → launches frozen exe → writes `install.ps1` + `.iss` |
| `tests/test_extractor.py` | 18 engine tests incl. golden-value corpus |
| `tests/test_app.py` | 13 GUI tests: window construction, batch, export, scan routing, history, licence, DnD status |
| `ZeroCloudLite.spec` | Generated — reviewable/reproducible build definition |

## Bugs found and fixed during this phase

1. **DnD status always read "unavailable"** — `_build_settings_page()` rendered
   `self.dnd_ready` before `_enable_drag_and_drop()` ran. Reordered; the status label is now
   exposed as `self.dnd_status_label` and covered by a regression test.
2. **Build produced a ONEFILE exe instead of onedir** — the generated spec passed
   `a.binaries, a.datas` positionally into `EXE()`, which is the onefile signature. Fixed to
   `EXE(..., exclude_binaries=True)` + `COLLECT(...)`.
3. **PyInstaller rejected CLI options with a spec** — `--windowed/--name/--collect-all/
   --add-data/--specpath` are invalid alongside a `.spec` file; all collection now happens
   inside the spec via `collect_all()` plus explicit payload datas.
4. **`install.ps1` looked for a nested app folder** — the script lives *inside* the app
   folder, so `$source` is now `$PSScriptRoot`.
5. **Uninstaller ignored the target directory** — it always fell back to the default path, so
   uninstalling a custom `-InstallDir` silently did nothing. The real path is now baked into
   the generated `uninstall.ps1`.
6. **`$title` printed empty** in installer output — the `{title}` placeholder only covered
   string literals; the script now defines `$title` itself.

## Known limitations (by design)

* **No OCR.** Image-only PDFs are detected and reported as `Scanned - use Pro Vision` rather
  than returning blank fields. No Tesseract exists on this machine and adding one would break
  the "pure Python, 2 GB RAM, no GPU" target.
* Rule-based extraction is strongest on machine-generated invoices; unusual layouts fall back
  to geometry heuristics and, if still unresolved, are flagged `Partial` with a confidence
  score.
* The build is **unsigned** — Windows SmartScreen will warn on first run.
* Settings/history live in `%APPDATA%\ZeroCloudSuite\lite`.
