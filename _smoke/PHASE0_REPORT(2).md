# Phase 0 report — toolchain gate for the Zero-Cloud suite

**Verdict: PASS — proceed on Python 3.14.7 + customtkinter 6.0.0 (Tcl/Tk 9.0.4).**

The pre-approved fallback (Python 3.13 + customtkinter 5.2.2) was **not** needed.

## Environment proven

| Item | Value |
|---|---|
| Python | 3.14.7 (venv `zero_cloud_suite/.venvs/lite`) |
| Tcl/Tk | **9.0.4** (this was the main risk: CTk 5.2.x is broken on Tk 9) |
| CustomTkinter | 6.0.0 |
| pdfplumber | 0.11.10 (pdfminer.six 20260107) |
| pypdfium2 | 5.13.0 |
| PyInstaller | 6.22.3 (+ hooks-contrib 2026.7) |
| tkinterdnd2 | 0.6.3 |
| fpdf2 (dev only) | 2.8.8 |

## Evidence

### 1. GUI surface — `smoke_ui.py --auto` (**19/19 checks pass**)
Critically, the checks include the constructs that historically break on Tk 9:

- `CTkProgressBar.set()` **determinate** — the exact call failing in CustomTkinter#2636 on Tk 9
- `CTkProgressBar.start()/stop()` indeterminate animation
- `CTkScrollableFrame` with 25 children + canvas scrolling (canvas `delete` was the failing
  command in #2636)
- `CTkSwitch` + `set_appearance_mode()` round-trip dark → light → dark (forces full re-render)
- `ttk.Treeview` "clam" restyle with headings, tags and row mutation
- worker thread → `queue.Queue` → `after()` polling (our actual batch pattern)
- virtual-event round-trip (probe for CPython gh-141237, which is closed/fixed in 3.14.7)
- drag & drop import (`tkinterdnd2`), responsive grid-weight resizing, entry/option-menu/
  combobox/segmented/tabview/slider state round-trips

New windows were also requested twice (980x640 → 1240x760) to confirm the content area
expands rather than the sidebar.

### 2. PDF toolchain — `smoke_pdf.py` (**6/6 checks pass**)
fpdf2 sample generation, pdfplumber text extraction, pdfplumber positioned words
(the fallback engine needs geometry), pypdfium2 render at 200 DPI (1654x2339 A4),
Pillow reload, and image-only PDF detection returning no text layer (scan routing).

### 3. Packaging — `smoke_build.py` (**frozen verdict PASS**)
`PyInstaller --noconfirm --onedir --windowed` → frozen `SmokeApp.exe --auto` exited `0`
with 21 checks / 0 fatal / 0 advisory, having executed inside the bundle:

- pdfplumber extraction from the *bundled* sample PDF
- pypdfium2 rasterisation + PNG write from the frozen layout
- the full 19-check GUI suite, including a real Tk window

## Two defects found and the fixes that Phase 1+ must carry

### A. `pypdfium2` 5.x native payload is invisible to PyInstaller
pypdfium2 5.x moved the binary into a **separate distribution**: `pypdfium2_raw/pdfium.dll`,
loaded by `pypdfium2_raw/bindings.py` via
`ctypes.CDLL(Path(__file__).parent / "pdfium.dll")`.
PyInstaller's bundled hook only collects `pypdfium2/version.json`, and native libraries are
otherwise flattened into `_internal/`, which breaks that lookup (and `pdfplumber` imports
`pypdfium2` at import time, so a Lite build dies at startup).

**Fix (implemented in `_smoke/smoke_build.py::native_payload_args`, to be reused by every
`build_installer.py`):** add native payloads as *data* with a package-relative destination
so the frozen tree mirrors the installed tree:

```
--add-data "<site-packages>\pypdfium2_raw\pdfium.dll;pypdfium2_raw"
--add-data "<site-packages>\pypdfium2_raw\version.json;pypdfium2_raw"
--add-data "<site-packages>\pypdfium2\version.json;pypdfium2"
```

### B. `CTkImage` cannot be resized through `configure()`
`CTkImage.configure()` calls `_check_images()` after **each** keyword, so setting
`light_image` (or `dark_image`) while the other still holds the old size raises
`ValueError: light_image size (480, 300) must be the same as dark_image size (240, 150)`.

**Consequence for Product 3:** the preview panel must swap images by constructing a **new**
`CTkImage` (constructor validates only after both are assigned). Zoom/rotate/page-change
must never mutate an existing instance's image or size. Recorded as a regression test
(`CTkImage resize-via-configure quirk`).

## Residual risks carried into the products

1. Model weights are far too large to embed → first-run download to
   `%LOCALAPPDATA%\ZeroCloudSuite\models` with sha256 verification (Phase 2/3).
2. `llama-cpp-python` will be installed from abetlen's prebuilt wheel indexes
   (`/whl/cpu`, `/whl/cu124`) because **no C++ compiler/cmake exists on this machine**.
3. Product 1 is limited to PDFs with a text layer — no OCR engine is installed, so scans are
   detected and routed to Product 3 rather than silently returning blank fields.
4. Builds are unsigned; Windows SmartScreen will warn on first run.
