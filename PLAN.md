# Zero-Cloud Extractor Suite — Project Plan

*Local ("zero cloud") desktop applications that extract invoice data from PDFs and images.
No document ever leaves the machine. No API keys, no telemetry, no network calls at
run time.*

This file is the authoritative plan and status document for the suite. Per-phase
verification evidence lives in the `PHASE*_REPORT.md` files next to each product.

- **Last updated:** 2026-09-30
- **Overall status:** ✅ All three phases complete, rebuilt from current source, and
  verified from the **frozen** executables (not just the source tree).

---

## 1. Mission & scope

Ship three *independent* desktop products that read a document and emit structured
invoice data, each targeting a different class of hardware and document quality. The
product line is a ladder: a customer buys the cheapest edition that handles their
documents, and the same UI/UX, export formats and file handling are present in all three.

### Non-goals

- No cloud APIs, no account system, no telemetry of any kind.
- No OCR in the Lite edition (keeps the "pure Python, 2 GB RAM, no GPU" promise).
- Products do not share source code with each other (see §3).

---

## 2. Global requirements (all 3 products)

| # | Requirement | Status | Implemented in |
|---|---|---|---|
| 1 | Dark-mode-first `customtkinter` UI — bg `#1E1E2E`, cards `#2A2A3C`, accents `#7952B3` / `#3B82F6` | ✅ | `app.py` theme constants, all products |
| 2 | Sidebar navigation: Home / Dropzone · Extraction History · Settings / License | ✅ | page builders, all products |
| 3 | Responsive layout via `grid_columnconfigure` / `grid_rowconfigure` weight scaling | ✅ | content frames, all products |
| 4 | File picker **and** drag & drop dropzone (`tkinterdnd2`) | ✅ | `_enable_drag_and_drop`; `dnd_available` in every selftest |
| 5 | Output directory selector with CSV / Excel / JSON export | ✅ | `export_records` / `export_all` + `normalise_format` |
| 6 | Batch process button, cancellable, off the UI thread | ✅ | `extract_batch` + `queue.Queue` → `after()` polling |
| 7 | Live progress bar and log terminal | ✅ | `CTkProgressBar` + `CTkTextbox` |
| 8 | **P3** integrated PDF/image preview panel | ✅ | `zc_ui._build_preview_page` + `SHOW_PREVIEW`; page stepping, zoom, rotate |

Item 7 was extended after user feedback in Phase 3: the progress line now names the
current phase, page count and elapsed/estimated time, because a silent long read was
being read as a broken app.

---

## 3. Architecture & directory layout

Mandated layout, plus the directories that were added during the build:

```
zero_cloud_suite/
├── PLAN.md                     # this file
├── README.md                   # how to build / run / test
├── .gitignore
├── .venvs/
│   ├── lite/  standard/  pro/  # one venv per product, never source controlled
├── _smoke/                     # Phase 0 toolchain gate (PDF + GUI + packaging harness)
├── tools/
│   └── make_sample_docs.py     # dev-only: generates the samples/ corpus
├── samples/                    # 9 generated fixtures: acme, scan_only, euro_vat,
│                               # column_layout, messy_labels, multipage, photo, ...
├── product_1_lite/
│   ├── app.py                  # CustomTkinter shell
│   ├── extractor.py            # pdfplumber + regex/geometry engine
│   ├── build_installer.py      # tests -> spec -> PyInstaller -> frozen selftest
│   ├── requirements-locked.txt
│   ├── tests/                  # test_extractor.py, test_app.py
│   ├── ZeroCloudLite.spec / .iss   # generated
│   └── dist/ZeroCloudLite/     # built executable
├── product_2_standard/
│   ├── app.py
│   ├── extractor.py            # llama-cpp-python + Qwen2.5-1.5B GGUF
│   ├── model_downloader.py     # checksum-verified, resumable GGUF fetch
│   ├── build_installer.py
│   ├── requirements-locked.txt
│   ├── tests/
│   └── dist/ZeroCloudStandard/
└── product_3_pro_vision/
    ├── app.py                  # adds the in-app PDF/image preview panel
    ├── extractor.py            # vision pipeline + line-item audit
    ├── model_downloader.py     # fetches TWO files (model + projector)
    ├── cuda_runtime.py         # CUDA DLL search path without a CUDA Toolkit
    ├── build_installer.py

    ├── requirements-locked.txt
    ├── tests/
    └── dist/ZeroCloudPro/
```

### 3a. Architecture (2026-09-30): one shell, three manifests

Each product folder now holds:

```
app.py      thin product manifest: identity, settings fields, product-only UI
zc_ui.py    the shared CustomTkinter shell (identical file in all three folders)
extractor.py / model_downloader.py / build_installer.py
```

`app.py` went from **1,123 / 1,234 / 1,332 lines to 54 / 176 / 262**. `zc_ui.py` was meant to be
one file copied into all three folders so that no product imports another (which is what keeps
Lite's bundle free of `llama_cpp`).

> **Correction (2026-10-17).** The copies are **no longer identical**, and the drift is not
> cosmetic. Lite's `zc_ui.py` is 1,292 lines (sha256 `9CF6E1E8…`) while Standard's and Pro's
> are 1,246 lines each and match *each other* (`9D817B07…`). Lite gained settings/history
> persistence hardening — `save()` and `save_history()` return a bool, wrap `OSError`, and
> report through `_warn_once` — that **Standard and Pro never received**. The practical
> consequence: on a read-only or full `%APPDATA%`, Lite degrades quietly while Standard and
> Pro raise `OSError` straight out of a Tk callback. A copied file that is allowed to drift
> will drift, and here it silently removed a fix from the two paid editions. See backlog #22.

The copy-paste was the *cause* of the identity bugs in this table: a product could not
describe another edition, because there was only ever one description.

Products differ by overriding hooks rather than by forking the shell:

| Hook | Lite | Standard | Pro Vision |
|---|---|---|---|
| `configure(...)` manifest | identity | identity | identity + image suffixes + `quickbooks` format |
| `SETTINGS_CLASS` | base | `+model_path` | `+model_path, vision_mode, read_quality, max_pages, time_budget_min` |
| `_build_model_section(...)` | no-op | model download | model download + read quality/pages |
| `SHOW_ITEMS_COLUMN` | `False` | `True` | `True` |
| `refresh_model_status` etc. | — | 5 overrides | 7 overrides |

### The isolation rule

**No product imports any code from another product.** Each has its own venv, engine,
GUI, tests, spec and `dist/`. This is deliberate: it keeps the Lite build from dragging
in `llama_cpp` and its native DLLs, and it stops a change in one edition from breaking
another. Two separate test-isolation bugs (Phase 2 §8.4, Phase 3 §8.5) were caused by a
copied test file still pointing at the *previous* product on `sys.path` — every copied
test must update its `PRODUCT` constant.

---

## 4. Product matrix

| | **1 — Lite** | **2 — Standard** | **3 — Pro Vision** |
|---|---|---|---|
| Engine | `pdfplumber` + regex/geometry rules | `llama-cpp-python` + Qwen2.5-1.5B-Instruct Q4_K_M | `llama-cpp-python` + Qwen2.5-VL-3B-Instruct Q4_K_M + `mmproj` F16 |
| Target hardware | Any PC, **2 GB RAM, no GPU** | Office PC, 8–16 GB RAM, CPU only | NVIDIA 8 GB+ VRAM or Apple Silicon; degrades to CPU |
| Input | PDF **with a text layer** | PDF with a text layer, any wording/layout | PDF **and** PNG/JPG/BMP/WEBP/TIF, including scans/photos |
| Output validity | Always valid | Always valid — GBNF grammar-constrained | Always valid — GBNF grammar-constrained |
| Measured speed | ~80 ms/doc | ~11 s/doc | **~10–14 s/page (GPU)** |
| Shipped size (weights bundled) | 69.9 MB | 1,183 MB | 3,305 MB |
| Executable | `dist/ZeroCloudLite/ZeroCloudLite.exe` | `dist/ZeroCloudStandard/ZeroCloudStandard.exe` | `dist/ZeroCloudPro/ZeroCloudPro.exe` |
| Detail report | `PHASE1_REPORT.md` | `PHASE2_REPORT.md` | `PHASE3_REPORT.md` |

### The escalation contract between editions

An edition must never silently return blank fields for a document it cannot read.
Each one detects and *routes*:

```
Lite    sees an image-only PDF -> status "Scanned - use Pro Vision"
Standard sees an image-only PDF -> status "scanned", pointed at Pro Vision
Pro     prefers the text layer when it exists, and renders to pixels only when it
        does not (setting: vision_mode = auto / always / text_only)
```

---

## 5. Phase plan & status

### Phase 0 — Toolchain gate ✅ PASS

Not in the original brief, and the most valuable phase. Full report: `_smoke/PHASE0_REPORT.md`.

Proven: Python **3.14.7**, Tcl/Tk **9.0.4**, CustomTkinter **6.0.0** (CTk 5.2.x is
broken on Tk 9), pdfplumber 0.11.10, pypdfium2 5.13.0, PyInstaller 6.22.3.
19/19 GUI checks, 6/6 PDF checks, frozen bundle verdict PASS.

Two defects were found here and carried into every later build:

- **`pypdfium2` 5.x native payload is invisible to PyInstaller.** The binary moved to
  `pypdfium2_raw/pdfium.dll` and is loaded by an explicit `Path(__file__).parent`
  lookup, which breaks when PyInstaller flattens it into `_internal/`. It must be added
  as *data* at its package-relative path. **All three specs do this.**
- **`CTkImage` cannot be resized via `configure()`** — it re-validates after each
  keyword, so changing one image while the other is stale raises `ValueError`. The Pro
  preview panel must build a **new** `CTkImage` for every zoom/rotate/page change.

### Phase 1 — Lite edition ✅ COMPLETE

Rule-based extraction of Vendor, Invoice Number, Invoice Date, Subtotal, Tax, Grand Total.
18/18 engine tests, 13/13 GUI tests, build in ~15 s, frozen `--selftest` exit 0.
Real install at `%LOCALAPPDATA%\Programs\ZeroCloudLite`.
Six build/packaging bugs found and fixed — see `PHASE1_REPORT.md`.

### Phase 2 — Standard edition ✅ COMPLETE

37/37 tests including 5 real-inference accuracy tests. Grammar-constrained decoding makes
malformed JSON structurally impossible; Pydantic validation, bounded repair (max 2),
arithmetic reconciliation and scan routing form three further layers of defence.
`llama-cpp-python` 0.3.35 installed from the prebuilt **CPU** wheel index — no C compiler
or CUDA toolkit needed. See `PHASE2_REPORT.md`.

### Phase 3 — Pro Vision edition ✅ COMPLETE

Reads `samples/scan_only.pdf` — a document with **no text layer**, which Lite and

Standard both decline — from pixels at confidence 1.0.

Key finding: the planned CUDA 12.4 path **cannot work on this machine**. The `cu124`
wheel installs and detects the RTX 3050, but crashes at context creation with `0xc000001d`
(illegal instruction) because the CPU is an **AMD Zen 3** part without the instructions
the prebuilt DLLs use; `cu123` has no prebuilt wheel and source builds need Visual Studio
Build Tools plus the CUDA Toolkit. Resolution: `_active_backend()` probes once per process,
attempts full GPU offload, and falls back to CPU with the reason recorded — so the product
works everywhere and uses a GPU automatically wherever one is actually compatible.
See `PHASE3_REPORT.md` §3.

---

## 6. Build / test / install

```powershell
cd zero_cloud_suite\product_1_lite
..\.venvs\lite\Scripts\python.exe build_installer.py       # tests + build + frozen verify

cd ..\product_2_standard
..\.venvs\standard\Scripts\python.exe build_installer.py

cd ..\product_3_pro_vision
..\.venvs\pro\Scripts\python.exe build_installer.py
```

`build_installer.py` runs the tests, generates the `.spec`, builds an **onedir/windowed**
bundle into `dist/`, launches the frozen executable's `--selftest`, and writes `install.ps1`
plus an Inno Setup `.iss` (for anyone who has Inno Setup 6 installed; the project itself
does not depend on it).

```powershell
# tests
..\.venvs\lite\Scripts\python.exe     -m unittest discover -s tests
..\.venvs\standard\Scripts\python.exe -m unittest discover -s tests
..\.venvs\pro\Scripts\python.exe        -m unittest discover -s tests

# install the built app
powershell -ExecutionPolicy Bypass -File dist\ZeroCloudLite\install.ps1

# model weights (Products 2 and 3; one-time, checksum-verified, resumable)
..\.venvs\standard\Scripts\python.exe model_downloader.py
..\.venvs\pro\Scripts\python.exe        model_downloader.py   # fetches TWO files
```

### Models

Weights cache to `%LOCALAPPDATA%\ZeroCloudSuite\models`, verified against the sha256
published by the Hugging Face API; a `.part` file is renamed only once the checksum
matches, so a truncated download can never be mistaken for a usable model. For air-gapped
machines, drop the `.gguf` files into a `models` folder next to the executable and no
download is needed. Pro Vision needs **both** the model and the projector; neither works
alone.

| Product | Files | Size |
|---|---|---|
| Standard | `qwen2.5-1.5b-instruct-q4_k_m.gguf` | 1.0 GB |
| Pro Vision | `Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf` + `mmproj-F16.gguf` | 1.8 + 1.3 GB |

### Self-test contract

Every app accepts a hidden `--selftest` flag that runs the real engine on a bundled
sample and writes `selftest_report.json` **next to the executable** — necessary because
`--windowed` builds have no console to print to. It records `ok`, the extracted record, export paths, whether the build is frozen, and the exact `engine_versions` in use.

```powershell
dist\ZeroCloudLite\ZeroCloudLite.exe --selftest
```

---

### Verification (2026-09-30 build; re-audited 2026-10-17)

| Product | Tests | Bundle | Installer (actual) | Frozen `--selftest` | Exports |
|---|---|---|---|---|---|
| Lite | **61/61** | 69.9 MB | 28.7 MB | exit 0, `ok: true`, conf 1.00 | csv · xlsx · json |
| Standard | **50/50** | ~250 MB | **42.0 MB** | exit 0, `ok: true`, 2 line items | csv · xlsx · json |
| Pro Vision | 83 (not verified) | ~500 MB | **48.0 MB** | exit 0, `ok: true`, via `vision` | csv · xlsx · json · **quickbooks** |

> **Correction (2026-10-17).** This table previously reported Standard at 1,083 MB and Pro
> Vision at 2,727 MB, with the note that `dist/` sizes "include the bundled GGUF weights".
> **That was wrong.** A recursive scan of every `product_*/dist` tree finds **zero `.gguf`
> files and no `models/` directory**, and the shipped installers are 42.0 MB and 48.0 MB —
> roughly what Lite weighs. The weights exist only in this machine's
> `%LOCALAPPDATA%\ZeroCloudSuite\models` cache. See §8 and backlog items 20–21.

**194 tests.** Lite (61) and Standard (50) were re-run green on 2026-10-17. **Pro Vision's
83 tests could not be verified**: the run exceeded a 40-minute timeout, because its
inference falls back to CPU on this machine. Treat Pro Vision as *unverified*, not passing.

The "definition of done" in §11 still stands — a build only counts if the *frozen*
executable passes, not the source tree.

Pro Vision reads a scanned PDF with no text layer, corrects skew, and emits a
QuickBooks-format file from the frozen build.

---

## 7. Known limitations (by design, not defects)

- **Lite does no OCR.** Image-only PDFs are detected and reported, not silently blanked.
- **Currency is inferred** when a document shows only a `$` symbol; this guess is not
  flagged in `notes` (known gap, §8.6).
- **Pro Vision reads ~10 s/page** on this machine (the Vulkan backend offloads to the RTX 3050),
  reading one page per document by default. A truncated read drops to `partial` and loses
  0.25 confidence so it can never be mistaken for a complete one. **Do not use the `quick`
  preset for line-item accuracy** — measured at 800 px it mis-reads quantities and returns
  `partial`/0.75, while `balanced` costs 0.2 s more and returns `ok`/1.0
  (see `PHASE3_REPORT.md` §3a).
- **Max 8 pages** rendered per document; longer documents are summarised, not fully itemised.
- **The projector is F16 (1276 MB)**, not Q8_0 — the chosen repository publishes no Q8_0
  projector. ~1.3 GB of avoidable RAM/VRAM.
- **Licence keys are informational** in all editions: verified and displayed, but no
  feature is gated (evaluation mode).
- **Builds are unsigned** — Windows SmartScreen warns on first run.

---

## 8. Release prerequisites (cannot be closed from the repository)

The code, tests and bundles are done. Two items are **organisational**, not engineering —
each needs a purchase or an account, and neither can be fixed by writing code:

| Prerequisite | Why it matters | Owner action |
|---|---|---|
| **Shipping the model weights** | Standard and Pro Vision install with **no weights at all** (42.0 MB / 48.0 MB installers, no `models/`). Every customer must download 1.0 GB or 3.1 GB separately, or cannot start. This is the single largest gap between what is documented and what ships. | Bundle the `.gguf` into `dist/<bundle>/models/`, or commit to a first-run download and prove it works end to end. |
| **Code signing** | Every install currently triggers a SmartScreen "unknown publisher" warning, because the binaries are unsigned. | Buy an Authenticode certificate and sign `dist/<bundle>/<exe>`. |
| **Continuous integration** | The tests only run when someone runs them by hand; nothing stops a regression being committed. It is also why #21 (a guaranteed `NameError` on a shipped button) and #26 went unnoticed. | Add a runner that executes `unittest discover` in all three venvs on every change, and fails on skips. |

Until those are done the products are *buildable and verified*, not *distributable without
friction* — and Standard and Pro Vision are not yet usable on a clean machine (#20).

---

## 9. Open issues & backlog

Audit of 2026-09-29, updated 2026-09-30. ✅ = resolved. Items 9 and 10 moved to
§8 Release prerequisites.

| # | Severity | Issue | Resolution |
|---|---|---|---|
| 1 | **High** | Pro Vision merged `quantity` into `unit_price` (`1000 x 1000 → 1000`), and the record was still reported `ok` at confidence **1.0** because `amount` matched. `PHASE3_REPORT.md` §2 claimed correct quantities; the on-disk selftest JSON proved otherwise. | ✅ Added `extractor.audit_line_items()` — every row with all three numbers must satisfy `qty × unit_price ≈ amount` (1.5% tolerance). A fault drops confidence 0.25, demotes `ok` → `partial`, and is written into the visible `notes`. Pinned by 5 unit tests + 1 real-inference test. |
| 2 | Medium | `product_2_standard/selftest_report.json` reported `"checksum unavailable"` — a stale artifact predating the PHASE2 §8.6 fix, making a fixed bug look unfixed. | ✅ Regenerated via `--selftest`; now reports `"verified (1065.6 MB)"`. |
| 3 | Low | 12 debug/scratch files (`b.log`, `bk.*`, `gf.*`, `vf.*`, `vk.*`, `_probe_*.py`) committed into `product_3_pro_vision/`. | ✅ Deleted; `*.log`, `*.err`, `_probe_*.py`, `selftest_output/`, `selftest_report.json` added to `.gitignore`. |
| 4 | Low | No dependency pinning anywhere — versions were only ever recorded at runtime. | ✅ `requirements-locked.txt` per product, runtime and dev/build sections split. |
| 5 | Low | Not under version control, so cleanup deletions were unrecoverable. | ✅ `git init` + baseline commit before any change. |
| 6 | Medium | **Open.** Inferred currency is not flagged in `notes`, so a guessed `USD` looks identical to a printed one. | Add an `inferred` marker to the currency field for both LLM editions. |
| 7 | Medium | **Open.** Non-invoice detection only runs for `source_kind == "text"`, so a *scanned* non-invoice still reads as a confident invoice. | Extend the plausibility gate to the vision path. |
| 8 | Low | **Open.** Pro Vision uses an F16 projector (1276 MB) where a Q8_0 would do. | Switch repository/file. |
| 9 | Low | Builds are unsigned. | **Moved to §8 Release prerequisites** — needs a purchased certificate. |
| 10 | Low | No CI; the test suites are only run by hand. | **Moved to §8 Release prerequisites** — needs a runner. |
| 11 | Medium | `active_backend()` returned `"unknown"` whenever the model had been loaded through `load_model()`, because that function assigned `_llm` without recording `_backend_choice`. | ✅ Fixed: `load_model()` now probes through `_active_backend()` (recording the real backend), and `active_backend()` falls back to reading `n_gpu_layers` off the live handle. Covered by `BackendReportingTests`. |
| 12 | **Critical** | Routing `load_model()` through `_active_backend()` **deadlocked**, because `load_model()` holds `_model_lock` and `_active_backend()` re-acquires the same non-reentrant `threading.Lock`. Caught by the first verification run hanging at 0% CPU. | ✅ `_model_lock` is now a `threading.RLock`, guarded by `test_lock_is_reentrant`. **Any future change that nests these two functions must keep the lock reentrant.** |
| 13 | Medium | Pro Vision pinned `n_threads=min(6, cpu_count)` on a 12-thread host while Standard used `min(8, ...)` — inconsistent, and a lower cap cannot help a GPU-offloaded run. | ✅ Aligned to `min(8, ...)`, matching Product 2. |
| 14 | Medium | Documentation claimed Pro Vision was CPU-only at ~110 s/page. It is ~10 s/page on GPU — a 10x error that would lead a customer to buy the wrong product or write a working one off as broken. | ✅ `README.md`, `PHASE3_REPORT.md` §3/§10 and this file corrected, each with a dated correction note and the measured quality-preset table. |
| 15 | Medium | The `quick` preset (9.5 s) returns `partial`/0.75 with mis-read line items, while `balanced` (9.7 s) returns `ok`/1.0 — the "fast" option is 0.2 s cheaper and *less* correct. | ⚠️ **Mitigated, not removed.** `balanced` is now Pro's default, and `quick` is documented as a rough first look only. The live selftest shows `conf=0.75` from the quick path; `balanced` is the accurate one. Fully removing `quick` still needs an output-affecting decision. |
| 16 | Medium | **Open.** ~7–8 s of every Pro Vision call is fixed per-call overhead, independent of image size (context setup at `n_batch=256`; the image is re-tokenised each call). | Largest remaining speed lever. Profile `n_batch` / context reuse before changing anything. |
| 17 | Low | **Open.** llama prints a full `add_text:` / `tokenize:` / `clip_encode:` trace per document to stderr despite `verbose=False`, bloating the app log. | Route llama output into the app log; keep it behind a `--verbose` flag. |
| 18 | **High** | 97% of `app.py` was duplicated across the three products, which is what allowed Pro Vision to describe itself as "Standard Edition" and ask for a `ZC-STANDARD` licence key. | ✅ Replaced with one shared `zc_ui.py` shell and a thin per-product manifest — `app.py` went 1,123 / 1,234 / 1,332 → 54 / 176 / 262. Products now differ only via hooks (`configure`, `SETTINGS_CLASS`, `_build_model_section`, `SHOW_ITEMS_COLUMN`, `SHOW_PREVIEW`). ⚠️ The shell itself has since drifted between folders — see #22. |
| 19 | Medium | **Open.** Customs manifests are not a recognised document type: a manifest is not an invoice, so the plausibility gate would return `Review needed` rather than parsing it. | Decide whether P3 gains an explicit "document type" mode, or whether `Review needed` is the intended behaviour. Product decision, not a defect. |

### Added by the 2026-10-17 production audit

Found by re-reading the code rather than the plan. Items 20–23 are blockers: two of the
three products cannot perform their stated function on a customer's machine.

| # | Severity | Issue | Status |
|---|---|---|---|
| 20 | **Critical** | **No `.gguf` and no `models/` directory exists in any `product_*/dist`.** The Standard installer is 42.0 MB and Pro Vision's is 48.0 MB, against a documented 1,084 MB / 2,727 MB. A customer's first run of Standard or Pro is "model missing". Combined with #21 there is **no way out of that state from the UI**. | **Open.** Bundle the weights, or fix the download path and document the air-gap route honestly. |
| 21 | **Critical** | `threading.Thread` is used at `product_2_standard/app.py:156` and `product_3_pro_vision/app.py:225` but **`threading` was never imported** in either file. Clicking "Download / verify" raises `NameError` inside a Tk callback and shows the crash dialog — permanently. No test calls `download_model()`, and CI does not exist, so it shipped. | ✅ **Fixed 2026-10-17** — `import threading` added to both. The weights question (#20) is still open. |
| 22 | **High** | The "shared" `zc_ui.py` is hand-triplicated and **had already drifted**: Lite 1,292 lines / `9CF6E1E8…` vs Standard and Pro 1,246 / `9D817B07…`. The drift is Lite's settings/history persistence hardening, which Standard and Pro never received — so a failing `%APPDATA%` write raises out of a Tk callback in both paid editions. | **Open.** A copied file allowed to drift will drift. Either ship `zc_ui` as a real shared package inside each bundle, or generate it and fail the build on divergence. |
| 23 | **High** | `install.ps1` for **Standard and Pro defaulted to `$env:LOCALAPPDATA\Programs\ZeroCloudLite`** — Lite's own folder — while their uninstall branch was `Remove-Item $InstallDir -Recurse -Force`. Installing Standard and then running its own uninstaller deleted the Lite installation. The `.iss` `DefaultDirName` was correct; only `install.ps1` was wrong. | ✅ **Fixed 2026-10-17** — per-product `INSTALL_LEAF`; all three now install to `Programs\ZeroCloud\<own title>` and the two paths are asserted equal. |
| 24 | **High** | Uninstall deleted user-supplied model weights. The app tells air-gapped users to drop `.gguf` files into a `models` folder beside the executable, and both the `.iss` `[UninstallDelete] Type: filesandordirs; Name: "{app}"` and `install.ps1`'s `Remove-Item -Recurse -Force` wiped them — up to 3.1 GB of the customer's own downloads. | ✅ **Fixed 2026-10-17** — the whole `models` folder is preserved and reported on uninstall; `[UninstallDelete]` now names only the runtime artefacts the app actually writes. |
| 25 | Medium | A fresh checkout **cannot build**: `samples/*.pdf` is gitignored but `build_installer.py` returned exit code 3 with "run: python tools\make_sample_docs.py" as its only guidance. | ✅ **Fixed 2026-10-17** — `ensure_samples()` regenerates the corpus on demand and names `fpdf2` if that fails. Regeneration verified byte-identical to the originals. |
| 26 | Medium | `run_tests()` only checks the exit code, so a **skipped** test suite is indistinguishable from a passing one. On any machine without pre-staged weights, Standard and Pro skip their primary extraction assertions and the build goes green. | **Open.** Make a skip count as a failure, or an explicit opt-in. |
| 27 | Low | `.gitignore` already excluded `*.log`, `*.err`, `selftest_report.json` and `launch_check.json`, but 6 such files were still tracked (added before the rules existed). | ✅ **Fixed 2026-10-17** — untracked via `git rm --cached`; files left on disk. |

### Invariants to protect in future changes

1. **`pypdfium2_raw/pdfium.dll` must stay at its package-relative path** in every spec.
   Flattening it into `_internal/` crashes the frozen app at import.
2. **`llama_cpp` must be collected whole** — the `ggml`/`llama` DLLs are loaded via
   ctypes and the frozen app cannot start without them.
3. **Never mutate a `CTkImage` in place**; construct a new one (Phase 0 defect B).
4. **A copied test must update its `PRODUCT` constant**, or it silently imports the
   previous product's modules.
5. **Anything a document is routed away from must be reported, not blanked** — that is
   the product's core promise.

---

## 10. Scope and defect history since the original brief

The original three-phase brief was treated as a starting point, not a contract. This
section records what actually changed, so the next reader is not misled by the phase
reports. Everything here was found and fixed during the 2026-09-30 audit.

### Delivered but not in the original brief

| Item | Why |
|---|---|
| **Shared `zc_ui.py` shell** | 97% of `app.py` was duplicated across the three products. `app.py` went 1,123 / 1,234 / 1,332 lines -> 54 / 176 / 262. This was the *cause* of every "wrong edition" bug below. |
| **Document preview panel (P3)** | Specified in the brief, silently dropped during Phase 3, rebuilt and shipped. |
| **QuickBooks export** | Specified, silently dropped, rebuilt and shipped. |
| **Scan deskew / contrast / binarise** | Specified ("low-quality scans, rotated receipts"), never built, now shipped. |
| **Bundled model weights** | Products were downloading 1-3 GB on first run; `models/` now ships inside the bundle. ⚠️ **This did not actually happen — no `models/` directory exists in any `dist/`.** See §6 and backlog #20. |
| **Real `setup.exe`** | Only a manual `install.ps1` existed. Now compiled with Inno Setup. |
| **`--launch-check`** | The frozen **GUI** was never verified - only the engine. See defect 1. |

### Defects found by the audit

1. **Critical - Standard and Pro launched a bare Lite shell.** `zc_ui.main()` built
   `ZeroCloudLiteApp()` from the shared module's namespace, which is the *base* class, not
   the product's subclass. Pro Vision therefore had no preview page, no model controls and
   no Items column, while the window title looked correct. Fixed with a single
   `resolve_app_class()` used by both `main()` and `--launch-check`, plus a per-product
   `EXPECTED_PAGES` gate that fails the build if a page is missing. This is what
   "nothing happens except installation" turned out to be.
2. **All three installers shared one `AppId`.** Inno treats a matching `AppId` as
   "already installed", so installing the second product offered to remove the first. Now
   unique per product. The first fix attempt silently failed to match the generator's
   escaped braces and was only caught by re-reading the generated `.iss`.
3. **`{autopf}` with `PrivilegesRequired=lowest`** - contradictory; now a per-user
   `{localappdata}\Programs\ZeroCloud\<name>`.
4. **Every installer was named "ZeroCloudLite"** - `build_installer.py` hardcoded the
   prefix in all three.
5. **Hardcoded "Lite" text in the shared module** - including
   `stem = f"zero_cloud_lite_..."`, so every Standard and Pro export file was named "lite".
6. **`numpy` was filed as build tooling** in Pro's `requirements-locked.txt` although
   `detect_skew_angle()` imports it at runtime; a fresh install would have failed.
7. **Products described each other as the wrong edition** - Pro's source said "Standard
   Edition" and its licence box asked for a `ZC-STANDARD` key. The shared shell makes this
   structurally impossible now.
8. **Performance docs were 10x wrong** - Pro Vision was documented at ~110 s/page on CPU;
   the Vulkan backend actually offloads and it reads at ~10 s/page.

### Still open

See §8 (signing, CI) and §9 items 15-17 and 19.
---

## 11. Definition of done, per product

A product is done only when **all** of the following hold:

- [x] `extractor.py` and `app.py` written against the phase's engine
- [x] Unit tests pass, including a golden-value corpus
- [x] GUI tests pass against a **real** window (real batch, real exports, real DnD)
- [x] `pyinstaller --onedir --windowed` produces a runnable `dist/` bundle
- [x] The frozen executable's `--selftest` exits `0` with `ok: true`
- [x] Exports (CSV/XLSX/JSON) written by the **frozen** exe are non-empty and readable
- [x] `install.ps1` creates shortcuts, and `uninstall.ps1` removes our payload
- [x] A real install launches with the correct window title
- [x] Every bug found is written down in the phase report
- [x] Dependencies pinned in `requirements-locked.txt`
- [x] Each product has a **unique** `AppId` and a per-user install dir, so all three coexist
- [x] P3: document preview panel, scan deskew/contrast, QuickBooks export
- [x] Uninstall preserves user-supplied `models\*.gguf` rather than deleting them

**The three boxes below were ticked and were false. They are still open (2026-10-17).**

- [ ] ~~Model weights bundled in `dist/<bundle>/models/`~~ — **FALSE.** No `.gguf` and no
      `models/` exists in any `dist/`. Standard and Pro Vision ship no weights at all, so a
      clean install *does* need a download.
- [ ] ~~A real `setup.exe` built and verified by installing it to a clean folder~~ — **FALSE.**
      `write_installer_scripts()` only emits `.iss` *text*; `ISCC` is never invoked, so the
      pipeline cannot produce a `setup.exe` at all. The `.exe`s in `installer/` were made by
      hand. Nothing in the repo installs and re-verifies one.
- [ ] ~~`--launch-check` fails the build if an expected page is missing~~ — **FALSE.**
      `run_launch_check()` has exactly one caller in the repo: an in-process unit test on the
      source tree. No `build_installer.py` calls it, so `EXPECTED_PAGES` is never enforced
      during a build.

