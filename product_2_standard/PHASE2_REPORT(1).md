# Phase 2 Report - Zero-Cloud Standard Edition

**Status: COMPLETE - built, tested, packaged, installed and verified.**

Standard is a **separate product**: its own source tree (`product_2_standard/`), its own
virtualenv, its own engine, its own GUI and its own executable. It shares no GUI code with
Lite and imports nothing from `product_1_lite/`.

---

## 1. What Standard adds over Lite

| | Lite | Standard |
|---|---|---|
| Engine | Label regexes over the text layer | Qwen2.5-1.5B-Instruct (Q4_K_M GGUF) via `llama-cpp-python` |
| Understands odd wording | no | yes |
| Multi-page line items | no | yes |
| Output validity | always valid | **always valid** (GBNF grammar-constrained) |
| Model download | none | one-time, checksum-verified |
| Hardware | CPU | CPU (8 threads) |
| Measured speed | ~10 ms/doc | 4-11 s/doc |
| Bundle | 69.9 MB | 117.7 MB (+ 1.0 GB model, downloaded once) |

## 2. Reliability design

A 1.5B model is small, so output is defended in four independent layers:

1. **Grammar-constrained decoding.** `LlamaGrammar.from_json_schema(INVOICE_SCHEMA)`
   compiles the schema to GBNF, so the model *physically cannot* emit malformed JSON.
   This removes the dominant failure mode of small models.
2. **Pydantic validation + bounded repair.** A rejected response is re-prompted with the
   specific error, at most twice. Each repair lowers the confidence score.
3. **Arithmetic reconciliation.** A missing subtotal/tax/total is derived from the other
   two; disagreement between the three lowers confidence and is recorded in `notes`.
4. **Explicit scan routing.** Image-only PDFs return `scanned` and are pointed at Pro
   Vision rather than being fed empty text to the model.

Post-processing normalises numbers (`1.234,56` / `1,234.56` / `$99` all parse) and dates
(named months, `dd/mm/yyyy`, `mm/dd/yyyy` per the user's preference, ISO passthrough).

## 3. Environment decision

`llama-cpp-python` 0.3.35 installs from the prebuilt **CPU** wheel index - **no C compiler
or CUDA toolkit required**, which removes the single biggest risk in this phase:

```
pip install --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu llama-cpp-python
```

`llama_cpp/llama_grammar.py` imports only the standard library, so JSON-schema-constrained
decoding needs no `jsonschema` package either.

## 4. Model handling

`model_downloader.py` (stdlib only) resolves the authoritative sha256 from the Hugging
Face model API, caches it, and verifies after download. Interrupted transfers **resume**
via HTTP `Range`; a `.part` file is renamed only once the checksum matches, so a truncated
download can never be mistaken for a usable model.

- Repo: `Qwen/Qwen2.5-1.5B-Instruct-GGUF`, file `qwen2.5-1.5b-instruct-q4_k_m.gguf`
- Downloaded and verified: **1065.6 MB**, checksum confirmed
- Default location: `%LOCALAPPDATA%\ZeroCloudSuite\models`
- A `.gguf` in a `models` folder next to the executable is used instead, so the product
  can be deployed fully offline

## 5. Test results - 37/37 passing

```
python -m unittest discover -s tests      # 37 tests in 109 s
```

- **Engine (23)**: chunking, number/date normalisation, JSON parsing, reconciliation,
  scoring, grammar construction, scan routing, error handling, all three exports, cancel.
- **GUI (14)**: real window, queue, batch, exports, history, settings, licence, DnD.
- **Accuracy (5, real inference)**: clean invoice, synonym labels, totals on a second
  page, line-item extraction, and the end-to-end self-test.

Measured accuracy on the corpus: all six header fields correct on the clean and
synonym-label invoices, 0 repairs, 2/2 line items on the itemised invoice.

## 6. Packaging

```
python build_installer.py
```

- PyInstaller **onedir**, windowed: `dist/ZeroCloudStandard` = **117.7 MB**
- `llama_cpp` is collected whole so the `ggml`/`llama` DLLs travel with the bundle - the
  frozen app loads them through ctypes and cannot start without them
- `pypdfium2_raw/pdfium.dll` is kept under its package-relative path (flattening it into
  `_internal/` crashes the frozen import)
- Frozen `--selftest` exits **0** and extracts the bundled invoice correctly
- `install.ps1` + generated `.iss` (Inno Setup is not installed, so PowerShell is the
  delivery mechanism; the `.iss` is there for a future real `setup.exe`)

## 7. Installation verification

```
Installed to   %LOCALAPPDATA%\Programs\ZeroCloudStandard
--selftest     ok=True frozen=True python=3.14.7 dnd=True
extraction     vendor='ACME INDUSTRIAL SUPPLY' total=1375.0 USD conf=1.0 items=2 (12.1 s)
exports        csv=True xlsx=True json=True
GUI launch     window title "Zero-Cloud Standard 1.0.0 - local invoice extraction"
uninstall      dir removed cleanly; reinstall reproduces a working install
```

## 8. Bugs found and fixed during this phase

1. **`date_order` crash (would have hit any rewritten engine).** The GUI passed
   `date_order=` to `extract_batch`, but the LLM engine had no such parameter, so the
   worker thread raised and the batch silently produced **zero** records. Fixed by threading
   the preference through to date normalisation, where it disambiguates `03/04/2026`.
2. **3-letter month names never matched.** `MONTH_NAMES.get(key[:4])` on `"march"` yields
   `"marc"`, so only 4-letter names ("sept") worked. Replaced with progressive truncation.
3. **Settings page truncated.** Inserting the new Model section swallowed the licence,
   engine and data-folder sections into an unrelated method, so `selftest_status` and
   `dnd_status_label` were never created. Restored to `_build_settings_page`.
4. **Test isolation.** The copied `test_app.py` still pointed `PRODUCT` at `product_1_lite`,
   putting Lite's directory on `sys.path` and importing Lite's `app`/`extractor`.
5. **Stale one-file artifact (both products).** The build only cleared the onedir folder,
   leaving a 36.3 MB one-file EXE at the dist root. Both builders now prune root-level
   `.exe`/`.zip` leftovers and log what they removed.
6. **Misleading model status.** It reported "checksum unavailable" despite a cached hash;
   it now verifies against the cached sha256 and reports "verified".
7. Opaque timeouts: `run_queue` now dumps the app log on timeout, which is what made bug 1
   diagnosable.

## 9. Known limitations

- **Image-only PDFs are not supported by design** - reported as `scanned` and routed to
  Pro Vision.
- **Currency is inferred.** When a document shows only `$` or no code, the model often
  answers `USD`; this is a guess and is not flagged in `notes`.
- **Speed.** 4-11 s per invoice on CPU; a 100-document batch takes 10-20 minutes. The GUI
  stays responsive and cancellable throughout.
- **Licence keys are informational.** Standard verifies a key, but the app is usable
  without one (evaluation mode) - no feature is gated.
