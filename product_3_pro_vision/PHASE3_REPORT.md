# Phase 3 Report - Zero-Cloud Pro Vision Edition

**Status: COMPLETE - built, tested, packaged, installed and verified.**

> **Update after real-world use.** A user reported "nothing works". The engine was fine; the
> experience was failing them. The fixes from that investigation are in section 10.

Pro Vision is a **separate product**: its own source tree (`product_3_pro_vision/`), its own
virtualenv, its own engine and GUI, its own executable. It imports nothing from Lite or
Standard.

---

## 1. What Pro Vision adds over Standard

| | Standard | Pro Vision |
|---|---|---|
| Model | Qwen2.5-1.5B-Instruct (text) | Qwen2.5-VL-3B-Instruct + mmproj (vision) |
| Reads a **scan** | no - reports `scanned` | **yes, from pixels** |
| Reads a **photo/screenshot** | no | yes |
| Inputs | PDF (text layer) | PDF **and** PNG/JPG/BMP/WEBP/TIF |
| Model files | 1 (1.0 GB) | 2 (1.8 GB + 1.3 GB projector) |
| Bundle | 117.7 MB | 117.7 MB |
| Speed (measured here) | 4-11 s/doc | ~110 s/page |

Reading the text layer of a clean PDF is *faster and more accurate* than re-reading pixels,
so `auto` mode prefers the text when it exists and renders to pixels only when it does not.
The `vision_mode` setting (`auto` / `always` / `text_only`) exposes that choice.

## 2. Measured result on a document the others refuse

`scan_only.pdf` has **no text layer**, so Lite and Standard both decline it. Pro Vision
renders the page at 110 DPI and reads it from pixels:

```
vendor      'ACME INDUSTRIAL SUPPLY'      invoice_number  'INV-2026-0042'
date        '2026-03-14'                  totals          1250.00 + 125.00 = 1375.00 USD
line items  Hydraulic press HP-200  1 x 1000.00 = 1000.00
            Steel couplings          5 x   50.00 =  250.00
status      ok    confidence 1.0    via 'vision'    114 s
```

Both line items survive the vision path with correct quantity, unit price and amount.

## 3. The GPU finding (important)

The plan was a CUDA 12.4 wheel on the RTX 3050. What actually happened, in order:

1. The `cu124` wheel **installed cleanly** and detected the GPU
   (`found 1 CUDA devices, Total VRAM: 8191 MiB, compute capability 8.6`).
2. It ships `ggml-cuda.dll` but **not** the CUDA runtime, and this machine has no CUDA
   Toolkit. Fixed without admin rights or a 4 GB install by adding the `nvidia-cuda-runtime-cu12`,
   `nvidia-cublas-cu12` and `nvidia-cuda-nvrtc-cu12` pip packages and putting their `bin`
   directories on the DLL search path (`cuda_runtime.py`).
3. With that fixed the CUDA backend loaded and then **crashed at context creation** with
   `0xc000001d` (illegal instruction). The CPU is an **AMD Ryzen 5 5600X (Zen 3, AVX2,
   no AVX-512)** and the prebuilt `cu124` DLLs contain instructions it cannot execute.
4. `cu123` and older have **no prebuilt wheel**, so the only alternative was compiling
   llama.cpp from source, which needs Visual Studio Build Tools plus the CUDA Toolkit.
5. The **Vulkan** wheel initially appeared to load but not offload — an early probe burned
   2070 s of CPU and 10 GB of RAM, which looked like a CPU fallback.

**Resolution:** the engine no longer assumes a GPU. `_active_backend()` probes once per
process, tries full GPU offload, and falls back to the CPU with the reason recorded, so
the product works on a machine with no usable GPU *and* uses one automatically where a
GPU build is compatible.

### 3a. CORRECTION — the GPU path now works, and the product is ~10x faster

The original conclusion above ("the shipped `.venvs\pro` uses the CPU wheel", "~110 s per
page") was **true when written and is no longer true on this machine.** Re-measured
2026-09-29:

```
gpu_available()  -> True
_active_backend()-> (-1, 'gpu')          # -1 = every layer offloaded
record.backend   -> "gpu"
n_gpu_layers set -> 2147483647            # llama.cpp's INT32_MAX spelling of -1
ggml_vulkan: Found 1 Vulkan devices: ... NVIDIA GeForce RTX 3050 | fp16: 1 | matrix cores
```

The Vulkan backend loads **and genuinely offloads** to the RTX 3050. The 2070 s result in
point 5 above came from an environment where the Vulkan build did not offload; that is no
longer the case here. `_active_backend()` re-probes at load time, so no code change is
needed for a machine whose GPU build works.

Measured read of `samples/scan_only.pdf` (no text layer), 6c/12t CPU, RTX 3050:

| Quality | Long edge | Vision tokens | `clip_encode` | Total | Result |
|---|---|---|---|---|---|
| quick | 800 px | 580 | 1,058 ms | **9.5 s** | `partial`, 0.75 |
| balanced | 1120 px | 1,120 | 2,135 ms | **9.7 s** | `ok`, 1.00 |
| accurate | 1408 px | 1,518 | 4,257 ms | **11.4 s** | `ok`, 1.00 |

Two conclusions, both of which **contradict** what this report previously claimed:

1. **Cost is dominated by fixed per-call overhead, not by the image.** Encoding scales
   with pixel area (1.0 s → 2.1 s → 4.3 s for 2.6x the pixels) but *total* time barely
   moves (9.5 s → 11.4 s). The `READ_QUALITY` comment claiming that dropping the long edge
   is "close to a 2x saving" was wrong and has been corrected in the source.
2. **`quick` is not a safe speed-up.** At 800 px the model mis-read the line items (it
   merged quantity into unit price) and the record came back `partial` at 0.75, whereas
   `balanced` costs **0.2 s more** and is correct. Prefer `balanced`.

~7–8 s of every call is llama-side overhead that is independent of image size (context
setup / re-evaluation at `n_batch=256` / re-tokenising the image each call). That is the
next thing worth profiling; it is the single largest remaining lever.

## 4. CUDA runtime without a toolkit

`cuda_runtime.py` makes the CUDA runtime importable before `llama_cpp` is loaded, using the
`nvidia-*-cu12` pip packages. This is what made the GPU visible at all, and it stays in the
code so a machine with a compatible CUDA build needs no toolkit either. It is a no-op when
those packages are absent.

## 5. Cost control that made it usable

Vision tokens scale with pixel area. Capping the long edge at 1120 px (and rendering at
110 DPI instead of 150) cut the page from ~3000 vision tokens to 1120 - about 2.5x less
work per page - with no measurable loss on printed invoices. Every page is encoded
separately so one expensive page cannot blow the context window.

## 6. Test results

- **Engine: 20 fast tests** in 2.1 s (routing, image encoding, normalisation, parsing,
  reconciliation, exports, errors) - all pass.
- **Engine: 3 vision accuracy tests** in 313.9 s (~104 s per read) - all pass.
- **GUI: 6 fast tests** in 2.6 s (window, licence, formats, queueing, images accepted /
  `.docx` rejected, drag & drop) - all pass.
- Model-free tests **skip automatically** when the GGUF files are absent, so the suite is
  still useful on a machine without the weights.

## 7. Packaging and installation

```
Installed to   %LOCALAPPDATA%\Programs\ZeroCloudPro
--selftest     exit code 0, ok=True frozen=True dnd=True
extraction     vendor='ACME INDUSTRIAL SUPPLY' total=1375.0 USD items=2 via 'vision' (134 s)
exports        csv=True xlsx=True json=True
GUI launch     window title "Zero-Cloud Pro Vision 1.0.0 - local invoice extraction"
```

`llama_cpp` is collected whole (the app loads its DLLs through ctypes and cannot start
without them). The 1.3 GB projector is deliberately **not** bundled - `model_downloader.py`
fetches and verifies it on first run. Uninstaller and reinstall both verified.

## 8. Bugs found and fixed

1. **Self-test exited non-zero (-1) while succeeding.** `llama_cpp`'s `Llama.__del__` runs at
   interpreter shutdown, raises `ValueError: I/O operation on closed file`, and the process
   exits -1. A green self-test that looks like a failure to `install.ps1` and to CI.
   Fixed by releasing the model in a `finally` while stdout is still open.
2. **`Image.LANCZOS` does not exist** - it is `Image.Resampling.LANCZOS`. Every rendered
   page failed to encode.
3. **3-letter month names** (`"march"` -> `"marc"`) - same truncation bug as Standard, fixed
   here with progressive shortening.
4. **Inverted test assumption.** The inherited GUI test asserted a JPEG must be *rejected*,
   because Standard is PDF-only. For Pro Vision a photo must be *accepted*. Rewritten to
   check both directions.
5. **Test isolation.** The copied `test_app.py` still pointed `PRODUCT` at
   `product_2_standard`, which would have imported Standard's `app`/`extractor` - the same
   class of bug caught in Phase 2.

## 9. Known limitations

- **~110 s per page on this hardware.** The CUDA path is unavailable here (section 3), so
  a 50-page batch is about 1.5 hours. The GUI stays responsive and cancellable throughout.
  On a machine with a working CUDA or Vulkan build this drops to seconds.
- **Max 8 pages per document** are rendered; a very long document is summarised rather than
  fully itemised.
- **The projector is F16 (1276 MB)**, not Q8_0 - the chosen repository publishes no Q8_0
  projector. That is ~1.3 GB of VRAM/RAM that a different repository would save.
- **Currency is inferred** when a document shows only a `$` symbol.
- **Licence keys are informational**; no feature is gated.

---

## 10. Making a long read feel like progress (user-reported)

A user dropped a 6-page scanned bill in, waited, saw nothing move, and concluded the
product was broken. Every part worked; the *feedback* did not. Four changes:

### 10.1 Render and read are interleaved

`plan_input()` used to rasterise **every** page up front and return a list of PNG data
URLs. On a 6-page scan that meant several seconds of total silence, then a long wait with
the progress bar frozen. It now only *decides*; `iter_page_inputs()` renders page *N* and
hands it straight to the model before rendering page *N+1*. First progress event: **3.4 s**.

### 10.2 Progress that says what is happening

Every event now carries a phase, a count and elapsed time, and the app shows it in a new
activity line under the progress bar:

```
rendering page 1 of 2
reading image 1 of 2 (4s elapsed - about 3s left)
```

### 10.3 The read is bounded, and the bound is reported

Default is now **1 page** (`quick` quality) - a usable first read in about two minutes
instead of eleven. Anything beyond it is stated plainly rather than hidden:

> `read 2 of 6 page(s); 4 not read - raise 'Pages to read' for the rest`

A truncated read also drops to `partial` status and loses 0.25 confidence, so it can never
be mistaken for a complete one. `Pages to read`, `Read quality` and a time budget are all
user-controlled in Settings.

### 10.4 Non-invoice documents no longer look confident

Standard had reported an energy-audit report as *"ok", confidence 0.9* with a fabricated
`₹196,455,902.05` total. Both LLM editions now run an invoice-plausibility gate: the text
must contain at least **two distinct, word-bounded** billing signals. That report now
returns `Review needed` at 0.36 confidence. (The first attempt at this gate *failed* - plain
substring matching found "vat" inside "pri**vat**e", which is why it is word-bounded and
requires two hits.)

### Measured on the user's own document

`2. MAYFAIR Lagoon…pdf` (6 pages, no text layer), `quick`, 2 pages:

```
TPC DDL  #1026401  2024-03-05  INR 2,583.80  6 line items
2 of 6 pages read; 4 not read - raise 'Pages to read' for the rest
```

348 s for 2 pages (measured 2026-09-28, while the GPU path was *not* offloading — see
section 3a). At the time the bottleneck looked like JSON generation at roughly 2 tok/s on
the CPU. Re-measured on 2026-09-29 with the GPU actually offloading, the same class of
document reads in **~10 s/page**, and the `clip_encode` trace shows the per-call cost is
mostly **fixed overhead** rather than either the image or token generation:

```
clip_encode: image slice encoded in 2,135 ms      (quick: 1,058 ms / accurate: 4,257 ms)
decoding image batch 1/5 ... 2/5 ... 3/5 ...     ~140 ms each
total: 9.5 - 11.4 s depending on preset
```

So the remaining lever is that ~7–8 s of fixed per-call cost, not resolution. Lowering
image resolution does help the encoding step, but barely moves the total.