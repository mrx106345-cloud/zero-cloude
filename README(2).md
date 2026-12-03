# Zero-Cloud Invoice & Document Extractor Suite

Fully local ("zero cloud") desktop apps for extracting invoice data from PDFs and images.
No data ever leaves the machine; no API keys, no telemetry.

See **[PLAN.md](PLAN.md)** for the project plan, requirement traceability, phase status
and the open-issues backlog.

| # | Product | Engine | Hardware | Status |
|---|---------|--------|----------|--------|
| 1 | Lite Edition | `pdfplumber` + regex rule engine (pure Python) | Any PC, 2 GB RAM, no GPU | ✅ **built, tested, installed** |
| 2 | Standard Edition | `llama-cpp-python` + Qwen2.5-1.5B-Instruct GGUF, GBNF/JSON-constrained | Office PC, 8-16 GB RAM, CPU only | ✅ **built, tested, installed** |
| 3 | Pro Vision Edition | `llama-cpp-python` + Qwen2.5-VL-3B + mmproj (vision) | GPU 8 GB+ recommended, runs on CPU | ✅ **built, tested, installed** |

Per-product results live in `product_N_*/PHASE*_REPORT.md`.

## Repository layout

```
zero_cloud_suite/
├── .venvs/                  # per-product virtual environments (not source controlled)
├── _smoke/                  # Phase 0 toolchain/compatibility harness
├── tools/                   # dev-only helpers (sample document generator)
├── samples/                 # generated sample invoices (PDF/PNG)
├── product_1_lite/          # app.py, extractor.py, build_installer.py, tests/
├── product_2_standard/      # app.py, extractor.py, model_downloader.py, build_installer.py, tests/
└── product_3_pro_vision/    # app.py, extractor.py, model_downloader.py, build_installer.py, tests/
```

Each product is standalone: its own virtual environment, its own `build_installer.py`,
and its own `dist/` output. Products 2 and 3 share no code with Product 1 on purpose, so
that the Lite build never drags in heavy native libraries.

## Building any product

```powershell
cd zero_cloud_suite\product_1_lite
..\.venvs\lite\Scripts\python.exe build_installer.py

cd ..\product_2_standard
..\.venvs\standard\Scripts\python.exe build_installer.py

cd ..\product_3_pro_vision
..\.venvs\pro\Scripts\python.exe build_installer.py
```

`build_installer.py` creates the PyInstaller spec, builds an onedir/windowed bundle into
`dist/`, then runs the frozen executable's `--selftest` and reports the result.

## Running the tests

```powershell
cd zero_cloud_suite\product_2_standard
..\.venvs\standard\Scripts\python.exe -m unittest discover -s tests

cd ..\product_3_pro_vision
..\.venvs\pro\Scripts\python.exe -m unittest discover -s tests
```

Products 2 and 3 include real inference tests. They **skip automatically** if the GGUF
weights are absent, so fetch them first:

```powershell
..\.venvs\standard\Scripts\python.exe model_downloader.py   # product 2
..\.venvs\pro\Scripts\python.exe        model_downloader.py   # product 3 (two files)
```

| Product | Model | Bundle | Speed (measured here) |
|---|---|---|---|
| Lite | — | 69.9 MB | ~80 ms/doc (6 PDFs in 0.5 s incl. interpreter start) |
| Standard | Qwen2.5-1.5B-Instruct-GGUF | 117.7 MB + 1.0 GB | ~11 s/doc, 1.2 s model load |
| Pro Vision | Qwen2.5-VL-3B-Instruct-GGUF + mmproj | 117.7 MB + 1.8 + 1.3 GB | **~10–14 s/page on GPU** (see `PHASE3_REPORT.md`) |

> **Correction (2026-09-29).** This file previously stated "~110 s per page on CPU-only
> hardware". That is no longer true on this machine: the **Vulkan backend now loads and
> fully offloads the model** to the RTX 3050 (`n_gpu_layers = -1`), and a measured read of
> `scan_only.pdf` takes **9.5 s (quick) / 9.7 s (balanced) / 11.4 s (accurate)** — roughly
> **10x faster** than the figures in the table above previously cited. The cause of the
> original measurement was an environment where the Vulkan build did not actually offload;
> that is not the case now. `_active_backend()` re-probes at load time, so whichever
> backend really works is used automatically with no code change.

Note that a Pro Vision read is dominated by **fixed per-call overhead**, not by the image:
`clip_encode` scales with pixel area (1.0 s → 2.1 s → 4.3 s across the three presets) but
total time barely moves (9.5 s → 11.4 s).

## The local model (Products 2 and 3)

Weights are downloaded once from Hugging Face and cached in
`%LOCALAPPDATA%\ZeroCloudSuite\models`; the apps are fully offline afterwards. Each
product has its own `model_downloader.py`, which verifies the sha256 published by the
Hugging Face API and supports resuming an interrupted transfer. For air-gapped machines,
drop the `.gguf` files into a `models` folder next to the executable and no download is
needed. Product 3 needs **two** files (the model and the multimodal projector); neither
works alone.

| Product | Model files | Download |
|---|---|---|
| Standard | `qwen2.5-1.5b-instruct-q4_k_m.gguf` | 1.0 GB |
| Pro Vision | `Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf` + `mmproj-F16.gguf` | 1.8 + 1.3 GB |

## Verification / self-test

Every app supports a hidden self-test flag that runs the extraction engine on a bundled
sample and writes `selftest_report.json` next to the executable (needed because
`--windowed` builds have no console):

```powershell
dist\ZeroCloudLite\ZeroCloudLite.exe --selftest
```
