# Zero-Cloud Pro Vision

Local invoice extraction with vision (Qwen2.5-VL-3B-Instruct + mmproj). Reads scanned PDFs
and images (PNG/JPG/TIFF) as pixels — no text layer required. Runs entirely on your own
machine: no account, no API key, no network calls, no telemetry.

Your documents never leave your computer. The product is a single self-contained
executable that includes the vision model weights (downloaded once on first run).

## Licence

Zero-Cloud Pro Vision is a **commercial product**. It is not open source. A valid licence
is required for each seat. The source code is provided for auditability and local building
only; redistribution of the built binary or the model weights is prohibited.

See `LICENCE_PREFIX` in `app.py` for the exact licence text that ships with the product.

## Engine

* **Vision model**: Qwen2.5-VL-3B-Instruct (Q4_K_M GGUF, ~1.8 GB) + mmproj F16 (~1.3 GB)
* **Backend**: llama.cpp with Vulkan/Metal/CUDA offload (auto/CPU/GPU modes)
* **Render**: 110 DPI, max 1120 px long edge (configurable: quick/balanced/accurate)
* **Context**: 8192 tokens, 640 max output tokens
* **Grammar-constrained decoding**: vision model emits only schema-valid JSON

## What it extracts

Everything in Standard, plus:

* **Scanned/image PDFs**: renders pages to pixels and reads them directly
* **Image files**: PNG, JPG, JPEG, BMP, WebP, TIFF
* **Quality presets**: quick (800px), balanced (1120px), accurate (1408px)
* **GPU modes**: auto (offload all layers), cpu, gpu
* **Vision modes**: auto (render if no text layer), always, text_only
* **QuickBooks IIF export**: `.iif` file for Intuit QuickBooks import

## Requirements

* Windows 10/11 x64 (Linux/macOS not supported in this build)
* 8 GB RAM minimum (16 GB recommended for GPU offload)
* Vulkan-capable GPU strongly recommended — CPU fallback works but is slow (~2 min/page)

## Quick start

1. Run `model_downloader.py` once to fetch the vision weights (~3.1 GB total).
2. Build: `..\.venvs\pro\Scripts\python.exe build_installer.py`
3. Install: `powershell -ExecutionPolicy Bypass -File dist\ZeroCloudPro\install.ps1`
4. Launch **Zero-Cloud Pro Vision** from the Start Menu.

## Building from source

```powershell
# one-time: fetch model weights
..\.venvs\pro\Scripts\python.exe model_downloader.py

# run all tests (needs the model)
..\.venvs\pro\Scripts\python.exe -m unittest discover -s tests

# build the frozen app + PowerShell installer + Inno Setup .exe (if installed)
..\.venvs\pro\Scripts\python.exe build_installer.py --installer

# release build (unsigned output and skipped tests are fatal)
$env:ZEROCLOUD_RELEASE_MODE="1"
..\.venvs\pro\Scripts\python.exe build_installer.py --installer --sign --release
```

## Project structure

```
product_3_pro_vision/
├── app.py                  # product entry point, CLI flags
├── zc_ui.py                # customtkinter GUI (shared base with Lite/Standard)
├── extractor.py            # vision pipeline: render → encode → prompt → grammar → validate
├── model_downloader.py     # downloads and verifies the GGUF weights
├── build_installer.py      # PyInstaller + Inno Setup + signing orchestration
├── tests/
│   ├── test_extractor.py
│   └── test_real_world.py      # regression from a real energy-audit invoice
└── dist/ZeroCloudPro/        # build output (gitignored)
```

## Accuracy & regression testing

The suite includes a *real-world regression test* (`test_real_world.py`) pinned to a
customer export that a shipped build got wrong (a 7-page energy-audit report that
was mis-classified as an invoice with a duplicated total row and a 0.90 confidence).

Run the accuracy harness on your own documents:

```powershell
..\.venvs\pro\Scripts\python.exe ..\tools\accuracy_harness.py my_folder --engine pro --label
# ...correct the generated ground_truth.json against the paper originals...
..\.venvs\pro\Scripts\python.exe ..\tools\accuracy_harness.py my_folder --engine pro --report report.json
```

## Third-party components

Pro bundles the Python libraries pinned in `requirements-locked.txt`. Those remain
under their own licences:

| Component | Licence |
|---|---|
| llama-cpp-python | MIT |
| customtkinter | MIT |
| pdfplumber | MIT |
| pdfminer.six | MIT |
| pypdfium2 | Apache-2.0 / BSD-3 / MPL-2.0 |
| openpyxl | MIT |
| Pillow | MIT-CMU |
| tkinterdnd2 | MIT |
| fpdf2 | MIT |

## Model weights

The Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf and mmproj-F16.gguf weights are downloaded from
Hugging Face on first run (or via `model_downloader.py`). They are licensed under the
**Tongyi Qianwen LICENCE AGREEMENT** — see the model card for terms.