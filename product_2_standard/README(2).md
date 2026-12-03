# Zero-Cloud Standard

Local invoice extraction powered by a small language model (Qwen2.5-1.5B-Instruct, 4-bit GGUF).
Runs entirely on your own machine — no account, no API key, no network calls, no telemetry.

Your documents never leave your computer. The product is a single self-contained executable
that includes the model weights (downloaded once on first run).

## Licence

Zero-Cloud Standard is a **commercial product**. It is not open source. A valid licence is
required for each seat. The source code is provided for auditability and local building
only; redistribution of the built binary or the model weights is prohibited.

See `LICENCE_PREFIX` in `app.py` for the exact licence text that ships with the product.

## Engine

* **Model**: Qwen2.5-1.5B-Instruct, quantised to Q4_K_M (GGUF, ~1 GB)
* **Backend**: llama.cpp via `llama-cpp-python` with Vulkan/Metal/CUDA offload where available
* **Context**: 8192 tokens, 640 max output tokens
* **Grammar-constrained decoding**: the model can only emit schema-valid JSON

## What it extracts

* Vendor name
* Invoice number / date
* Subtotal, tax amount, grand total
* Currency (ISO 4217 code)
* Line items (description, quantity, unit price, amount)
* Confidence score and status (`ok`, `partial`, `review`, `scanned`, `error`, `locked`)

## Requirements

* Windows 10/11 x64 (Linux/macOS not supported in this build)
* 4 GB RAM minimum (8 GB recommended for GPU offload)
* Vulkan-capable GPU optional — CPU fallback works but is slower (~10 s/page)

## Quick start

1. Run `model_downloader.py` once to fetch the GGUF weights (~1 GB).
2. Build: `..\.venvs\standard\Scripts\python.exe build_installer.py`
3. Install: `powershell -ExecutionPolicy Bypass -File dist\ZeroCloudStandard\install.ps1`
4. Launch **Zero-Cloud Standard** from the Start Menu.

## Building from source

```powershell
# one-time: fetch model weights
..\.venvs\standard\Scripts\python.exe model_downloader.py

# run all tests (needs the model)
..\.venvs\standard\Scripts\python.exe -m unittest discover -s tests

# build the frozen app + PowerShell installer + Inno Setup .exe (if installed)
..\.venvs\standard\Scripts\python.exe build_installer.py --installer

# release build (unsigned output and skipped tests are fatal)
$env:ZEROCLOUD_RELEASE_MODE="1"
..\.venvs\standard\Scripts\python.exe build_installer.py --installer --sign --release
```

## Project structure

```
product_2_standard/
├── app.py              # product entry point, CLI flags
├── zc_ui.py            # customtkinter GUI (shared base with Lite/Pro)
├── extractor.py        # LLM pipeline: chunking → prompt → grammar → validation → reconcile
├── model_downloader.py # downloads and verifies the GGUF weights
├── build_installer.py  # PyInstaller + Inno Setup + signing orchestration
├── tests/
│   ├── test_extractor.py
│   └── test_real_world.py      # regression from a real energy-audit invoice
└── dist/ZeroCloudStandard/     # build output (gitignored)
```

## Accuracy & regression testing

The suite includes a *real-world regression test* (`test_real_world.py`) pinned to a
customer export that the shipped build got wrong (a 7-page energy-audit report that
was mis-classified as an invoice with a duplicated total row and a 0.90 confidence).

Run the accuracy harness on your own documents:

```powershell
..\.venvs\standard\Scripts\python.exe ..\tools\accuracy_harness.py my_folder --engine standard --label
# ...correct the generated ground_truth.json against the paper originals...
..\.venvs\standard\Scripts\python.exe ..\tools\accuracy_harness.py my_folder --engine standard --report report.json
```

## Third-party components

Standard bundles the Python libraries pinned in `requirements-locked.txt`. Those remain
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

The Qwen2.5-1.5B-Instruct-Q4_K_M.gguf weights are downloaded from Hugging Face on first
run (or via `model_downloader.py`). They are licensed under the **Tongyi Qianwen
LICENCE AGREEMENT** — see the model card for terms.