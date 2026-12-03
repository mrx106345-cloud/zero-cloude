"""Zero-Cloud Pro Vision Edition - local vision-LLM document extraction (fully local).

Qwen2.5-VL-3B-Instruct runs on the NVIDIA GPU through ``llama-cpp-python``, reading invoice
**images** as well as PDFs. Nothing leaves the machine.

What makes this different from Standard
---------------------------------------
Standard only reads the PDF *text layer*, so a scan or a phone photo defeats it. Pro Vision
feeds pixels to the model, so it handles scans, photographs and screenshots - the cases a
real document workflow cannot avoid. When a PDF does have a usable text layer, Pro Vision
still prefers it by default: it is faster and more accurate than re-reading pixels, and the
``vision_mode`` setting (``auto`` / ``always`` / ``text_only``) lets the user override that.

Reliability measures
--------------------
Identical in spirit to Standard, and the same code path afterwards:

1. **Grammar-constrained decoding** from a JSON schema, so malformed JSON is impossible.
2. **Pydantic validation + bounded repair.**
3. **Arithmetic reconciliation** with a derived-value note.
4. **Per-page handling**, so a document with many pages still fits the context window.
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Callable, Iterable, Sequence

import pdfplumber
from pydantic import BaseModel, Field, ValidationError

# The CUDA runtime must be on the DLL search path *before* llama_cpp is imported.
import cuda_runtime

CUDA_DIRS = cuda_runtime.enable()

from llama_cpp import Llama, LlamaGrammar          # noqa: E402  (must follow cuda_runtime)

import model_downloader                              # noqa: E402

APP_NAME = "Zero-Cloud Pro Vision"
ENGINE_NAME = "Qwen2.5-VL-3B-Instruct (Q4_K_M) + mmproj F16"

STATUS_OK = "ok"
STATUS_PARTIAL = "partial"
STATUS_REVIEW = "review"        # output exists but the document may not be an invoice
STATUS_ERROR = "error"
STATUS_NEEDS_PASSWORD = "locked"   # password-protected PDF

STATUS_LABELS = {
    STATUS_OK: "Extracted",
    STATUS_PARTIAL: "Partial",
    STATUS_REVIEW: "Review needed",
    STATUS_ERROR: "Error",
    STATUS_NEEDS_PASSWORD: "Password required",
}

#: Cheap signals that a document is actually a bill. Used to stop the model confidently
#: inventing totals for long reports, which is the worst failure mode of a small LLM.
INVOICE_SIGNALS = ("invoice", "bill to", "invoice no", "invoice number", "invoice date",
                   "total due", "amount due", "balance due", "grand total", "subtotal",
                   "sales tax", "vat", "purchase order", "receipt")

PDF_SUFFIXES = {".pdf"}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}
SUPPORTED_SUFFIXES = PDF_SUFFIXES | IMAGE_SUFFIXES

MIN_TEXT_CHARS = 25
MAX_PAGES = 8               # hard ceiling; DEFAULT_MAX_PAGES is what is actually used
DEFAULT_MAX_PAGES = 1       # one page gives a usable first read in ~2 min on CPU
RENDER_DPI = 110
MAX_IMAGE_SIDE = 1120       # vision tokens scale with pixels
MAX_TOKENS = 640
MAX_REPAIRS = 2
N_CTX = 8192

#: Arithmetic on a real invoice is exact to the cent. A percentage tolerance (1.5% of
#: the total) was the opposite of what is wanted: it silently accepted a wrong total on
#: large bills - on a 20-crore invoice it tolerated a 30-lakh discrepancy.
MONEY_TOLERANCE = 0.05

#: Descriptions that are summary rows, not line items. Matched against the whole
#: description so a genuine item such as "Tax consulting services" is kept while a bare
#: "Subtotal" or "Total Amount Due" row is dropped.
SUMMARY_ROW_RE = re.compile(
    r"^(?:sub\s*-?\s*total|total(?:\s+(?:amount|due|tax|invoice|excluding\s+tax|"
    r"incl(?:uding|\.)?\s+tax|for\s+this\s+invoice))?|grand\s+total|invoice\s+total|"
    r"net\s+(?:amount|total|payable)|amount\s+(?:due|payable)|balance\s+(?:due|payable)|"
    r"total\s+amount\s+due|tax(?:\s+amount)?|vat|gst|sales\s+tax|"
    r"discount|rounding|round\s*off|carried\s+forward|previous\s+balance|"
    r"computed\s+vs\.?\s+entered\s+actual\s+bills|amount\s+in\s+words)"
    r"\s*[:.\-]?\s*$", re.IGNORECASE)

#: Read-quality presets -> (max long edge, max new tokens).
#:
#: Measured on this host (RTX 3050 via Vulkan offload, 6c/12t) against samples/scan_only.pdf:
#:
#:     quick     800px  580 tokens  clip_encode 1,058 ms  9.5 s  -> partial, 0.75
#:     balanced 1120px 1120 tokens  clip_encode 2,135 ms  9.7 s  -> ok,      1.00
#:     accurate 1408px 1518 tokens  clip_encode 4,257 ms 11.4 s  -> ok,      1.00
#:
#: Two things follow from those numbers, and both contradict what this table used to claim.
#: First, image encoding scales with pixel area but *total* time barely moves (9.5 -> 11.4 s
#: for 2.6x the pixels), so dropping the long edge is NOT "close to a 2x saving" - the
#: cost is dominated by fixed per-call overhead, not by the image.
#: Second, `quick` is not a safe speed-up: at 800px the model mis-read line items and the
#: record came back `partial` at 0.75, while `balanced` costs 0.2 s more and is correct.
#: Prefer `balanced`; `quick` is only worth it when a rough first look matters more than
#: line-item accuracy.
READ_QUALITY: dict[str, tuple[int, int]] = {
    "quick": (800, 320),
    "balanced": (1120, 640),
    "accurate": (1408, 900),
}
DEFAULT_QUALITY = "balanced"

#: "auto" offloads every layer to the GPU when the installed backend can, and silently
#: falls back to CPU otherwise. "cpu" and "gpu" force a choice - useful for reproducing
#: the CPU-only behaviour on a machine whose GPU works.
GPU_MODES = ("auto", "cpu", "gpu")
DEFAULT_GPU_MODE = "auto"

VISION_MODES = ("auto", "always", "text_only")

ProgressCb = Callable[[int, int, str], None]

# --------------------------------------------------------------------- schema

INVOICE_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "vendor": {"type": "string"},
        "invoice_number": {"type": "string"},
        "invoice_date": {"type": "string"},
        "subtotal": {"type": ["number", "null"]},
        "tax_amount": {"type": ["number", "null"]},
        "grand_total": {"type": ["number", "null"]},
        "currency": {"type": "string"},
        "line_items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "description": {"type": "string"},
                    "quantity": {"type": ["number", "null"]},
                    "unit_price": {"type": ["number", "null"]},
                    "amount": {"type": ["number", "null"]},
                },
                "required": ["description", "quantity", "unit_price", "amount"],
            },
        },
    },
    "required": ["vendor", "invoice_number", "invoice_date", "subtotal", "tax_amount",
                 "grand_total", "currency", "line_items"],
}

SYSTEM_PROMPT = (
    "You read invoices from images and return structured data. Reply with JSON only, no "
    "prose, no code fences. Read the printed values; never guess. Use null for a number "
    "you cannot find and an empty string for text you cannot find. Dates must be ISO "
    "format YYYY-MM-DD. Currency must be a 3-letter code such as USD, EUR, GBP."
)


# ------------------------------------------------------------------- records

@dataclass
class LineItem:
    description: str = ""
    quantity: float | None = None
    unit_price: float | None = None
    amount: float | None = None

    def as_row(self) -> dict:
        return asdict(self)


@dataclass
class InvoiceRecord:
    source: str = ""
    status: str = STATUS_PARTIAL
    vendor: str = ""
    invoice_number: str = ""
    invoice_date: str = ""
    subtotal: float | None = None
    tax_amount: float | None = None
    grand_total: float | None = None
    currency: str = ""
    line_items: list[LineItem] = field(default_factory=list)
    pages: int = 0
    confidence: float = 0.0
    notes: str = ""
    repairs: int = 0
    elapsed_ms: int = 0
    source_kind: str = ""          # "text", "vision" or "image"
    gpu_layers: int = 0
    pages_read: int = 0
    pages_skipped: int = 0
    read_quality: str = ""
    backend: str = ""

    def found_fields(self) -> dict[str, bool]:
        return {
            "vendor": bool(self.vendor),
            "invoice_number": bool(self.invoice_number),
            "invoice_date": bool(self.invoice_date),
            "subtotal": self.subtotal is not None,
            "tax_amount": self.tax_amount is not None,
            "grand_total": self.grand_total is not None,
        }

    def as_row(self) -> dict[str, object]:
        row = asdict(self)
        row["line_items"] = [item.as_row() for item in self.line_items]
        row["confidence"] = round(self.confidence, 3)
        row["status_label"] = STATUS_LABELS.get(self.status, self.status)
        return row

    def to_dict(self) -> dict[str, object]:
        return self.as_row()


class InvoicePayload(BaseModel):
    """Validation schema for the model's JSON (coerces strings to numbers)."""

    vendor: str = ""
    invoice_number: str = ""
    invoice_date: str = ""
    subtotal: float | None = None
    tax_amount: float | None = None
    grand_total: float | None = None
    currency: str = ""
    line_items: list[dict] = Field(default_factory=list)


# ------------------------------------------------------------ model management

class ModelNotReady(RuntimeError):
    """The GGUF weights or the multimodal projector are missing or unusable."""


#: Reentrant because load_model() holds the lock and then calls _active_backend(),
#: which acquires it again while probing. A plain Lock would self-deadlock there.
_model_lock = threading.RLock()
_llm: Llama | None = None
_llm_paths: tuple[Path, Path] | None = None
_grammar: LlamaGrammar | None = None
_backend_choice: tuple[int, str] | None = None


def grammar() -> LlamaGrammar:
    """Grammar-constrained decoding: the model can only emit schema-valid JSON."""
    global _grammar
    if _grammar is None:
        with _model_lock:
            if _grammar is None:
                _grammar = LlamaGrammar.from_json_schema(
                    json.dumps(INVOICE_SCHEMA), verbose=False)
    return _grammar


def gpu_available() -> bool:
    """True when the installed ``llama-cpp-python`` build can offload to a GPU.

    Note this reports *build* capability, not "a GPU was successfully used" - see
    :func:`_active_backend` for what actually happens at load time.
    """
    try:
        from llama_cpp import llama_cpp as _lc
        return int(_lc.llama_supports_gpu_offload()) > 0
    except Exception:  # noqa: BLE001 - a missing backend simply means "no GPU"
        return False


def _close_llm() -> None:
    """Release the current handle, if any. Used when a probe load must be undone."""
    global _llm, _llm_paths
    if _llm is not None:
        try:
            _llm.close()
        except Exception:  # noqa: BLE001 - best-effort release
            pass
    _llm, _llm_paths = None, None


def _smoke_inference(llm: Llama) -> None:
    """Run one tiny *vision* completion to prove a backend works end to end.

    Loading is not enough: a Vulkan build can construct the context happily and then
    die with an access violation inside ``create_chat_completion`` (observed on an
    RTX 3050 - the probe reported "gpu" and every document returned empty). The crash
    surfaces as an exception rather than killing the process, so a smoke inference is
    a safe probe. The image exercises the mtmd/clip path, which is where text-only
    inference would not go.
    """
    from PIL import Image

    probe_image = encode_png(Image.new("RGB", (160, 120), "white"), max_side=160)
    llm.create_chat_completion(
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": probe_image}},
                {"type": "text", "text": "Reply with the JSON object only."},
            ]},
        ],
        temperature=0.0,
        max_tokens=16,
    )


def _active_backend(paths: tuple[Path, Path] | None = None) -> tuple[int, str]:
    """Probe which backend actually works - load *and* one inference - once per process.

    A CUDA/Vulkan build can be unusable on a given host: the prebuilt ``cu124`` wheel
    dies with ``0xc000001d`` at context creation on a Zen 3 CPU, and a Vulkan offload
    can load cleanly yet crash inside inference. Probing costs a few seconds once and
    saves every later document from returning empty records. ``paths`` selects which
    weights the probe loads (a custom model folder); the backend verdict is
    machine-level.
    """
    global _backend_choice
    if _backend_choice is not None:
        return _backend_choice
    with _model_lock:
        if _backend_choice is not None:
            return _backend_choice
        if gpu_available():
            try:
                _smoke_inference(_load_with_layers(-1, paths))
                _backend_choice = (-1, "gpu")
                return _backend_choice
            except Exception:  # noqa: BLE001 - any failure means "try the CPU"
                _close_llm()
            try:
                _smoke_inference(_load_with_layers(0, paths))
                _backend_choice = (0, "cpu")
                return _backend_choice
            except Exception as exc:  # noqa: BLE001
                _close_llm()
                _backend_choice = (0, f"cpu (GPU unusable: {type(exc).__name__})")
                return _backend_choice
        _smoke_inference(_load_with_layers(0, paths))
        _backend_choice = (0, "cpu")
        return _backend_choice


def _load_with_layers(n_gpu_layers: int,
                      paths: tuple[Path, Path] | None = None) -> Llama:
    """Construct a :class:`Llama` with an explicit offload setting."""
    weights, projector = paths or _model_paths()
    from llama_cpp.llama_chat_format import Qwen25VLChatHandler

    llm = Llama(
        model_path=str(weights),
        n_ctx=N_CTX,
        n_threads=max(1, min(8, (os.cpu_count() or 4))),
        n_gpu_layers=n_gpu_layers,
        n_batch=256,
        verbose=False,
        chat_handler=Qwen25VLChatHandler(clip_model_path=str(projector), verbose=False),
    )
    global _llm, _llm_paths
    _llm, _llm_paths = llm, (weights, projector)
    return llm


def model_status() -> dict:
    """Describe the model pair without loading it (used by the Settings page)."""
    files: dict[str, dict] = {}
    ready = True
    for model in model_downloader.REQUIRED_MODELS:
        found = model_downloader.find_model(model)
        if found is None:
            files[model.filename] = {"present": False,
                                     "message": f"not found in {model_downloader.models_dir()}"}
            ready = False
            continue
        expected = model_downloader.resolve_sha256(model, found.parent)
        ok, message = model_downloader.verify(found, expected)
        files[model.filename] = {
            "present": True, "ok": ok, "message": message, "path": str(found),
            "size_mb": round(found.stat().st_size / 1024 / 1024, 1),
        }
        ready = ready and ok
    return {"ready": ready, "loaded": _llm is not None, "files": files,
            "gpu": gpu_available(), "cuda_runtime_dirs": CUDA_DIRS}


def _model_paths(directory: Path | None = None) -> tuple[Path, Path]:
    paths = []
    for model in model_downloader.REQUIRED_MODELS:
        found = model_downloader.find_model(model, directory)
        if found is None:
            raise ModelNotReady(
                f"{model.filename} not found - run model_downloader.py or place the file "
                f"in {model_downloader.models_dir()}")
        paths.append(found)
    return paths[0], paths[1]


def load_model(model_path: str | Path | None = None, *, verbose: bool = False) -> Llama:
    """Load (once) the vision model plus projector. Thread-safe.

    Works out the best available backend itself and falls back to the CPU when the GPU
    build cannot run on this machine, so the product never simply dies at start-up.
    """
    global _llm, _llm_paths, _backend_choice
    if model_path:
        candidate = Path(model_path)
        if candidate.is_dir():
            # The Settings page stores a folder: resolve both required files inside it.
            paths = _model_paths(candidate)
        else:
            weights = candidate
            paths = (weights, weights.with_name(model_downloader.MMPROJ_MODEL.filename))
    else:
        paths = _model_paths()

    if not paths[1].exists():
        raise ModelNotReady(
            f"the vision projector {paths[1].name} is required - the model cannot read "
            f"images without it")

    with _model_lock:
        if _llm is not None and _llm_paths == paths:
            return _llm
        if _llm is not None:
            try:
                _llm.close()
            except Exception:  # noqa: BLE001 - releasing a live handle is best-effort
                pass
            _llm = None
        # Probe through _active_backend() rather than guessing, so that the backend that
        # actually loaded is recorded and active_backend() can report it. Loading a GPU
        # build that then crashes would otherwise leave the report stuck at "unknown".
        _backend_choice = None
        layers, backend = _active_backend(paths)
        if _llm is None:
            # _active_backend() could not produce a usable handle after all.
            raise ModelNotReady(f"the vision model could not be loaded ({backend})")
        return _llm


def active_backend() -> str:
    """Which backend is really in use (``"gpu"``/``"cpu"``), loading the model if needed.

    Falls back to inspecting the live handle, so a caller that loaded the model directly
    (or after ``unload_model()`` cleared the cache) still gets the real answer rather
    than ``"unknown"``.
    """
    if _backend_choice is not None:
        return _backend_choice[1]
    if _llm is not None:
        try:
            layers = int(_llm._model.params.n_gpu_layers)
        except Exception:  # noqa: BLE001 - internals differ between llama-cpp releases
            return "unknown"
        # llama.cpp reports full offload as -1, which arrives here as INT32_MAX.
        return "gpu" if layers < 0 or layers == 2147483647 or layers > 0 else "cpu"
    load_model()
    return _backend_choice[1] if _backend_choice else "unknown"


def unload_model() -> None:
    """Release the model (used by tests and when switching settings)."""
    global _llm, _llm_paths, _backend_choice
    with _model_lock:
        if _llm is not None:
            try:
                _llm.close()
            except Exception:  # noqa: BLE001
                pass
        _llm, _llm_paths, _backend_choice = None, None, None


# ---------------------------------------------------------------- image intake

def is_supported(path: str | Path) -> bool:
    return Path(path).suffix.lower() in SUPPORTED_SUFFIXES


def _resize(pil_image, max_side: int):
    """Cap the long edge. Vision token count is driven by pixel area: a 150 DPI A4 render
    costs roughly 2.5x the tokens of a 110 DPI one for no real gain on printed invoices."""
    from PIL import Image

    if max(pil_image.size) > max_side:
        scale = max_side / max(pil_image.size)
        return pil_image.resize((max(1, int(pil_image.width * scale)),
                                 max(1, int(pil_image.height * scale))),
                                Image.Resampling.LANCZOS)
    return pil_image


def encode_png(pil_image, max_side: int = MAX_IMAGE_SIDE) -> str:
    """PNG base64 data URL - the format the multimodal projector reliably accepts."""
    pil_image = _resize(pil_image, max_side)
    buffer = io.BytesIO()
    pil_image.save(buffer, format="PNG", optimize=False)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def detect_skew_angle(image, max_angle: float = 12.0) -> float:
    """Estimate how far a page is rotated from upright, in degrees.

    Uses projection-profile variance: sum the darkness of every pixel per row, then score
    each candidate rotation by how sharply the rows concentrate. Text lines produce the
    sharpest peak when they are horizontal, so the best-scoring angle is the deskew angle.
    Cheaper and far more predictable than an OCR-based estimate, and it needs no extra
    dependency. Returns 0.0 when the page looks already upright or is too uniform to judge.
    """
    from PIL import Image

    grey = image.convert("L")
    # Work small: the estimate only needs to resolve a few degrees.
    grey.thumbnail((700, 700))
    import numpy as np

    data = np.asarray(grey, dtype=np.float32)
    if data.size == 0:
        return 0.0

    # A blank or near-blank page has no text lines to align, so every candidate rotation
    # scores identically at ~0. Without this guard the *first* candidate (-max_angle) would
    # win by default and we would rotate a blank scan by 12 degrees for nothing.
    dark = data[data < 128]
    if dark.size < data.size * 0.001:
        return 0.0

    best_angle, best_score = 0.0, -1.0
    for angle in [step * 0.25 for step in range(int(-max_angle * 4), int(max_angle * 4) + 1)]:
        rotated = Image.fromarray(data.astype("uint8")).rotate(
            angle, resample=Image.BILINEAR, fillcolor=255)
        profile = np.asarray(rotated, dtype=np.float32).sum(axis=1)
        # Variance of the row profile peaks when text lines are horizontal.
        score = float(np.var(np.diff(profile)))
        if score > best_score:
            best_angle, best_score = angle, score

    # With no real row structure to align, treat the page as upright rather than guessing.
    if best_score <= 1e-6:
        return 0.0

    # Ignore a negligible correction rather than resampling for nothing.
    return 0.0 if abs(best_angle) < 0.4 else best_angle


def enhance_scan(image, *, deskew: bool = True, contrast: bool = True,
                 threshold: int | None = None):
    """Improve a low-quality scan or phone photo before the model ever sees it.

    Three independent steps, each of which addresses a failure the vision model cannot
    recover from on its own:

    * **deskew** - a page photographed at a slight angle makes every text row drift, which
      the model reads as garbage. Correcting it is worth more than any resolution increase.
    * **contrast** - a faint fax or photocopy has almost no dynamic range; auto-contrast
      pulls the text back toward black on white.
    * **threshold** - optional hard binarisation for genuinely faint carbon copies, where
      auto-contrast is not aggressive enough.

    Returns the enhanced image and a short note describing what was done, so the caller can
    record it in the record's notes rather than silently altering the user's document.
    """
    from PIL import Image, ImageOps

    notes: list[str] = []

    if deskew:
        angle = detect_skew_angle(image)
        if angle:
            image = image.rotate(angle, resample=Image.BICUBIC,
                                 expand=True, fillcolor="white")
            notes.append(f"deskewed {angle:+.2f} deg")

    if contrast:
        before = image.convert("L").getextrema()
        image = ImageOps.autocontrast(image.convert("L").convert("RGB"), cutoff=1)
        if before and before[0] > 40:
            notes.append("contrast stretched (faint page)")

    if threshold is not None:
        grey = image.convert("L")
        image = grey.point(lambda value: 255 if value > threshold else 0).convert("RGB")
        notes.append(f"binarised at threshold {threshold}")

    return image, "; ".join(notes)


def image_file_to_data_url(path: str | Path, max_side: int = MAX_IMAGE_SIDE,
                           *, deskew: bool = True, contrast: bool = True,
                           threshold: int | None = None) -> str:
    """Load any supported image, clean it, normalise to PNG and cap the long edge.

    Capping matters: mtmd only accepts PNG/JPEG, and an oversized photo would otherwise
    burn the vision token budget for no accuracy gain. Enhancement matters more: the
    vision model cannot invent contrast that the scan never captured.
    """
    from PIL import Image, ImageOps

    with Image.open(str(path)) as handle:
        image = ImageOps.exif_transpose(handle).convert("RGB")
        image, _notes = enhance_scan(image, deskew=deskew, contrast=contrast,
                                     threshold=threshold)
        return encode_png(image, max_side)


def render_pdf_pages(path: str | Path, dpi: int = RENDER_DPI,
                     max_pages: int = MAX_PAGES) -> list[str]:
    """Render PDF pages to PNG data URLs with pypdfium2 (already a dependency)."""
    import pypdfium2 as pdfium

    urls: list[str] = []
    with pdfium.PdfDocument(str(path)) as document:
        for index in range(min(len(document), max_pages)):
            image = document[index].render(scale=dpi / 72).to_pil().convert("RGB")
            urls.append(encode_png(image))
    return urls


def extract_text(path: str | Path) -> tuple[list[str], int]:
    """Per-page text and the page count (empty strings for image-only pages)."""
    texts: list[str] = []
    with pdfplumber.open(str(path)) as pdf:
        for page in pdf.pages:
            try:
                texts.append(page.extract_text() or "")
            except Exception:  # noqa: BLE001 - one bad page must not kill the document
                texts.append("")
        return texts, len(pdf.pages)


def chunk_pages(page_texts: Sequence[str], limit: int = 6000) -> list[str]:
    """Group pages so each prompt stays well inside the context window."""
    chunks: list[str] = []
    current: list[str] = []
    size = 0
    for index, text in enumerate(page_texts, start=1):
        block = f"--- page {index} ---\n{text}"
        if current and size + len(block) > limit:
            chunks.append("\n\n".join(current))
            current, size = [], 0
        current.append(block)
        size += len(block)
    if current:
        chunks.append("\n\n".join(current))
    return chunks or [""]


MONTH_NAMES = {"jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6, "jul": 7,
               "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12, "sept": 9}


def _month_number(name: str) -> int | None:
    """Progressive truncation: "sept" must match before "sep", and "march" must fall
    back to "mar" - a 4-character slice of "march" is "marc", which matches nothing."""
    key = name.lower().strip().rstrip(".")
    for candidate in (key, key[:4], key[:3]):
        if candidate in MONTH_NAMES:
            return MONTH_NAMES[candidate]
    return None


def _clean_number(value) -> float | None:
    """Parse a money/number token into a float, or None if it is not one.

    Handles US (`1,234.56`), European (`1.234,56`) and **Indian lakh/crore** grouping
    (`2,50,000`, `1,00,000.00`), 4-digit groups (`1234,567`), and accounting negatives
    (`(1,234.56)`, `1,234.56-`). The old parser read `2,50,000` as `2.50.000` and
    returned None.

    A separator is a decimal point only when 1-2 digits follow it at the end of the
    token; otherwise every separator is a thousands group.
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)

    text = str(value).strip()
    if not text:
        return None

    negative = False
    if text.startswith("(") and text.endswith(")"):
        negative = True
        text = text[1:-1].strip()
    if text.endswith("-"):
        negative = True
        text = text[:-1].strip()
    if text.startswith("-"):
        negative = True
        text = text[1:].strip()

    cleaned = re.sub(r"[^0-9.,]", "", text)
    if not cleaned or not re.search(r"\d", cleaned):
        return None

    decimal = re.search(r"[.,](\d{1,2})$", cleaned)
    if decimal:
        whole = re.sub(r"[.,]", "", cleaned[:decimal.start()]) or "0"
        candidate = f"{whole}.{decimal.group(1)}"
    else:
        candidate = re.sub(r"[.,]", "", cleaned)
    if not re.fullmatch(r"\d+(?:\.\d+)?", candidate):
        return None
    try:
        magnitude = float(candidate)
    except ValueError:  # pragma: no cover - guarded by the regex above
        return None
    return -magnitude if negative else magnitude


def _normalise_date(value: str, date_order: str = "dmy") -> str:
    """Keep ISO dates; coerce named/numeric formats to YYYY-MM-DD where unambiguous."""
    text = (value or "").strip()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        return text

    named = re.search(r"([A-Za-z]{3,9})\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{2,4})", text)
    if named:
        month = _month_number(named.group(1))
        if month:
            year = int(named.group(3))
            if year < 100:
                year += 2000 if year < 70 else 1900
            try:
                return date(year, month, int(named.group(2))).isoformat()
            except ValueError:
                return text
    named_us = re.search(r"(\d{1,2})(?:st|nd|rd|th)?\s+([A-Za-z]{3,9})\.?,?\s+(\d{2,4})", text)
    if named_us:
        month = _month_number(named_us.group(2))
        if month:
            year = int(named_us.group(3))
            if year < 100:
                year += 2000 if year < 70 else 1900
            try:
                return date(year, month, int(named_us.group(1))).isoformat()
            except ValueError:
                return text

    match = re.search(r"(\d{1,2})[/\-.](\d{1,2})[/\-.](\d{2,4})", text)
    if match:
        first, second, year = int(match.group(1)), int(match.group(2)), int(match.group(3))
        if year < 100:
            year += 2000 if year < 70 else 1900
        month, day = (first, second) if (date_order or "dmy").lower() == "mdy" else (second, first)
        try:
            return date(year, month, day).isoformat()
        except ValueError:
            try:
                return date(year, day, month).isoformat()
            except ValueError:
                return text
    match = re.search(r"(\d{4})[/\-.](\d{1,2})[/\-.](\d{1,2})", text)
    if match:
        try:
            return date(int(match.group(1)), int(match.group(2)),
                         int(match.group(3))).isoformat()
        except ValueError:
            return text
    return text


# ------------------------------------------------------------------- inference

def _build_prompt(chunks: list[str], images: list[str], repair_hint: str = "") -> list[dict]:
    """OpenAI-style content list: the page images first, then the instruction."""
    if images:
        instruction = ("Read this invoice document and return the JSON described in the "
                       "system message. Use null for any number you cannot read and an "
                       "empty string for any text you cannot read.")
    else:
        instruction = ("Extract this invoice into the JSON schema. Use null for any number "
                       "you cannot find and an empty string for any text you cannot find.")
    if repair_hint:
        instruction += f" Your previous answer was rejected: {repair_hint} Fix it now."

    content: list[dict] = [{"type": "image_url", "image_url": {"url": url}} for url in images]
    content.append({"type": "text", "text": f"{instruction}\n\n" + "\n\n".join(chunks)})
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]


def _parse_payload(raw: str) -> InvoicePayload:
    """Parse and validate the model's JSON. Raises ValueError/ValidationError."""
    text = (raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", text).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("response contained no JSON object")
    return InvoicePayload.model_validate_json(text[start:end + 1])


def _is_summary_row(description: str) -> bool:
    """True when a 'line item' is really a totals/label row rather than a product."""
    normalised = re.sub(r"\s+", " ", (description or "").strip())
    return bool(SUMMARY_ROW_RE.match(normalised))


def _prune_total_rows(record: InvoiceRecord) -> list[str]:
    """Remove summary rows the model emitted as if they were line items.

    Two passes: (1) a description that is *exactly* a totals label ("Subtotal",
    "Total Amount Due", "VAT", ...); (2) when more than one line remains and one line's
    amount equals the subtotal or grand total, that line is the total repeated among the
    items - two genuine products never both equal the invoice total, so this fires on the
    real failure (a duplicated grand total doubling the reported total) without touching a
    single-line invoice.
    """
    if not record.line_items:
        return []
    notes: list[str] = []

    kept = [item for item in record.line_items if not _is_summary_row(item.description)]
    dropped = len(record.line_items) - len(kept)
    if dropped:
        notes.append(f"dropped {dropped} summary row(s) from line items")

    known_totals = [value for value in (record.subtotal, record.grand_total)
                    if value is not None]
    if len(kept) > 1 and known_totals:
        remaining = []
        for item in kept:
            if item.amount is not None and any(
                    abs(item.amount - total) <= MONEY_TOLERANCE for total in known_totals):
                notes.append(f"dropped line '{item.description[:40]}' duplicating the total")
                continue
            remaining.append(item)
        kept = remaining

    record.line_items = kept
    return notes


def _to_record(payload: InvoicePayload, source: str, pages: int,
               date_order: str = "dmy") -> InvoiceRecord:
    record = InvoiceRecord(source=source, pages=pages)
    record.vendor = (payload.vendor or "").strip()[:120]
    record.invoice_number = (payload.invoice_number or "").strip()[:60]
    record.invoice_date = _normalise_date(payload.invoice_date, date_order)
    record.subtotal = _clean_number(payload.subtotal)
    record.tax_amount = _clean_number(payload.tax_amount)
    record.grand_total = _clean_number(payload.grand_total)
    record.currency = (payload.currency or "").strip().upper()[:8]
    for item in payload.line_items or []:
        if not isinstance(item, dict):
            continue
        description = str(item.get("description") or "").strip()
        if not description:
            continue
        record.line_items.append(LineItem(
            description=description[:160],
            quantity=_clean_number(item.get("quantity")),
            unit_price=_clean_number(item.get("unit_price")),
            amount=_clean_number(item.get("amount")),
        ))
    return record


def _merge(base: InvoiceRecord, extra: InvoiceRecord) -> None:
    """Fold a later result in without clobbering data already found."""
    for name in ("vendor", "invoice_number", "invoice_date", "currency"):
        if not getattr(base, name) and getattr(extra, name):
            setattr(base, name, getattr(extra, name))
    for name in ("subtotal", "tax_amount", "grand_total"):
        if getattr(base, name) is None and getattr(extra, name) is not None:
            setattr(base, name, getattr(extra, name))
    known = {item.description.lower() for item in base.line_items}
    for item in extra.line_items:
        if item.description.lower() not in known:
            base.line_items.append(item)
            known.add(item.description.lower())


def audit_line_items(record: InvoiceRecord) -> list[str]:
    """Flag line items whose arithmetic does not close: quantity x unit_price != amount.

    Vision models frequently merge the quantity into the unit price and then copy the
    unit price into `amount`, which leaves every individual field looking plausible
    while the row is wrong. Only rows where all three numbers are present are checked,
    so partial rows are never reported as a fault.
    """
    problems: list[str] = []
    for item in record.line_items:
        if None in (item.quantity, item.unit_price, item.amount):
            continue
        expected = item.quantity * item.unit_price
        if expected == 0:
            continue
        if abs(expected - item.amount) > MONEY_TOLERANCE:
            problems.append(
                f"line item '{item.description[:40]}' does not add up "
                f"({item.quantity:g} x {item.unit_price:g} = {expected:.2f} vs "
                f"amount {item.amount:g})"
            )
    return problems


def describe_failure(exc: BaseException) -> tuple[str, str]:
    """Turn an exception into (status, note) the user can act on.

    A password-protected PDF is common in accounts-payable work, and pdfminer reports it
    as a bare `PdfminerException` with an empty message. Left alone the user sees
    "PdfminerException:" and no idea what to do, so it is detected and named explicitly.
    """
    # pdfplumber wraps the real cause with no message of its own, so the signal lives in
    # exc.args - e.g. `PdfminerException(PDFPasswordIncorrect())`. Walk the chain.
    chain, queue = [exc], [exc]
    while queue:
        current = queue.pop(0)
        for arg in getattr(current, "args", ()):
            if isinstance(arg, BaseException) and arg not in chain:
                chain.append(arg)
                queue.append(arg)
    blob = " ".join(type(item).__name__ + " " + str(item) for item in chain).lower()

    if "password" in blob or "encrypt" in blob:
        return (STATUS_NEEDS_PASSWORD,
                "This PDF is password protected. Remove the password and try again - "
                "this product cannot open encrypted documents.")

    name = type(exc).__name__
    text = str(exc).strip()
    if text:
        return STATUS_ERROR, f"{name}: {text}"
    return STATUS_ERROR, f"{name} (no further detail was reported)"


def _reconcile(record: InvoiceRecord) -> tuple[str, bool | None, bool]:
    """Derive a missing amount from the other two; verify the arithmetic.

    Returns ``(note, consistent, total_was_derived)``. ``total_was_derived`` is True when
    the printed grand total was missing and had to be computed from subtotal+tax - the
    total is then a best guess, not a reading.
    """
    notes: list[str] = []
    consistent: bool | None = None
    total_was_derived = False

    if record.grand_total is not None and record.tax_amount is not None and record.subtotal is None:
        record.subtotal = round(record.grand_total - record.tax_amount, 2)
        notes.append("subtotal derived from total - tax")
    if record.grand_total is not None and record.subtotal is not None and record.tax_amount is None:
        record.tax_amount = round(record.grand_total - record.subtotal, 2)
        notes.append("tax derived from total - subtotal")

    if record.subtotal is not None and record.tax_amount is not None:
        expected = round(record.subtotal + record.tax_amount, 2)
        if record.grand_total is None:
            record.grand_total = expected
            total_was_derived = True
            notes.append("total derived from subtotal + tax")
        else:
            consistent = abs(expected - record.grand_total) <= MONEY_TOLERANCE
            notes.append("arithmetic consistent" if consistent else
                         f"arithmetic mismatch (subtotal+tax={expected:.2f} vs "
                         f"total={record.grand_total:.2f})")
    return "; ".join(notes), consistent, total_was_derived


FIELD_WEIGHTS = {"vendor": 0.10, "invoice_number": 0.20, "invoice_date": 0.15,
                 "subtotal": 0.15, "tax_amount": 0.15, "grand_total": 0.25}


def _score(record: InvoiceRecord, consistent: bool | None,
           total_was_derived: bool = False) -> tuple[float, str]:
    found = record.found_fields()
    score = sum(weight for name, weight in FIELD_WEIGHTS.items() if found[name])
    if consistent is True:
        score = min(1.0, score + 0.05)
    elif consistent is False:
        score = max(0.0, score - 0.15)
    score -= min(0.15, 0.05 * record.repairs)      # penalise answers that needed repair
    if record.line_items:
        score = min(1.0, score + 0.05)
    key_ok = found["grand_total"] and found["vendor"]
    status = STATUS_OK if key_ok and sum(found.values()) >= 4 else STATUS_PARTIAL
    # A total that adds up to something else is not a confirmed extraction.
    if consistent is False and status == STATUS_OK:
        status = STATUS_PARTIAL
    # A total we had to compute is a best guess, not a reading.
    if total_was_derived and status == STATUS_OK:
        status = STATUS_PARTIAL
    return round(max(0.0, min(score, 1.0)), 3), status


def _ask_model(llm: Llama, chunks: list[str], images: list[str],
               record: InvoiceRecord, max_tokens: int = MAX_TOKENS) -> str | None:
    """One prompt plus a bounded repair loop. Returns accepted JSON text, or None."""
    hint = ""
    for _attempt in range(MAX_REPAIRS + 1):
        try:
            response = llm.create_chat_completion(
                messages=_build_prompt(chunks, images, hint),
                grammar=grammar(),
                temperature=0.0,
                max_tokens=max_tokens,
            )
        except Exception as exc:  # noqa: BLE001 - reported on the record
            record.notes = record.notes or f"model error: {type(exc).__name__}: {exc}"
            return None

        raw = response["choices"][0]["message"]["content"]
        try:
            _parse_payload(raw)
            return raw
        except (ValueError, ValidationError) as exc:
            record.repairs += 1
            hint = str(exc)[:220]
    return None


# ------------------------------------------------------------------ extraction

def plan_input(path: str | Path, vision_mode: str = "auto") -> dict:
    """Decide *how* a document will be read, before any model is loaded.

    Deliberately does **no rendering**: a 6-page scan must not spend time rasterising
    pages the user may never read. Use :func:`iter_page_inputs` to walk the pages lazily.
    """
    path = Path(path)
    mode = vision_mode if vision_mode in VISION_MODES else "auto"
    suffix = path.suffix.lower()

    if suffix in IMAGE_SUFFIXES:
        return {"kind": "image", "pages": 1, "needs_render": False, "has_text": False,
                "note": "image read directly with the vision model"}

    page_texts, page_count = extract_text(path)
    has_text = len("".join(page_texts).strip()) >= MIN_TEXT_CHARS

    if mode == "text_only":
        if not has_text:
            return {"kind": "error", "pages": page_count, "needs_render": False,
                    "has_text": False,
                    "note": "no text layer and text-only mode is selected"}
        return {"kind": "text", "pages": page_count, "needs_render": False,
                "has_text": True, "page_texts": page_texts,
                "note": "read from the embedded text layer"}

    if mode == "auto" and has_text:
        return {"kind": "text", "pages": page_count, "needs_render": False,
                "has_text": True, "page_texts": page_texts,
                "note": "read from the embedded text layer"}

    return {"kind": "vision", "pages": page_count, "needs_render": True, "has_text": False,
            "note": "no usable text layer - pages are read as pixels"}


_VENDOR_STOPWORDS = frozenset({
    "tax", "invoice", "receipt", "bill", "statement", "total", "amount", "due",
    "date", "no", "number", "page", "sales", "purchase", "order", "customer",
    "to", "from", "payment", "terms", "subtotal", "vat", "gst", "description",
})


def _looks_like_vendor(candidate: str) -> bool:
    """Guard the last-resort vendor guess against picking up boilerplate.

    The fallback grabs the first line with a few letters, which happily grabbed
    "Tax Invoice", a street address, or "Invoice Date: 01/02/2026".
    """
    text = (candidate or "").strip()
    if not 3 <= len(text) <= 70:
        return False
    if re.search(r"[\d@]", text) or "$" in text or "|" in text:
        return False
    letters = sum(ch.isalpha() for ch in text)
    words = [word for word in re.split(r"[\s.,]+", text) if word]
    if letters < 3 or not words or len(words) > 8:
        return False
    if all(word.lower() in _VENDOR_STOPWORDS for word in words):
        return False
    if SUMMARY_ROW_RE.match(text) or SUMMARY_ROW_RE.match(text + ":"):
        return False
    return True


def looks_like_invoice(text: str) -> tuple[bool, list[str]]:
    """Does the document look like a bill rather than an arbitrary report?

    Matching is **word-bounded** (a plain substring test matches "vat" inside
    "pri*vat*e"), and at least **two distinct** signals are required.
    """
    lowered = (text or "").lower()
    hits = [signal for signal in INVOICE_SIGNALS
            if re.search(rf"\b{re.escape(signal)}\b", lowered)]
    return len(hits) >= 2, hits


def iter_page_inputs(path: str | Path, plan: dict, *, max_pages: int | None = None,
                     quality: str = DEFAULT_QUALITY, progress: ProgressCb | None = None):
    """Yield ``(index, total, images, chunks)`` for one unit of work at a time.

    Rendering is interleaved with reading on purpose: the caller can report progress after
    the *first* page instead of after the whole document has been rasterised. ``total`` is
    the number of units this call will really process, so a progress bar can never stall
    short of 100%.
    """
    max_side, _tokens = READ_QUALITY.get(quality, READ_QUALITY[DEFAULT_QUALITY])

    if plan["kind"] == "image":
        yield 1, 1, [image_file_to_data_url(path, max_side)], []
        return

    if plan["kind"] == "text":
        chunks = chunk_pages(plan["page_texts"])
        for index, chunk in enumerate(chunks, start=1):
            if progress:
                progress(index, len(chunks),
                         f"reading text block {index} of {len(chunks)}")
            yield index, len(chunks), [], [chunk]
        return

    import pypdfium2 as pdfium

    limit = plan["pages"] if not max_pages else min(plan["pages"], max_pages)
    limit = min(limit, MAX_PAGES)
    with pdfium.PdfDocument(str(path)) as document:
        for index in range(limit):
            if progress:
                progress(index, limit, f"rendering page {index + 1} of {limit}")
            image = document[index].render(scale=RENDER_DPI / 72).to_pil().convert("RGB")
            yield index + 1, limit, [encode_png(image, max_side)], []


def extract_document(path: str | Path, *, model_path: str | Path | None = None,
                     date_order: str = "dmy", vision_mode: str = "auto",
                     max_pages: int | None = DEFAULT_MAX_PAGES,
                     quality: str = DEFAULT_QUALITY, time_budget: float | None = None,
                     progress: ProgressCb | None = None, cancel=None) -> InvoiceRecord:
    """Extract one document (PDF or image) with the local vision model.

    ``max_pages`` bounds how many pages are read (default 1) and ``time_budget`` bounds it
    in seconds. Both are reported on the record: a truncated read must never look like a
    complete one.
    """
    started = time.perf_counter()
    source = str(path)
    record = InvoiceRecord(source=source)

    if not Path(source).exists():
        record.status = STATUS_ERROR
        record.notes = "file not found"
        record.elapsed_ms = int((time.perf_counter() - started) * 1000)
        return record
    if not is_supported(source):
        record.status = STATUS_ERROR
        record.notes = (f"unsupported file type {Path(source).suffix or '(none)'} - expected "
                        f"{', '.join(sorted(SUPPORTED_SUFFIXES))}")
        record.elapsed_ms = int((time.perf_counter() - started) * 1000)
        return record

    try:
        plan = plan_input(source, vision_mode)
    except Exception as exc:  # noqa: BLE001
        record.status, record.notes = describe_failure(exc)
        record.elapsed_ms = int((time.perf_counter() - started) * 1000)
        return record

    record.pages = plan["pages"]
    record.source_kind = plan["kind"]
    record.read_quality = quality
    if plan["kind"] == "error":
        record.status = STATUS_ERROR
        record.notes = plan["note"]
        record.elapsed_ms = int((time.perf_counter() - started) * 1000)
        return record

    try:
        llm = load_model(model_path)
    except ModelNotReady as exc:
        record.status = STATUS_ERROR
        record.notes = str(exc)
        record.elapsed_ms = int((time.perf_counter() - started) * 1000)
        return record

    layers, backend = _active_backend()
    record.gpu_layers = layers
    record.backend = backend
    _max_side, max_tokens = READ_QUALITY.get(quality, READ_QUALITY[DEFAULT_QUALITY])

    stop_reason = ""
    text_seen: list[str] = []
    for index, total, images, chunks in iter_page_inputs(
            source, plan, max_pages=max_pages, quality=quality, progress=progress):
        if cancel is not None and cancel.is_set():
            stop_reason = "cancelled"
            break
        if time_budget and (time.perf_counter() - started) > time_budget:
            stop_reason = f"time budget of {time_budget:.0f}s reached"
            break

        elapsed = time.perf_counter() - started
        if progress:
            phase = "reading image" if images else "reading text"
            eta = ""
            if index:
                per_unit = elapsed / index
                if per_unit > 1 and total > 1:
                    eta = f" - about {int(per_unit * (total - index))}s left"
            progress(index, total, f"{phase} {index} of {total} "
                                   f"({elapsed:.0f}s elapsed{eta})")

        raw = _ask_model(llm, chunks, images, record, max_tokens=max_tokens)
        record.pages_read = index
        if raw is None:
            continue
        try:
            parsed = _parse_payload(raw)
        except (ValueError, ValidationError):
            continue
        _merge(record, _to_record(parsed, source, record.pages, date_order))
        if plan["kind"] == "text":
            text_seen.append(" ".join(chunks))

    units = record.pages_read
    record.pages_skipped = max(0, record.pages - units) if plan["kind"] != "image" else 0

    notes, consistent, total_was_derived = _reconcile(record)
    if not record.vendor and record.source_kind == "text":
        for line in " ".join(text_seen).splitlines():
            candidate = line.strip()
            if _looks_like_vendor(candidate):
                record.vendor = candidate[:80]
                break

    prune_notes = _prune_total_rows(record)

    # The wording gate needs text. A text-layer read can be checked; a pure pixel read
    # has no text to check, so the document type is recorded as unverified rather than
    # silently assumed to be an invoice.
    probe = " ".join(text_seen)
    invoice_like: bool | None
    signals: list[str] = []
    if probe.strip():
        invoice_like, signals = looks_like_invoice(probe)
    else:
        invoice_like = None

    record.confidence, record.status = _score(record, consistent, total_was_derived)
    item_problems = audit_line_items(record)
    if item_problems:
        # A row whose arithmetic does not close is wrong however plausible it looks,
        # so it must not be presented as a confident, complete extraction.
        record.confidence = round(max(0.0, record.confidence - 0.25), 3)
        if record.status == STATUS_OK:
            record.status = STATUS_PARTIAL
    if record.pages_skipped and record.status == STATUS_OK:
        # A truncated read must not be presented as a complete, confident one.
        record.confidence = round(max(0.0, record.confidence - 0.25), 3)
        record.status = STATUS_PARTIAL
    if invoice_like is False and record.status in (STATUS_OK, STATUS_PARTIAL):
        # Never let a confident-looking number through for a document that is not a bill.
        record.status = STATUS_REVIEW
        record.confidence = round(record.confidence * 0.4, 3)
        record.notes = ("no invoice wording found in the text - this may not be an "
                        "invoice; treat the values as unverified")

    extras: list[str] = [plan["note"] if record.source_kind in ("vision", "image") else ""]
    extras.append(f"read on {backend} at {quality} quality")
    if invoice_like is None:
        extras.append("document type not verified (no text layer to check)")
    if record.pages_skipped:
        extras.append(f"read {units} of {record.pages} page(s); "
                      f"{record.pages_skipped} not read - raise 'Pages to read' for the rest")
    if stop_reason:
        extras.append(f"stopped early: {stop_reason}")
    if record.currency:
        # The model supplies the code; a text-layer read can check it against what is
        # actually printed, a pixel read cannot. Either way the guess is made visible.
        if probe.strip():
            printed = (re.search(rf"\b{re.escape(record.currency)}\b", probe, re.I)
                       or any(sym in probe for sym in ("$", "€", "£", "₹", "¥")))
            if not printed:
                extras.append(f"currency {record.currency} not found in the text - "
                              "inferred by the model")
        else:
            extras.append(f"currency {record.currency} could not be verified "
                          "(no text layer)")
    if signals:
        extras.append(f"invoice signals: {', '.join(signals[:3])}")
    extras.extend(item_problems)
    record.notes = "; ".join(
        part for part in ([notes] + prune_notes + extras + [record.notes]) if part)
    record.elapsed_ms = int((time.perf_counter() - started) * 1000)
    return record


def extract_batch(paths: Iterable[str | Path], *, model_path: str | Path | None = None,
                  date_order: str = "dmy", vision_mode: str = "auto",
                  max_pages: int | None = DEFAULT_MAX_PAGES,
                  quality: str = DEFAULT_QUALITY, time_budget: float | None = None,
                  progress: ProgressCb | None = None, cancel=None,
                  on_result: Callable[[InvoiceRecord, int, int], None] | None = None,
                  ) -> list[InvoiceRecord]:
    """Extract many documents, honouring a ``threading.Event`` cancellation flag."""
    items = [str(path) for path in paths]
    total = len(items)
    results: list[InvoiceRecord] = []
    for index, path in enumerate(items, start=1):
        if cancel is not None and cancel.is_set():
            break
        if progress:
            progress(index, total, Path(path).name)
        # One pathological document must cost one row, not the whole batch.
        # extract_document already turns most failures into an error record, but
        # anything escaping it (memory exhaustion on a huge file, a failure inside
        # its own error handler) would otherwise discard every other result.
        try:
            record = extract_document(path, model_path=model_path, date_order=date_order,
                                      vision_mode=vision_mode, max_pages=max_pages,
                                      quality=quality, time_budget=time_budget, cancel=cancel)
        except Exception as exc:  # noqa: BLE001 - one bad file must not end the batch
            record = InvoiceRecord(source=path, status=STATUS_ERROR)
            record.notes = describe_failure(exc)[1]
            record.elapsed_ms = 0
        results.append(record)
        if on_result:
            on_result(record, index, total)
    return results
# ------------------------------------------------------------------------ exports

EXPORT_COLUMNS: tuple[tuple[str, str], ...] = (
    ("source", "File"), ("vendor", "Vendor"), ("invoice_number", "Invoice #"),
    ("invoice_date", "Date"), ("subtotal", "Subtotal"), ("tax_amount", "Tax"),
    ("grand_total", "Total"), ("currency", "Currency"), ("line_item_count", "Line items"),
    ("source_kind", "Read via"), ("confidence", "Confidence"), ("status_label", "Status"),
    ("notes", "Notes"),
)

EXPORT_FORMATS = ("csv", "xlsx", "json", "quickbooks")
_FLIP = str.maketrans("\u2013\u2014\u2018\u2019\u201c\u201d", "--''\"\"")


def _row_values(record: InvoiceRecord) -> list[object]:
    row = record.as_row()
    row["line_item_count"] = len(record.line_items)
    values: list[object] = []
    for key, _header in EXPORT_COLUMNS:
        value = row.get(key, "")
        values.append(value.translate(_FLIP) if isinstance(value, str) else value)
    return values


def export_csv(records: Sequence[InvoiceRecord], path: str | Path) -> Path:
    import csv
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow([header for _key, header in EXPORT_COLUMNS])
        for record in records:
            writer.writerow(_row_values(record))
    return target


def export_excel(records: Sequence[InvoiceRecord], path: str | Path) -> Path:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Invoices"
    headers = [header for _key, header in EXPORT_COLUMNS]
    header_fill = PatternFill("solid", fgColor="0F766E")
    header_font = Font(bold=True, color="FFFFFF")
    sheet.append(headers)
    for column, _header in enumerate(headers, start=1):
        cell = sheet.cell(row=1, column=column)
        cell.fill, cell.font = header_fill, header_font
        cell.alignment = Alignment(horizontal="center", vertical="center")
    for column, width in enumerate((34, 26, 18, 12, 14, 12, 14, 10, 12, 12, 16, 46), start=1):
        sheet.column_dimensions[get_column_letter(column)].width = width

    for record in records:
        sheet.append(_row_values(record))
    for index in range(2, sheet.max_row + 1):
        sheet.cell(row=index, column=11).number_format = "0%"
        for column in (5, 6, 7):
            sheet.cell(row=index, column=column).number_format = "#,##0.00"

    items = workbook.create_sheet("Line items")
    items.append(["File", "Description", "Quantity", "Unit price", "Amount"])
    for column in range(1, 6):
        cell = items.cell(row=1, column=column)
        cell.fill, cell.font = header_fill, header_font
    for column, width in enumerate((34, 52, 12, 14, 14), start=1):
        items.column_dimensions[get_column_letter(column)].width = width
    for record in records:
        for item in record.line_items:
            items.append([Path(record.source).name, item.description, item.quantity,
                          item.unit_price, item.amount])
    for index in range(2, items.max_row + 1):
        for column in (3, 4, 5):
            items.cell(row=index, column=column).number_format = "#,##0.00"
    items.freeze_panes = "A2"

    sheet.freeze_panes = "A2"
    sheet.auto_filter.ref = f"A1:{get_column_letter(len(headers))}{max(sheet.max_row, 1)}"
    workbook.save(target)
    return target


def export_json(records: Sequence[InvoiceRecord], path: str | Path) -> Path:
    from datetime import datetime
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "product": "zero-cloud-pro-vision",
        "engine": ENGINE_NAME,
        "gpu": gpu_available(),
        "exported_at": datetime.now().isoformat(timespec="seconds"),
        "count": len(records),
        "invoices": [{**record.to_dict(), "source_file": Path(record.source).name}
                     for record in records],
    }
    target.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return target


def export_quickbooks(records: Sequence[InvoiceRecord], path: str | Path) -> Path:
    """Write QuickBooks Online-compatible JSON.

    QuickBooks' ``Invoice`` entity wants ``TxnDate`` as ``YYYY-MM-DD`` and every money
    field as a *number*, not a formatted string, and it uses ``MetaData.CreateTime``.
    A bill has no QuickBooks equivalent, so a record read from a bill still maps onto an
    Invoice-shaped payload; ``PrivateNote`` keeps the provenance so the accountant can see
    which file it came from and that the figures were machine-read.

    Records whose line items do not close (see :func:`audit_line_items`) are still
    exported - the export is a transport, not a judgement - but ``Description`` records
    the uncertainty so it is visible downstream instead of silently believed.
    """
    from datetime import datetime

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    created = datetime.now().isoformat(timespec="seconds")

    invoices: list[dict] = []
    for record in records:
        problems = audit_line_items(record)
        line_items = []
        for index, item in enumerate(record.line_items, start=1):
            line_items.append({
                "Id": str(index),
                "DetailType": "SalesItemLineDetail",
                "Amount": item.amount,
                "Description": item.description,
                "SalesItemLineDetail": {
                    "Qty": item.quantity,
                    "UnitPrice": item.unit_price,
                },
            })

        note = f"source={Path(record.source).name}"
        if record.status != STATUS_OK:
            note += f"; status={record.status}; confidence={record.confidence}"
        if problems:
            note += "; line item arithmetic did not check out: " + "; ".join(problems)

        invoices.append({
            "DocNumber": record.invoice_number or None,
            "TxnDate": record.invoice_date or None,
            "DueDate": None,
            "VendorRef": {"name": record.vendor} if record.vendor else None,
            "CustomerMemo": {"value": record.notes} if record.notes else None,
            "PrivateNote": note,
            "CurrencyRef": {"value": record.currency} if record.currency else None,
            "TotalAmt": record.grand_total,
            "SubTotalAmt": record.subtotal,
            "TxnTaxDetail": ({"TotalTax": record.tax_amount}
                             if record.tax_amount is not None else None),
            "Line": line_items,
            "MetaData": {
                "CreateTime": created,
                "LastUpdatedTime": created,
                # QuickBooks requires a sparse-update key on any existing record.
                "sparse": True,
            },
        })

    payload = {
        "Invoice": invoices,
        "batchId": f"zerocloud-{created}",
        "product": "zero-cloud-pro-vision",
        "exported_at": created,
        "count": len(invoices),
    }
    target.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return target


def normalise_format(fmt: str) -> str:
    value = (fmt or "").lower().lstrip(".")
    if value == "excel":
        return "xlsx"
    if value in ("quickbooks", "qb", "quickbooks_json"):
        return "quickbooks"
    return value


def export_records(records: Sequence[InvoiceRecord], path: str | Path, fmt: str) -> Path:
    kind = normalise_format(fmt)
    if kind not in EXPORT_FORMATS:
        raise ValueError(f"unsupported export format: {fmt!r}")
    target = Path(path)
    if target.suffix.lower() != f".{kind}":
        target = target.with_suffix(f".{kind}")
    if kind == "csv":
        return export_csv(records, target)
    if kind == "xlsx":
        return export_excel(records, target)
    if kind == "quickbooks":
        return export_quickbooks(records, target)
    return export_json(records, target)


def export_all(records: Sequence[InvoiceRecord], directory: str | Path,
               stem: str = "invoices", formats: Sequence[str] = EXPORT_FORMATS,
               ) -> dict[str, str]:
    directory = Path(directory)
    written: dict[str, str] = {}
    for fmt in formats:
        kind = normalise_format(fmt)
        if kind in EXPORT_FORMATS:
            written[kind] = str(export_records(records, directory / f"{stem}.{kind}", kind))
    return written


def run_selftest(sample_path: str | Path, out_dir: str | Path) -> dict:
    """Engine self-test used by ``app.py --selftest`` and ``build_installer.py``."""
    started = time.perf_counter()
    sample_path, out_dir = Path(sample_path), Path(out_dir)
    report: dict = {
        "sample": str(sample_path), "sample_exists": sample_path.exists(),
        "engine": ENGINE_NAME, "python": sys.version.split()[0],
        "frozen": bool(getattr(sys, "frozen", False)), "ok": False,
    }
    if not sample_path.exists():
        report["error"] = "bundled sample document not found"
        return report

    status = model_status()
    report["model_status"] = status
    report["cuda_runtime_dirs"] = CUDA_DIRS
    if not status.get("ready"):
        missing = [name for name, info in status["files"].items() if not info.get("present")]
        report["error"] = f"model files missing: {', '.join(missing) or 'unknown'}"
        return report

    # Always read the sample as pixels: that is the path only this product can take, so it
    # is the one worth proving in a self-test.
    try:
        record = extract_document(sample_path, vision_mode="always")
        report["record"] = record.to_dict()
        if record.source_kind not in ("vision", "image"):
            report["error"] = f"expected a vision read, got {record.source_kind!r}"
        try:
            written = export_all([record], out_dir, stem="selftest_invoice")
        except Exception as exc:  # noqa: BLE001
            report["error"] = f"export failed: {type(exc).__name__}: {exc}"
            return report
    finally:
        # Release the ~3 GB model while stdout is still open. Left to the interpreter's
        # shutdown sequence, llama_cpp's Llama.__del__ raises "I/O operation on closed
        # file" and the process exits non-zero - which would make a perfectly good
        # self-test look like a failure to install.ps1 and to any CI check.
        unload_model()

    report["exports"] = written
    report["exports_non_empty"] = {
        fmt: (Path(path).exists() and Path(path).stat().st_size > 0)
        for fmt, path in written.items()}
    report["elapsed_ms"] = int((time.perf_counter() - started) * 1000)
    report["ok"] = bool(
        record.status in (STATUS_OK, STATUS_PARTIAL)
        and record.grand_total is not None
        and report["exports_non_empty"]
        and all(report["exports_non_empty"].values()))
    return report

