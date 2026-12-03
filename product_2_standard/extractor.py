"""Zero-Cloud Standard Edition - LLM-backed invoice extraction (fully local).

A small instruct model (Qwen2.5-1.5B-Instruct, Q4_K_M GGUF) runs on the CPU through
``llama-cpp-python``. Nothing leaves the machine.

How it differs from the Lite edition
------------------------------------
Lite uses label regexes over the text layer. Standard hands the raw page text to an LLM, so
it copes with unusual wording, multi-column layouts and multi-page tables - but it needs
arithmetic validation, because a 1.5B model can misread a number.

Reliability measures (in order of importance)
--------------------------------------------
1. **Grammar-constrained decoding.** Output is produced under a GBNF grammar derived from
   :data:`INVOICE_SCHEMA`, so the model *cannot* emit malformed JSON. This alone removes the
   most common failure mode of small models.
2. **Pydantic validation + bounded repair.** A response that fails validation is re-prompted
   with the specific error, at most twice.
3. **Arithmetic reconciliation.** ``subtotal + tax`` must equal the total; the third value is
   derived when exactly two are known, and disagreement lowers the confidence score.
4. **Explicit scan routing.** Image-only PDFs are reported as ``scanned`` rather than fed to
   the model as empty text.
"""

from __future__ import annotations

import json
import re
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Callable, Iterable, Sequence

import pdfplumber
from llama_cpp import Llama, LlamaGrammar
from pydantic import BaseModel, Field, ValidationError

import model_downloader

APP_NAME = "Zero-Cloud Standard"
ENGINE_NAME = "Qwen2.5-1.5B-Instruct (Q4_K_M, GGUF)"

STATUS_OK = "ok"
STATUS_PARTIAL = "partial"
STATUS_REVIEW = "review"        # values returned, but the document may not be an invoice
STATUS_SCANNED = "scanned"
STATUS_ERROR = "error"
STATUS_NEEDS_PASSWORD = "locked"   # password-protected PDF

STATUS_LABELS = {
    STATUS_OK: "Extracted",
    STATUS_PARTIAL: "Partial",
    STATUS_REVIEW: "Review needed",
    STATUS_SCANNED: "Scanned - use Pro Vision",
    STATUS_ERROR: "Error",
    STATUS_NEEDS_PASSWORD: "Password required",
}

#: Cheap signals that a document is actually a bill. Without this gate the model happily
#: declares an arbitrary number from a long report to be the "grand total" and reports it
#: with high confidence.
INVOICE_SIGNALS = ("invoice", "bill to", "invoice no", "invoice number", "invoice date",
                   "total due", "amount due", "balance due", "grand total", "subtotal",
                   "sales tax", "vat", "purchase order", "receipt", "amount payable",
                   "net amount", "tax invoice")

MIN_TEXT_CHARS = 25
CHUNK_CHARS = 6000            # keep a page group inside the 8k context
MAX_TOKENS = 640
MAX_REPAIRS = 2
N_CTX = 8192

#: Arithmetic on a real invoice is exact to the cent; the only slack needed is float
#: noise and a one-cent rounding line. An earlier *percentage* tolerance (1.5% of the
#: total) was the opposite of what is wanted: it silently accepted a wrong total on a
#: large bill - on a 20-crore invoice it tolerated a 30-lakh discrepancy.
MONEY_TOLERANCE = 0.05

#: Descriptions that are summary rows, not line items. Matched against the whole
#: description (word-bounded) so a genuine item such as "Tax consulting services" is
#: kept while a bare "Subtotal" or "Total Amount Due" row is dropped.
SUMMARY_ROW_RE = re.compile(
    r"^(?:sub\s*-?\s*total|total(?:\s+(?:amount|due|tax|invoice|excluding\s+tax|"
    r"incl(?:uding|\.)?\s+tax|for\s+this\s+invoice))?|grand\s+total|invoice\s+total|"
    r"net\s+(?:amount|total|payable)|amount\s+(?:due|payable)|balance\s+(?:due|payable)|"
    r"total\s+amount\s+due|tax(?:\s+amount)?|vat|gst|sales\s+tax|"
    r"discount|rounding|round\s*off|carried\s+forward|previous\s+balance|"
    r"computed\s+vs\.?\s+entered\s+actual\s+bills|amount\s+in\s+words)"
    r"\s*[:.\-]?\s*$", re.IGNORECASE)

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
    "You extract structured data from invoices. Reply with JSON only, no prose, no code "
    "fences. Rules: copy values exactly as printed; never invent values - use null for a "
    "number you cannot find and an empty string for text you cannot find. Dates must be "
    "ISO format YYYY-MM-DD. Currency must be a 3-letter code such as USD, EUR, GBP. "
    "Every line item must appear in line_items, with amount = quantity * unit_price."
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
    """One document plus what the model could determine, after validation."""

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
    """The GGUF weights are missing or unusable."""


_model_lock = threading.Lock()
_llm: Llama | None = None
_llm_path: Path | None = None
_grammar: LlamaGrammar | None = None


def grammar() -> LlamaGrammar:
    """Grammar-constrained decoding: the model can only emit schema-valid JSON."""
    global _grammar
    if _grammar is None:
        with _model_lock:
            if _grammar is None:
                _grammar = LlamaGrammar.from_json_schema(
                    json.dumps(INVOICE_SCHEMA), verbose=False)
    return _grammar


def model_status() -> dict:
    """Describe the model without loading it (used by the Settings page)."""
    directory = model_downloader.models_dir()
    found = model_downloader.find_model(model_downloader.TEXT_MODEL)
    if found is None:
        return {"ready": False, "loaded": _llm is not None,
                "message": f"not downloaded - expected {model_downloader.TEXT_MODEL.filename} "
                           f"in {directory}"}
    expected = model_downloader.resolve_sha256(model_downloader.TEXT_MODEL, found.parent)
    ok, message = model_downloader.verify(found, expected)
    return {"ready": ok, "loaded": _llm is not None, "path": str(found), "message": message,
            "size_mb": round(found.stat().st_size / 1024 / 1024, 1)}


def resolve_model_file(model_path: str | Path | None = None) -> Path | None:
    """Resolve ``model_path`` (a .gguf file *or* the folder holding it) to a file.

    The Settings page stores a folder, so a directory is searched via
    :func:`model_downloader.find_model`; anything else is taken as the file itself.
    ``None`` means "use the default search locations".
    """
    if not model_path:
        return model_downloader.find_model(model_downloader.TEXT_MODEL)
    candidate = Path(model_path)
    if candidate.is_dir():
        return model_downloader.find_model(model_downloader.TEXT_MODEL, candidate)
    return candidate


def load_model(model_path: str | Path | None = None, *, verbose: bool = False) -> Llama:
    """Load (once) and return the shared Llama instance. Thread-safe.

    ``model_path`` may be the .gguf file itself or the folder containing it - the
    Settings page stores a folder, and ``find_model`` resolves the file inside it.
    """
    global _llm, _llm_path
    path = resolve_model_file(model_path)
    if path is None or not Path(path).exists():
        raise ModelNotReady(
            f"{model_downloader.TEXT_MODEL.filename} not found - run model_downloader.py "
            f"or place the file in {model_downloader.models_dir()}")

    with _model_lock:
        if _llm is not None and _llm_path == path:
            return _llm
        if _llm is not None:
            try:
                _llm.close()
            except Exception:  # noqa: BLE001 - closing a live handle is best-effort
                pass
            _llm = None
        import os
        _llm = Llama(
            model_path=str(path),
            n_ctx=N_CTX,
            n_threads=max(1, min(8, (os.cpu_count() or 4))),
            n_gpu_layers=0,                 # Standard edition is CPU-only by design
            n_batch=512,
            verbose=verbose,
        )
        _llm_path = path
        return _llm


def unload_model() -> None:
    """Release the model (used by tests and when switching profiles)."""
    global _llm, _llm_path
    with _model_lock:
        if _llm is not None:
            try:
                _llm.close()
            except Exception:  # noqa: BLE001
                pass
        _llm, _llm_path = None, None


# ----------------------------------------------------------------- text intake

def extract_text(path: str | Path) -> tuple[list[str], int]:
    """Return per-page text and the page count."""
    texts: list[str] = []
    with pdfplumber.open(str(path)) as pdf:
        for page in pdf.pages:
            try:
                texts.append(page.extract_text() or "")
            except Exception:  # noqa: BLE001 - a bad page should not kill the document
                texts.append("")
        return texts, len(pdf.pages)


def chunk_pages(page_texts: Sequence[str]) -> list[str]:
    """Group pages so each prompt stays well inside the context window."""
    chunks: list[str] = []
    current: list[str] = []
    size = 0
    for index, text in enumerate(page_texts, start=1):
        block = f"--- page {index} ---\n{text}"
        if current and size + len(block) > CHUNK_CHARS:
            chunks.append("\n\n".join(current))
            current, size = [], 0
        current.append(block)
        size += len(block)
    if current:
        chunks.append("\n\n".join(current))
    return chunks or [""]


def _clean_number(value) -> float | None:
    """Parse a money/number token into a float, or None if it is not one.

    Handles the shapes that actually appear on invoices:

    * US grouping (`1,234.56`) and European grouping (`1.234,56`);
    * **Indian lakh/crore grouping** (`2,50,000`, `1,00,000.00`) - the old code read
      `2,50,000` as `2.50.000` and returned None, silently losing the amount;
    * 4-digit-group separators (`1234,567`, `1.234.567`);
    * accounting negatives: `(1,234.56)` and a trailing minus `1,234.56-`;
    * thin/non-breaking spaces and apostrophes used as group separators (`1'234.56`).

    A separator is only a decimal point when 1-2 digits follow it at the end of the
    token; otherwise every separator is a thousands group. That single rule resolves
    lakh grouping, EU grouping and `1,234` (which is 1234, not 1.234) at once.
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)

    text = str(value).strip()
    if not text:
        return None

    negative = False
    # (1,234.56) - parentheses are an accounting negative.
    if text.startswith("(") and text.endswith(")"):
        negative = True
        text = text[1:-1].strip()
    if text.endswith("-"):
        negative = True
        text = text[:-1].strip()
    if text.startswith("-"):
        negative = True
        text = text[1:].strip()

    # Drop currency symbols, letters and any other decoration; keep digits and separators.
    cleaned = re.sub(r"[^0-9.,]", "", text)
    if not cleaned or not re.search(r"\d", cleaned):
        return None

    magnitude = _parse_grouped_number(cleaned)
    if magnitude is None:
        return None
    return -magnitude if negative else magnitude


def _parse_grouped_number(cleaned: str) -> float | None:
    """Turn a digit/separator string into a value, treating a final 1-2 digit group
    as the decimal part and every other separator as a thousands group."""
    match = re.search(r"[.,](\d{1,2})$", cleaned)
    if match:
        integer_part = re.sub(r"[.,]", "", cleaned[:match.start()])
        fraction = match.group(1)
        candidate = f"{integer_part or '0'}.{fraction}"
    else:
        candidate = re.sub(r"[.,]", "", cleaned)
    if not re.fullmatch(r"\d+(?:\.\d+)?", candidate):
        return None
    try:
        return float(candidate)
    except ValueError:  # pragma: no cover - guarded by the regex above
        return None


MONTH_NAMES = {"jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6, "jul": 7,
              "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
              "sept": 9}


def _month_number(name: str) -> int | None:
    """Map a month word to its number.

    The key is truncated progressively: "sept" must match before "sep", and "march" must
    fall back to the 3-letter "mar" - a 4-character slice of "march" is "marc", which
    matches nothing.
    """
    key = name.lower().strip().rstrip(".")
    for candidate in (key, key[:4], key[:3]):
        if candidate in MONTH_NAMES:
            return MONTH_NAMES[candidate]
    return None


def _normalise_date(value: str, date_order: str = "dmy") -> str:
    """Keep ISO dates; coerce named/other formats to YYYY-MM-DD where unambiguous.

    The model is told to emit ISO, but it sometimes answers "March 14, 2026" or
    "14.03.2026", so those are normalised here rather than passed through. ``date_order``
    only decides how to read an *ambiguous* numeric date such as 03/04/2026.
    """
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
        if (date_order or "dmy").lower() == "mdy":
            month, day = first, second
        else:
            month, day = second, first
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

def _build_prompt(chunk: str, repair_hint: str = "") -> list[dict]:
    instruction = ("Extract this invoice into the JSON schema. Use null for any number you "
                   "cannot find and an empty string for any text you cannot find.")
    if repair_hint:
        instruction += f" Your previous answer was rejected: {repair_hint} Fix it now."
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"{instruction}\n\n{chunk}"},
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
    """Remove summary rows that the model emitted as if they were line items.

    Two passes, in order of confidence:

    1. **Label rows** - a description that is *exactly* a totals label ("Subtotal",
       "Total Amount Due", "VAT", ...). A real product name is never only a label.
    2. **Carried totals** - when more than one line remains and one line's amount
       equals the subtotal or grand total, that line is the total repeated among the
       items. Two genuine products never both equal the invoice total, so this fires
       on the real failure mode (a duplicated grand total doubling the reported total)
       without touching a single-line invoice.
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
    """Fold a later chunk's result in without clobbering data already found."""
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
    """Derive a missing amount from the other two, then verify the arithmetic.

    Returns ``(note, consistent, total_was_derived)``. ``total_was_derived`` is True
    when the grand total printed on the page was missing and had to be computed from
    subtotal+tax - in that case the total is a best guess, not a reading, and must not
    be advertised as a confident extraction.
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


_VENDOR_STOPWORDS = frozenset({
    "tax", "invoice", "receipt", "bill", "statement", "total", "amount", "due",
    "date", "no", "number", "page", "sales", "purchase", "order", "customer",
    "to", "from", "payment", "terms", "subtotal", "vat", "gst", "description",
})


def _looks_like_vendor(candidate: str) -> bool:
    """Guard the last-resort vendor guess against picking up boilerplate.

    The fallback grabs the first line with a few letters, which happily grabbed
    "Tax Invoice", a street address, or "Invoice Date: 01/02/2026". A vendor name has
    letters, is not a bare label, and carries no digits, currency symbols or @ signs.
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
    # A name made only of invoice boilerplate ("Tax Invoice", "Bill To") is not a vendor.
    if all(word.lower() in _VENDOR_STOPWORDS for word in words):
        return False
    if SUMMARY_ROW_RE.match(text) or SUMMARY_ROW_RE.match(text + ":"):
        return False
    return True


def looks_like_invoice(text: str) -> tuple[bool, list[str]]:
    """Does the document look like a bill rather than an arbitrary report?

    Two rules, both learned the hard way:

    * matching is **word-bounded** - a plain substring test matches "vat" inside
      "pri*vat*e" and "inno*vat*ive", which let a 7-page energy-audit report through the
      gate as if it were an invoice;
    * at least **two distinct** signals are required - a real bill trips many of them,
      while a report hits one or two by coincidence.
    """
    lowered = (text or "").lower()
    hits = [signal for signal in INVOICE_SIGNALS
            if re.search(rf"\b{re.escape(signal)}\b", lowered)]
    return len(hits) >= 2, hits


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
    # A total that adds up to something else is not a confirmed extraction, however
    # many fields were read: never label a mismatch as OK.
    if consistent is False and status == STATUS_OK:
        status = STATUS_PARTIAL
    # A total we had to compute is a best guess, not a reading.
    if total_was_derived and status == STATUS_OK:
        status = STATUS_PARTIAL
    return round(max(0.0, min(score, 1.0)), 3), status


def _ask_model(llm: Llama, chunk: str, record: InvoiceRecord) -> str | None:
    """One prompt plus a bounded repair loop. Returns accepted JSON text, or None."""
    hint = ""
    for _attempt in range(MAX_REPAIRS + 1):
        try:
            response = llm.create_chat_completion(
                messages=_build_prompt(chunk, hint),
                grammar=grammar(),
                temperature=0.0,
                max_tokens=MAX_TOKENS,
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


def extract_document(path: str | Path, *, model_path: str | Path | None = None,
                     date_order: str = "dmy", progress: ProgressCb | None = None,
                     cancel=None) -> InvoiceRecord:
    """Extract one PDF with the local LLM."""
    started = time.perf_counter()
    source = str(path)
    record = InvoiceRecord(source=source)

    try:
        page_texts, page_count = extract_text(source)
    except Exception as exc:  # noqa: BLE001
        record.status, record.notes = describe_failure(exc)
        record.elapsed_ms = int((time.perf_counter() - started) * 1000)
        return record

    record.pages = page_count
    if len("".join(page_texts).strip()) < MIN_TEXT_CHARS:
        record.status = STATUS_SCANNED
        estimate = max(1, min(page_count, 8)) * 2
        record.notes = (f"Scanned PDF - {page_count} page(s) with no text layer. Pro Vision "
                        f"can read it, but expect about {estimate} minutes on a CPU. "
                        f"Lite and Standard cannot read this file.")
        record.elapsed_ms = int((time.perf_counter() - started) * 1000)
        return record

    try:
        llm = load_model(model_path)
    except ModelNotReady as exc:
        record.status = STATUS_ERROR
        record.notes = str(exc)
        record.elapsed_ms = int((time.perf_counter() - started) * 1000)
        return record

    chunks = chunk_pages(page_texts)
    for index, chunk in enumerate(chunks, start=1):
        if cancel is not None and cancel.is_set():
            record.notes = "cancelled"
            break
        if progress:
            progress(index, len(chunks), Path(source).name)
        raw = _ask_model(llm, chunk, record)
        if raw is None:
            continue
        try:
            parsed = _parse_payload(raw)
        except (ValueError, ValidationError):
            continue
        _merge(record, _to_record(parsed, source, page_count, date_order))

    notes, consistent, total_was_derived = _reconcile(record)
    full_text = " ".join(page_texts)
    currency_inferred = False
    if not record.currency:
        for code in ("USD", "EUR", "GBP", "INR", "JPY", "CAD", "AUD", "CHF"):
            if re.search(rf"\b{code}\b", full_text):
                record.currency = code
                currency_inferred = True
                break
    if not record.vendor:
        for line in full_text.splitlines():
            candidate = line.strip()
            if _looks_like_vendor(candidate):
                record.vendor = candidate[:80]
                break
    prune_notes = _prune_total_rows(record)
    record.confidence, record.status = _score(record, consistent, total_was_derived)

    # A long report full of numbers is not an invoice. Refuse to present an invented
    # "grand total" as a confident extraction.
    invoice_like, signals = looks_like_invoice(full_text)
    extras: list[str] = []
    if not invoice_like and record.status in (STATUS_OK, STATUS_PARTIAL):
        record.status = STATUS_REVIEW
        record.confidence = round(record.confidence * 0.4, 3)
        extras.append("no invoice wording found in this document - it may not be an "
                      "invoice, so the values below are unverified")
    elif signals:
        extras.append(f"invoice signals: {', '.join(signals[:3])}")
    if currency_inferred:
        extras.append("currency inferred from document text, not printed on the invoice")

    record.notes = "; ".join(part for part in (notes, *prune_notes, *extras) if part)
    record.elapsed_ms = int((time.perf_counter() - started) * 1000)
    return record


def extract_batch(paths: Iterable[str | Path], *, model_path: str | Path | None = None,
                  date_order: str = "dmy",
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
                                      cancel=cancel)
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
    ("confidence", "Confidence"), ("status_label", "Status"), ("notes", "Notes"),
)

EXPORT_FORMATS = ("csv", "xlsx", "json")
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
    header_fill = PatternFill("solid", fgColor="7952B3")
    header_font = Font(bold=True, color="FFFFFF")
    sheet.append(headers)
    for column, _header in enumerate(headers, start=1):
        cell = sheet.cell(row=1, column=column)
        cell.fill, cell.font = header_fill, header_font
        cell.alignment = Alignment(horizontal="center", vertical="center")
    for column, width in enumerate((34, 26, 18, 12, 14, 12, 14, 10, 12, 12, 22, 46), start=1):
        sheet.column_dimensions[get_column_letter(column)].width = width

    for record in records:
        sheet.append(_row_values(record))
    for index in range(2, sheet.max_row + 1):
        sheet.cell(row=index, column=10).number_format = "0%"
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
        "product": "zero-cloud-standard",
        "engine": ENGINE_NAME,
        "exported_at": datetime.now().isoformat(timespec="seconds"),
        "count": len(records),
        "invoices": [{**record.to_dict(), "source_file": Path(record.source).name}
                     for record in records],
    }
    target.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return target


def normalise_format(fmt: str) -> str:
    value = (fmt or "").lower().lstrip(".")
    return "xlsx" if value == "excel" else value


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
        report["error"] = "bundled sample PDF not found"
        return report

    status = model_status()
    report["model_status"] = status
    if not status.get("ready"):
        report["error"] = status.get("message", "model not available")
        return report

    record = extract_document(sample_path)
    report["record"] = record.to_dict()
    try:
        written = export_all([record], out_dir, stem="selftest_invoice")
    except Exception as exc:  # noqa: BLE001
        report["error"] = f"export failed: {type(exc).__name__}: {exc}"
        return report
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

