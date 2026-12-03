"""Rule-based (pure Python) invoice extraction engine for Zero-Cloud Lite Edition.

No machine learning, no OCR, no network: ``pdfplumber`` provides the PDF text layer and a
layered regex/geometry engine derives the six commercial fields. Tuned to run on a 2 GB
machine with no GPU.

Design notes
------------
* Values are read **line-wise**, because invoice labels and their amounts share a visual
  line in the overwhelming majority of machine-generated invoices.
* A second, geometry-aware pass recovers values that live in a separate text column, using
  right-edge (``x1``) alignment of ``pdfplumber`` word boxes.
* When two of ``{subtotal, tax, grand_total}`` are present the third is derived, and the
  arithmetic is reused as a confidence signal.
* Numerical ambiguity ("1.234,56" vs "1,234.56") is resolved by inspecting separators
  rather than by assuming a locale.
* PDFs without a text layer are reported as ``scanned`` instead of returning blank fields,
  so the UI can route them to the Pro Vision edition.
"""

from __future__ import annotations

import csv
import json
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Callable, Iterable, Sequence

import pdfplumber

ProgressCb = Callable[[int, int, str], None]

STATUS_OK = "ok"
STATUS_PARTIAL = "partial"
STATUS_REVIEW = "review"
STATUS_SCANNED = "scanned"
STATUS_ERROR = "error"
STATUS_NEEDS_PASSWORD = "locked"   # password-protected PDF
STATUS_LABELS = {
    STATUS_OK: "Extracted",
    STATUS_PARTIAL: "Partial",
    STATUS_REVIEW: "Needs review",
    STATUS_SCANNED: "Scanned - use Pro Vision",
    STATUS_ERROR: "Error",
    STATUS_NEEDS_PASSWORD: "Password required",
}

#: Cheap word-bounded signals that a document is actually a bill. Without this gate a
#: long report full of numbers gets its arbitrary figures presented as invoice fields.
#: Two distinct hits are required - a real bill trips many, a report hits one by chance.
INVOICE_SIGNALS = ("invoice", "bill to", "invoice no", "invoice number", "invoice date",
                   "total due", "amount due", "balance due", "grand total", "subtotal",
                   "sales tax", "vat", "purchase order", "receipt", "amount payable",
                   "net amount", "tax invoice")

FIELD_ORDER = (
    "vendor",
    "invoice_number",
    "invoice_date",
    "subtotal",
    "tax_amount",
    "grand_total",
)

# A page holding fewer than this many characters is treated as having no text layer.
MIN_TEXT_CHARS = 25


@dataclass
class InvoiceRecord:
    """One input document and everything the engine could determine about it."""

    source: str = ""
    status: str = STATUS_PARTIAL
    vendor: str = ""
    invoice_number: str = ""
    invoice_date: str = ""          # normalised ISO-8601 (YYYY-MM-DD)
    subtotal: float | None = None
    tax_amount: float | None = None
    grand_total: float | None = None
    currency: str = ""
    pages: int = 0
    confidence: float = 0.0
    notes: str = ""
    notes_extra: str = ""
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
        row["confidence"] = round(self.confidence, 3)
        row["status_label"] = STATUS_LABELS.get(self.status, self.status)
        return row

    def to_dict(self) -> dict[str, object]:
        return self.as_row()


# --------------------------------------------------------------------------- numbers

CURRENCY_SYMBOLS = {
    "$": "USD", "US$": "USD", "€": "EUR", "£": "GBP", "₹": "INR",
    "¥": "JPY", "R$": "BRL", "CHF": "CHF", "C$": "CAD", "A$": "AUD",
}
CURRENCY_CODES = ("USD", "EUR", "GBP", "INR", "JPY", "CHF", "CAD", "AUD", "BRL")

_NUM_BODY = r"\d{1,3}(?:[ \u00a0,.'\u2019]\d{3})*(?:[.,]\d{1,2})?|\d+(?:[.,]\d{1,2})?"

AMOUNT_RE = re.compile(
    r"(?P<sign>[-+(])?\s*"
    r"(?:(?P<cur>[₹$€£¥]|R\$|C\$|A\$|US\$|CHF|" + "|".join(CURRENCY_CODES) + r")\s*)?"
    r"(?P<num>" + _NUM_BODY + r")"
    r"\s*(?P<close>\))?"
)

BARE_NUMBER_RE = re.compile(_NUM_BODY)
DATE_HINT_RE = re.compile(r"\d{1,4}[/.-]\d{1,2}[/.-]\d{2,4}|[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{4}")


#: Arithmetic on an invoice is exact to the cent; only float noise and a one-cent
#: rounding line need slack. A percentage tolerance was the opposite of what is wanted
#: - it silently accepted a wrong total on exactly the large invoices where the error
#: matters most.
MONEY_TOLERANCE = 0.05


def parse_amount(raw: object) -> float | None:
    """Parse a monetary token, resolving '.'/',' ambiguity from the separator pattern.

    A separator is a **decimal point** only when 1-2 digits follow it at the end of the
    token; every other separator is a thousands group. One rule covers US (`1,234.56`),
    European (`1.234,56`) and **Indian lakh** grouping (`2,50,000`, `1,00,000.00`) -
    the old parser turned `2,50,000` into `2.50.000` and returned None. Accounting
    negatives (`(1,234.56)`, `1,234.56-`) are also recognised.
    """
    if raw is None:
        return None
    token = str(raw).strip().replace("\u00a0", " ").replace(" ", "").replace("'", "")
    if not token:
        return None

    negative = False
    if token.startswith("(") and token.endswith(")"):
        negative = True
        token = token[1:-1]
    if token.endswith("-"):
        negative = True
        token = token[:-1]
    if token.startswith("-"):
        negative = True
        token = token[1:]
    token = re.sub(r"(?i)[a-z$€£¥₹]", "", token)
    if not token or not re.search(r"\d", token):
        return None

    decimal = re.search(r"[.,](\d{1,2})$", token)
    if decimal:
        whole = re.sub(r"[.,]", "", token[:decimal.start()]) or "0"
        token = f"{whole}.{decimal.group(1)}"
    else:
        token = re.sub(r"[.,]", "", token)

    if not re.fullmatch(r"\d+(?:\.\d+)?", token):
        return None
    try:
        value = float(token)
    except ValueError:  # pragma: no cover - guarded by the regex above
        return None
    return -value if negative else value


def detect_currency(text: str) -> str:
    """Best-effort currency code for a document (symbol first, then ISO code)."""
    for symbol in ("US$", "R$", "C$", "A$", "CHF", "₹", "$", "€", "£", "¥"):
        if symbol in text:
            return CURRENCY_SYMBOLS.get(symbol, symbol.strip("$"))
    upper = text.upper()
    for code in CURRENCY_CODES:
        if re.search(rf"\b{code}\b", upper):
            return code
    return ""


# ----------------------------------------------------------------------------- dates

MONTHS = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "sept": 9, "oct": 10, "nov": 11, "dec": 12,
}

DATE_PATTERNS = (
    ("iso", re.compile(r"\b(?P<y>\d{4})[/-](?P<m>\d{1,2})[/-](?P<d>\d{1,2})\b")),
    ("named", re.compile(
        r"\b(?P<d>\d{1,2})(?:st|nd|rd|th)?[\s,-]+(?P<mon>[A-Za-z]{3,9})\.?[\s,-]+(?P<y>\d{2,4})\b")),
    ("named_us", re.compile(
        r"\b(?P<mon>[A-Za-z]{3,9})\.?[\s,-]+(?P<d>\d{1,2})(?:st|nd|rd|th)?,?[\s,-]+(?P<y>\d{2,4})\b")),
    ("numeric", re.compile(r"\b(?P<a>\d{1,2})[/.-](?P<b>\d{1,2})[/.-](?P<y>\d{2,4})\b")),
)


def _expand_year(raw: str) -> int:
    year = int(raw)
    if year < 100:
        return 2000 + year if year < 70 else 1900 + year
    return year


def _safe_iso(year: int, month: int, day: int) -> str:
    try:
        return date(year, month, day).isoformat()
    except ValueError:
        return ""


def parse_date(text: str, date_order: str = "dmy") -> str:
    """Extract the first plausible date from ``text`` and normalise it to ISO-8601."""
    if not text:
        return ""
    for kind, pattern in DATE_PATTERNS:
        for match in pattern.finditer(text):
            groups = match.groupdict()
            if kind == "iso":
                iso = _safe_iso(int(groups["y"]), int(groups["m"]), int(groups["d"]))
                if iso:
                    return iso
                continue
            if kind in ("named", "named_us"):
                key = groups["mon"][:4].lower()
                month = MONTHS.get(key) or MONTHS.get(key[:3])
                if not month:
                    continue
                iso = _safe_iso(_expand_year(groups["y"]), month, int(groups["d"]))
                if iso:
                    return iso
                continue
            first, second, year = int(groups["a"]), int(groups["b"]), _expand_year(groups["y"])
            order = (date_order or "dmy").lower()
            if order == "ymd":
                continue
            month, day = (first, second) if order == "mdy" else (second, first)
            iso = _safe_iso(year, month, day) or _safe_iso(year, day, month)
            if iso:
                return iso
    return ""


# ---------------------------------------------------------------------------- labels
#
# Ordered most-specific first: "grand total" must win before a bare "total", and the bare
# "total" pattern deliberately cannot match inside "Subtotal" (no word boundary there).
#
# SPECIFIC_LABELS marks the patterns that identify a field *unambiguously* on their own.
# _search_amount sweeps the whole document for those before accepting a generic label,
# because otherwise whichever generic word appears first on the page wins. A real invoice
# can contain "TOTAL DISCOUNT 50.00" and "AMOUNT DUE 1,050.00"; taking the first "total"
# encountered returned the 50.00 discount as the grand total - a silent, confident 20x
# error. Specificity has to beat document order.
LABEL_PATTERNS: dict[str, tuple[re.Pattern[str], ...]] = {
    "grand_total": tuple(re.compile(p, re.I) for p in (
        r"grand\s*total",
        r"total\s*amount\s*due",
        r"amount\s*due",
        r"balance\s*due",
        r"total\s*payable",
        r"invoice\s*total",
        # Bare "total". The negative lookahead rejects "total tax", "total excl. VAT",
        # "total discount" and friends - a *component* line, not the total. "incl" is NOT
        # rejected: on a tax-inclusive invoice "Total incl. VAT" is the total, which is why
        # only the tax-excluding variants (excl/excluding/before) are filtered here. Those
        # are caught by the subtotal vocabulary instead.
        r"\btotal\b(?!\s*-?\s*(?:tax|vat|gst|excl|excluding"
        r"|before|net|disc|discount|discounts|saving|savings|rebate"
        r"|less|deduct\w*|credit|paid|items?\b|qty|quantity|units?\b))",
    )),
    "subtotal": tuple(re.compile(p, re.I) for p in (
        r"sub\s*-?\s*total",
        r"net\s*(?:amount|total)",
        r"total\s*(?:excl|excluding|before)\s*(?:tax|vat|gst)",
        r"amount\s*(?:excl|excluding|before)\s*(?:tax|vat|gst)",
        r"taxable\s*(?:amount|value)",
    )),
    "tax_amount": tuple(re.compile(p, re.I) for p in (
        r"(?:sales\s*)?tax\b",
        r"\bvat\b",
        r"\bgst\b",
        r"\bigst\b",
        r"\bcgst\b",
        r"\bsgst\b",
        r"\bhst\b",
    )),
    "invoice_number": tuple(re.compile(p, re.I) for p in (
        r"invoice\s*(?:no|number|num|#)\s*\.?",
        r"inv\.?\s*(?:no|num|#)\s*\.?",
        r"invoice\s*ref(?:erence)?\s*\.?",
        r"document\s*(?:no|number|#)\s*\.?",
        r"\bdoc\.?\s*(?:no|number|#)\s*\.?",
        r"bill\s*(?:no|number|#)\s*\.?",
    )),
    "invoice_date": tuple(re.compile(p, re.I) for p in (
        r"invoice\s*date",
        r"date\s*of\s*issue",
        r"issue\s*date",
        r"\bdated?\b",
    )),
    "vendor": tuple(re.compile(p, re.I) for p in (
        r"vendor\s*(?:name)?",
        r"seller\s*(?:name)?",
        r"supplier\s*(?:name)?",
        r"billed?\s*by",
        r"from",
    )),
}

SUB_TOTAL_LABEL = re.compile(r"sub\s*-?\s*total|net\s*(?:amount|total)|taxable", re.I)
LABEL_SEPARATOR_RE = re.compile(r"^[\s:.\-#\u00a0]+")
INVOICE_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-/_]{2,}")

# Indices (within LABEL_PATTERNS[field]) of patterns that identify the field on their own.
# Everything not listed is generic and is only searched after a whole-document sweep of the
# specific ones. Only grand_total needs this: "total" appears in many roles ("total
# discount", "total tax", "total items"), whereas the other five fields have dedicated
# vocabulary that is not worth gating.
SPECIFIC_LABELS: dict[str, frozenset[int]] = {
    "grand_total": frozenset(range(6)),      # all but the bare "\btotal\b"
}

# Words that name a *component* of the total rather than the total itself. Applied to every
# candidate line regardless of which pattern matched, so no future pattern tweak can let
# "Total Discount" be mistaken for the total.
TOTAL_COMPONENT_LABEL = re.compile(
    r"\b(?:disc\w*|saving|savings|rebate|deduct\w*|credit|less|shipping|freight"
    r"|handling|round(?:ing)?\s*off)\b", re.I)


def _row_matches(text: str, patterns: Sequence[re.Pattern[str]]) -> bool:
    return any(pattern.search(text) for pattern in patterns)


def _label_tail(line: str, patterns: Sequence[re.Pattern[str]]) -> str | None:
    """Return the text following the first matching label, or ``None`` if no label matched."""
    for pattern in patterns:
        match = pattern.search(line)
        if match:
            return LABEL_SEPARATOR_RE.sub("", line[match.end():])
    return None


def _amounts_in(text: str, skip_percent: bool = True) -> list[float]:
    """All monetary values in ``text``, in order of appearance.

    ``skip_percent`` drops rate tokens such as the ``10`` in ``Tax (10%): 125.00`` so the
    charged amount is not confused with the tax rate.
    """
    values: list[float] = []
    for match in AMOUNT_RE.finditer(text or ""):
        if skip_percent:
            rest = text[match.end():match.end() + 1]
            if rest.strip().startswith("%"):
                continue
        value = parse_amount(match.group("num"))
        if value is not None:
            values.append(value)
    return values


def _first_amount_in(text: str, skip_percent: bool = True) -> float | None:
    values = _amounts_in(text, skip_percent)
    return values[0] if values else None


def _last_amount_in(text: str, skip_percent: bool = True) -> float | None:
    values = _amounts_in(text, skip_percent)
    return values[-1] if values else None


# ------------------------------------------------------------------ geometry helper

def _word_rows(words: Sequence[dict], tolerance: float = 3.0) -> list[dict]:
    """Group pdfplumber words into visual rows, keeping right-edge information."""
    buckets: dict[int, list[dict]] = {}
    for word in words:
        buckets.setdefault(round(float(word.get("top", 0)) / tolerance), []).append(word)

    rows: list[dict] = []
    for key in sorted(buckets):
        items = sorted(buckets[key], key=lambda w: float(w.get("x0", 0)))
        rows.append({
            "top": min(float(w.get("top", 0)) for w in items),
            "text": " ".join(str(w.get("text", "")) for w in items),
            "words": items,
            "x1_max": max(float(w.get("x1", 0)) for w in items),
        })
    return rows


def _is_numeric_token(token: str) -> bool:
    """True for amount-like tokens such as ``1,250.00`` or ``125,00`` (not words)."""
    cleaned = str(token or "").strip().rstrip("%")
    cleaned = re.sub(r"(?i)[a-z$€£¥₹]", "", cleaned)
    cleaned = cleaned.strip("+-()")
    return bool(cleaned) and bool(re.fullmatch(r"[\d.,'\u2019 \u00a0]+", cleaned))


def _geometry_amount(rows: Sequence[dict], patterns: Sequence[re.Pattern[str]],
                     max_rows_below: int = 2, min_column_offset: float = 40.0) -> float | None:
    """Recover an amount whose label sits in a different text column than its value.

    Invoices frequently place labels and amounts in separate aligned columns, so the value
    is not part of the label's own string. Two shapes are handled:

    1. the amount shares the label's row but sits further right;
    2. the label's row is empty and the next row holds nothing but a right-aligned number
       (which must be offset to a column further right, so line-item rows are not matched).
    """
    for index, row in enumerate(rows):
        if not _row_matches(row["text"], patterns):
            continue

        label_end = row["x1_max"]
        for pattern in patterns:
            for word in row["words"]:
                if pattern.search(str(word.get("text", ""))):
                    label_end = min(label_end, float(word.get("x1", 0)))
                    break

        for word in reversed([w for w in row["words"] if float(w.get("x0", 0)) >= label_end - 1]):
            value = parse_amount(word.get("text"))
            if value is not None:
                return value

        for below in rows[index + 1: index + 1 + max_rows_below]:
            if below["x1_max"] - row["x1_max"] < min_column_offset:
                continue
            tokens = [str(w.get("text", "")) for w in below["words"]]
            if not tokens or not all(_is_numeric_token(token) for token in tokens):
                continue
            value = parse_amount(tokens[-1])
            if value is not None:
                return value
    return None


# ------------------------------------------------------------------- field finders

def _candidate_lines(text: str, patterns: Sequence[re.Pattern[str]],
                     field_name: str) -> list[tuple[int, str]]:
    """Lines that plausibly label ``field_name``, with their line index."""
    out: list[tuple[int, str]] = []
    for index, line in enumerate((text or "").splitlines()):
        if field_name == "grand_total" and SUB_TOTAL_LABEL.search(line):
            continue
        # A line naming a component of the total (discount, shipping, rebate...) can never
        # be the total itself, however its label is worded.
        if field_name == "grand_total" and TOTAL_COMPONENT_LABEL.search(line):
            continue
        if _row_matches(line, patterns):
            out.append((index, line))
    return out


def _amount_from_candidates(sources: Sequence[tuple[str, Sequence[dict]]],
                            field_name: str,
                            patterns: Sequence[re.Pattern[str]]) -> float | None:
    """Line-wise then geometry extraction using only ``patterns``."""
    for text, rows in sources:
        lines = (text or "").splitlines()
        for index, line in _candidate_lines(text, patterns, field_name):
            tail = _label_tail(line, patterns) or ""
            value = _last_amount_in(tail)
            if value is not None:
                return value
            for follow in lines[index + 1: index + 3]:
                value = _first_amount_in(follow)
                if value is not None:
                    return value
        value = _geometry_amount(rows, patterns)
        if value is not None:
            return value
    return None


def _search_amount(sources: Sequence[tuple[str, Sequence[dict]]], field_name: str) -> float | None:
    """Find a monetary field, trying line-wise parsing then the geometry pass.

    Fields listed in ``SPECIFIC_LABELS`` are searched across the **whole document** before
    any generic label is considered. Without this, a generic word appearing early on the
    page ("TOTAL DISCOUNT 50.00") beat the real total further down ("AMOUNT DUE 1,050.00")
    purely by position, and the result looked confident because reconciliation then derived
    a subtotal that agreed with the wrong total.
    """
    patterns = LABEL_PATTERNS[field_name]
    specific_ids = SPECIFIC_LABELS.get(field_name)
    if specific_ids is None:
        return _amount_from_candidates(sources, field_name, patterns)

    specific = tuple(p for i, p in enumerate(patterns) if i in specific_ids)
    generic = tuple(p for i, p in enumerate(patterns) if i not in specific_ids)
    if specific:
        value = _amount_from_candidates(sources, field_name, specific)
        if value is not None:
            return value
    if generic:
        return _amount_from_candidates(sources, field_name, generic)
    return None


def _search_text(sources: Sequence[tuple[str, Sequence[dict]]], field_name: str,
                 extractor: Callable[[str], str]) -> str:
    patterns = LABEL_PATTERNS[field_name]
    for text, _rows in sources:
        for line in (text or "").splitlines():
            if not _row_matches(line, patterns):
                continue
            tail = (_label_tail(line, patterns) or "").strip()
            value = extractor(tail)
            if value:
                return value
    return ""


def _clean_invoice_number(tail: str) -> str:
    if not tail:
        return ""
    match = INVOICE_TOKEN_RE.search(tail)
    if not match:
        return ""
    value = match.group(0).strip(".-_/")
    return value if re.search(r"\d", value) else ""


def _clean_name(text: str) -> str:
    cleaned = re.sub(r"\s{2,}", " ", (text or "").strip())
    return cleaned.strip(" \t:;,.-\u00a0")[:80]


def _looks_like_name(text: str) -> bool:
    candidate = (text or "").strip()
    if not 3 <= len(candidate) <= 70:
        return False
    if DATE_HINT_RE.search(candidate) or _amounts_in(candidate):
        return False
    if sum(ch.isalpha() for ch in candidate) < 3:
        return False
    return not _row_matches(candidate, [p for pats in LABEL_PATTERNS.values() for p in pats])


def _search_vendor(sources: Sequence[tuple[str, Sequence[dict]]]) -> str:
    for text, _rows in sources:
        lines = [(line or "").strip() for line in (text or "").splitlines()]
        for index, line in enumerate(lines):
            if not _row_matches(line, LABEL_PATTERNS["vendor"]):
                continue
            tail = (_label_tail(line, LABEL_PATTERNS["vendor"]) or "").strip(" :.-")
            if _looks_like_name(tail):
                return _clean_name(tail)
            for follow in lines[index + 1: index + 3]:
                if _looks_like_name(follow):
                    return _clean_name(follow)

    # Fallback: the letterhead is normally the first substantive, non-numeric line.
    for text, _rows in sources:
        for line in (text or "").splitlines():
            if _looks_like_name(line):
                return _clean_name(line)
    return ""


def _largest_amount(text: str) -> float | None:
    values = [value for value in _amounts_in(text) if value > 0]
    return max(values) if values else None


# ------------------------------------------------------------------- reconciliation

FIELD_WEIGHTS = {
    "vendor": 0.10, "invoice_number": 0.20, "invoice_date": 0.15,
    "subtotal": 0.15, "tax_amount": 0.15, "grand_total": 0.25,
}
KEY_FIELDS = ("grand_total", "vendor", "invoice_number")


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
    """Derive a missing amount from the other two and verify the arithmetic.

    Returns ``(notes, consistent, total_was_derived)``.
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
            notes.append(
                "arithmetic consistent" if consistent else
                f"arithmetic mismatch (subtotal+tax={expected:.2f} vs total="
                f"{record.grand_total:.2f})"
            )
    return "; ".join(notes), consistent, total_was_derived


def _score(record: InvoiceRecord, consistent: bool | None,
           total_was_derived: bool = False) -> tuple[float, str]:
    found = record.found_fields()
    score = sum(weight for name, weight in FIELD_WEIGHTS.items() if found[name])
    if consistent is True:
        score = min(1.0, score + 0.05)
    elif consistent is False:
        score = max(0.0, score - 0.10)

    key_ok = all(found[name] for name in KEY_FIELDS)
    status = STATUS_OK if key_ok or sum(found.values()) >= 5 else STATUS_PARTIAL

    # A total that adds up to something else is not a confirmed extraction, however
    # many fields were read: never label a mismatch as OK.
    if consistent is False and status == STATUS_OK:
        status = STATUS_PARTIAL

    # A grand total that was *computed* rather than read off the document is not
    # evidence of anything: the arithmetic check that would normally corroborate it is
    # circular, because subtotal and tax were the inputs used to derive it. Cap the score
    # so the row is visibly less trustworthy than one where the total was actually read.
    if total_was_derived and status == STATUS_OK:
        score = min(score, 0.85)
        status = STATUS_PARTIAL
        record.notes_extra = "grand total was derived, not read from the document"
    return round(min(score, 1.0), 3), status


# -------------------------------------------------------------------------- engine

def extract_document(path: str | Path, *, date_order: str = "dmy",
                     progress: ProgressCb | None = None) -> InvoiceRecord:
    """Extract the six commercial fields from a single PDF."""
    started = time.perf_counter()
    source = str(path)
    record = InvoiceRecord(source=source)
    page_texts: list[str] = []
    page_rows: list[list[dict]] = []

    try:
        with pdfplumber.open(source) as pdf:
            record.pages = len(pdf.pages)
            for index, page in enumerate(pdf.pages):
                if progress:
                    progress(index + 1, record.pages, Path(source).name)
                page_texts.append(page.extract_text() or "")
                try:
                    page_rows.append(_word_rows(page.extract_words() or []))
                except Exception:  # noqa: BLE001 - geometry is an optional enhancement
                    page_rows.append([])
    except Exception as exc:  # noqa: BLE001 - surfaced to the user as a row-level error
        record.status, record.notes = describe_failure(exc)
        record.elapsed_ms = int((time.perf_counter() - started) * 1000)
        return record

    full_text = "\n".join(page_texts)
    if len(full_text.strip()) < MIN_TEXT_CHARS:
        record.status = STATUS_SCANNED
        estimate = max(1, min(record.pages, 8)) * 2
        record.notes = (f"Scanned PDF - {record.pages} page(s) with no text layer, so there "
                        f"is nothing for the rule engine to read. Pro Vision reads pixels and "
                        f"can handle it, but expect about {estimate} minutes on a CPU. "
                        f"Lite cannot read this file.")
        record.elapsed_ms = int((time.perf_counter() - started) * 1000)
        return record

    forward = list(zip(page_texts, page_rows))
    totals_first = forward[-1:] + forward[:-1]      # totals normally live on the last page

    record.currency = detect_currency(full_text)
    # detect_currency maps a bare symbol ("$") to a code (USD) without the document
    # ever printing it - a useful guess, but it must be flagged so it cannot be
    # mistaken for a printed value.
    currency_inferred = bool(record.currency) and not re.search(
        rf"\b{re.escape(record.currency)}\b", full_text.upper())
    record.subtotal = _search_amount(totals_first, "subtotal")
    record.tax_amount = _search_amount(totals_first, "tax_amount")
    record.grand_total = _search_amount(totals_first, "grand_total")
    if record.grand_total is None:
        record.grand_total = _largest_amount(page_texts[-1]) or _largest_amount(full_text)

    record.vendor = _search_vendor(forward)
    record.invoice_number = _search_text(forward, "invoice_number", _clean_invoice_number)
    record.invoice_date = _search_text(
        forward, "invoice_date", lambda tail: parse_date(tail, date_order))
    if not record.invoice_date:
        record.invoice_date = parse_date(full_text, date_order)

    notes, consistent, total_was_derived = _reconcile(record)
    record.confidence, record.status = _score(record, consistent, total_was_derived)

    # A long report full of numbers is not an invoice. Refuse to present extracted
    # figures as confident when the document never says it is a bill.
    lowered = full_text.lower()
    hits = [s for s in INVOICE_SIGNALS
            if re.search(rf"\b{re.escape(s)}\b", lowered)]
    if len(hits) < 2 and record.status in (STATUS_OK, STATUS_PARTIAL):
        record.status = STATUS_REVIEW
        record.confidence = round(record.confidence * 0.4, 3)
        notes = "; ".join(part for part in (
            notes, "no invoice wording found in this document - it may not be an "
                   "invoice, so the values below are unverified") if part)
    if currency_inferred:
        notes = "; ".join(part for part in (
            notes, f"currency {record.currency} inferred from a symbol - "
                   "not printed as a code") if part)
    if record.notes_extra:
        notes = f"{notes}; {record.notes_extra}" if notes else record.notes_extra
    record.notes = notes
    record.elapsed_ms = int((time.perf_counter() - started) * 1000)
    return record


def extract_batch(paths: Iterable[str | Path], *, date_order: str = "dmy",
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
        # One pathological document must cost one row, not the whole batch. extract_document
        # already converts most failures into an error record, but anything that escapes it
        # (memory exhaustion on a huge file, a failure inside the error handler) would
        # otherwise discard every other result in the run.
        try:
            record = extract_document(path, date_order=date_order)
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
    ("source", "File"),
    ("vendor", "Vendor"),
    ("invoice_number", "Invoice #"),
    ("invoice_date", "Date"),
    ("subtotal", "Subtotal"),
    ("tax_amount", "Tax"),
    ("grand_total", "Total"),
    ("currency", "Currency"),
    ("confidence", "Confidence"),
    ("status_label", "Status"),
    ("notes", "Notes"),
)

EXPORT_FORMATS = ("csv", "xlsx", "json")

_FLIP = str.maketrans("\u2013\u2014\u2018\u2019\u201c\u201d", "--''\"\"")


def _row_values(record: InvoiceRecord) -> list[object]:
    row = record.as_row()
    values: list[object] = []
    for key, _header in EXPORT_COLUMNS:
        value = row.get(key, "")
        if isinstance(value, str):
            value = value.translate(_FLIP)
        values.append(value)
    return values


def export_csv(records: Sequence[InvoiceRecord], path: str | Path) -> Path:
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

    header_fill = PatternFill("solid", fgColor="7952B3")
    header_font = Font(bold=True, color="FFFFFF")
    headers = [header for _key, header in EXPORT_COLUMNS]
    sheet.append(headers)
    for column, _header in enumerate(headers, start=1):
        cell = sheet.cell(row=1, column=column)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center")

    widths = (34, 26, 18, 12, 14, 12, 14, 10, 12, 22, 46)
    for column, width in enumerate(widths, start=1):
        sheet.column_dimensions[get_column_letter(column)].width = width

    for record in records:
        sheet.append(_row_values(record))

    for index in range(2, sheet.max_row + 1):
        sheet.cell(row=index, column=9).number_format = "0%"
        for column in (5, 6, 7):
            sheet.cell(row=index, column=column).number_format = "#,##0.00"

    sheet.freeze_panes = "A2"
    sheet.auto_filter.ref = f"A1:{get_column_letter(len(headers))}{max(sheet.max_row, 1)}"
    workbook.save(target)
    return target


def export_json(records: Sequence[InvoiceRecord], path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "product": "zero-cloud-lite",
        "exported_at": datetime.now().isoformat(timespec="seconds"),
        "count": len(records),
        "invoices": [
            {**record.to_dict(), "source_file": Path(record.source).name}
            for record in records
        ],
    }
    with target.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    return target


def normalise_format(fmt: str) -> str:
    value = (fmt or "").lower().lstrip(".")
    return "xlsx" if value == "excel" else value


def export_records(records: Sequence[InvoiceRecord], path: str | Path, fmt: str) -> Path:
    """Export to one of :data:`EXPORT_FORMATS`, forcing the matching extension."""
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
    """Write every requested format; returns ``{format: path}`` for what succeeded."""
    directory = Path(directory)
    written: dict[str, str] = {}
    for fmt in formats:
        kind = normalise_format(fmt)
        if kind not in EXPORT_FORMATS:
            continue
        written[kind] = str(
            export_records(records, directory / f"{stem}.{kind}", kind))
    return written



def _hostile_checks(sample_path: Path) -> list[dict]:
    """Run the corrupt/locked documents through the engine and record what happened.

    Returns one entry per case so a failure names itself in the self-test report.
    """
    base = sample_path.parent
    locked = base / "password_protected.pdf"
    cases = [
        ("password_protected", locked, STATUS_NEEDS_PASSWORD),
        ("empty_file", base / "_selftest_empty.pdf", STATUS_ERROR),
        ("not_a_pdf", base / "_selftest_text.pdf", STATUS_ERROR),
    ]

    results: list[dict] = []
    scratch = base.parent / "_selftest_tmp"
    scratch.mkdir(parents=True, exist_ok=True)
    (scratch / "empty.pdf").write_bytes(b"")
    (scratch / "text.pdf").write_bytes(b"this is not a pdf at all\n" * 4)
    cases[1] = ("empty_file", scratch / "empty.pdf", STATUS_ERROR)
    cases[2] = ("not_a_pdf", scratch / "text.pdf", STATUS_ERROR)

    for name, path, expected in cases:
        try:
            if not path.exists():
                results.append({"case": name, "ok": False,
                                "detail": f"fixture missing: {path.name}"})
                continue
            record = extract_document(path)
            ok = record.status == expected
            # A locked or corrupt document must never look like a successful extraction.
            if ok:
                ok = record.grand_total is None or expected != STATUS_ERROR
            results.append({"case": name, "ok": ok, "status": record.status,
                            "expected": expected, "notes": (record.notes or "")[:120]})
        except Exception as exc:  # noqa: BLE001 - a crash is itself a failure
            results.append({"case": name, "ok": False,
                            "detail": f"crashed: {type(exc).__name__}: {exc}"})
    return results

def run_selftest(sample_path: str | Path, out_dir: str | Path) -> dict:
    """Engine self-test used by ``app.py --selftest`` and by ``build_installer.py``."""
    started = time.perf_counter()
    sample_path = Path(sample_path)
    out_dir = Path(out_dir)
    report: dict = {
        "sample": str(sample_path),
        "sample_exists": sample_path.exists(),
        "python": sys.version.split()[0],
        "frozen": bool(getattr(sys, "frozen", False)),
        "ok": False,
    }
    if not sample_path.exists():
        report["error"] = "bundled sample PDF not found"
        return report

    record = extract_document(sample_path)
    report["record"] = record.to_dict()

    try:
        written = export_all([record], out_dir, stem="selftest_invoice",
                             formats=EXPORT_FORMATS)
    except Exception as exc:  # noqa: BLE001 - report instead of crashing the frozen app
        report["error"] = f"export failed: {type(exc).__name__}: {exc}"
        return report

    report["exports"] = written
    report["exports_non_empty"] = {
        fmt: (Path(path).exists() and Path(path).stat().st_size > 0)
        for fmt, path in written.items()
    }
    # Hostile inputs, checked here so the *frozen* binary proves the behaviour rather
    # than the source tree asserting it. A build that mishandles a corrupt or locked
    # document now fails its own self-test.
    report["hostile"] = _hostile_checks(sample_path)

    report["elapsed_ms"] = int((time.perf_counter() - started) * 1000)
    report["ok"] = bool(
        record.status in (STATUS_OK, STATUS_PARTIAL)
        and record.grand_total
        and record.vendor
        and report["exports_non_empty"]
        and all(report["exports_non_empty"].values())
        and all(check["ok"] for check in report["hostile"])
    )
    return report


