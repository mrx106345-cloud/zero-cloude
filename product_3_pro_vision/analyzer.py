"""General document analysis for Pro Vision - type, summary, custom fields, quality.

This is deliberately *not* the invoice extractor: where ``extractor`` answers "what are
the invoice fields", this module answers "what is this document, what does it say, and
how good is the read". It reuses the same rendering, preprocessing and model plumbing so
a scanned page costs exactly one vision pass.

Everything here is offline: the only network-capable code in the product is the explicit
model downloader, which this module never calls.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from pydantic import BaseModel, Field, field_validator

import extractor
from extractor import (DEFAULT_QUALITY, MAX_PAGES, MIN_TEXT_CHARS, READ_QUALITY,
                       STATUS_ERROR, STATUS_OK, STATUS_PARTIAL, Llama,
                       detect_skew_angle, encode_png, plan_input)

ProgressCb = Callable[[int, int, str], None]

#: Document types the analyser may return. "other" is the honest answer for anything
#: that fits none of the named kinds - inventing a category is worse than admitting it.
DOCUMENT_TYPES = ("invoice", "receipt", "id_card", "contract", "report",
                  "letter", "form", "other")

#: Canonical fields pulled on the second pass, per classified type. "other" has no
#: schema - a second guess at structure would be invention, not extraction.
TYPE_FIELDS: dict[str, tuple[str, ...]] = {
    "invoice": ("vendor", "invoice_number", "invoice_date", "currency",
                "subtotal", "tax_amount", "grand_total"),
    "receipt": ("vendor", "date", "currency", "total", "payment_method",
                "items_count"),
    "id_card": ("full_name", "id_number", "date_of_birth", "issue_date",
                "expiry_date", "issuing_authority"),
    "contract": ("title", "parties", "effective_date", "expiry_date",
                 "payment_terms", "governing_law"),
    "report": ("title", "author", "organization", "date", "subject",
               "key_findings"),
    "letter": ("sender", "recipient", "date", "subject", "reference"),
    "form": ("title", "form_number", "date", "respondent_name"),
}

MAX_CUSTOM_FIELDS = 10
_FIELD_NAME_RE = re.compile(r"[^A-Za-z0-9 _\-]")
MAX_TOKENS_ANALYSIS = 900
MAX_REPAIRS = 2

SYSTEM_PROMPT = (
    "You are a document analyst. You look at a document - text or an image of a page - "
    "and report what it is and what it says. Reply with JSON only, no prose, no code "
    "fences. Read only what is visible; never guess. Use null for anything you cannot "
    "determine and an empty string for text you cannot find."
)


# ------------------------------------------------------------------ sanitising

def sanitize_field_names(names: list[str] | tuple[str, ...] | str) -> list[str]:
    """Normalise user-supplied custom field names into safe JSON keys.

    Anything outside ``[A-Za-z0-9 _-]`` is stripped, duplicates collapse, and the list is
    capped at :data:`MAX_CUSTOM_FIELDS`. A field name is interpolated into the prompt,
    so it must never carry prompt-injection punctuation.
    """
    if isinstance(names, str):
        names = re.split(r"[,;\n]", names)
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw in names:
        name = _FIELD_NAME_RE.sub("", str(raw)).strip()[:60]
        key = name.lower()
        if name and key not in seen:
            seen.add(key)
            cleaned.append(name)
        if len(cleaned) >= MAX_CUSTOM_FIELDS:
            break
    return cleaned


# ------------------------------------------------------------------ result types

class AnalysisPayload(BaseModel):
    """What the model is asked to return. Strict enough to catch drift, loose enough
    that a creative answer still validates."""

    document_type: str = "other"
    summary: str = ""
    fields: dict[str, str] = Field(default_factory=dict)
    legibility: str = "good"           # good | fair | poor
    insights: list[str] = Field(default_factory=list)

    @field_validator("document_type")
    @classmethod
    def _known_type(cls, value: str) -> str:
        value = (value or "").strip().lower().replace("-", "_").replace(" ", "_")
        return value if value in DOCUMENT_TYPES else "other"

    @field_validator("legibility")
    @classmethod
    def _known_legibility(cls, value: str) -> str:
        return value if value in ("good", "fair", "poor") else "fair"

    @field_validator("insights")
    @classmethod
    def _cap_insights(cls, value: list[str]) -> list[str]:
        return [str(item)[:200] for item in value[:8]]


@dataclass
class AnalysisResult:
    source: str
    status: str = STATUS_OK
    document_type: str = "other"
    summary: str = ""
    fields: dict[str, str] = field(default_factory=dict)
    extracted: dict[str, str] = field(default_factory=dict)
    quality: dict = field(default_factory=dict)
    insights: list[str] = field(default_factory=list)
    notes: str = ""
    elapsed_ms: int = 0

    def to_dict(self) -> dict:
        return {
            "source": self.source,
            "status": self.status,
            "document_type": self.document_type,
            "summary": self.summary,
            "fields": self.fields,
            "extracted": self.extracted,
            "quality": self.quality,
            "insights": self.insights,
            "notes": self.notes,
            "elapsed_ms": self.elapsed_ms,
        }


# ------------------------------------------------------------------ prompt

def _analysis_prompt(chunks: list[str], images: list[str],
                     custom_fields: list[str], repair_hint: str = "") -> list[dict]:
    field_lines = ""
    if custom_fields:
        names = ", ".join(f'"{name}"' for name in custom_fields)
        field_lines = (f"\nAlso extract these fields into \"fields\" as a JSON object "
                       f"with exactly these keys: {names}. Use an empty string for a "
                       f"field you cannot find.\n")
    instruction = (
        "Analyse this document and return the JSON described in the system message. "
        "document_type must be one of: " + ", ".join(DOCUMENT_TYPES) + ". "
        "summary must be at most 80 words describing what the document is and its "
        "purpose. legibility is your verdict on how readable the source is "
        "(good/fair/poor). insights lists concrete observations worth a human's "
        "attention (blurry regions, missing pages, unusual layout, possible tampering)."
        + field_lines
    )
    if repair_hint:
        instruction += f" Your previous answer was rejected: {repair_hint} Fix it now."

    content: list[dict] = [{"type": "image_url", "image_url": {"url": url}}
                           for url in images]
    content.append({"type": "text", "text": f"{instruction}\n\n" + "\n\n".join(chunks)})
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": content}]


def _parse_analysis(raw: str) -> AnalysisPayload:
    text = (raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", text).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("response contained no JSON object")
    return AnalysisPayload.model_validate_json(text[start:end + 1])


def _ask_analysis(llm: Llama, chunks: list[str], images: list[str],
                  custom_fields: list[str], record: AnalysisResult) -> AnalysisPayload | None:
    """One completion plus a bounded repair loop. No grammar - the schema is loose."""
    hint = ""
    for _attempt in range(MAX_REPAIRS + 1):
        try:
            response = llm.create_chat_completion(
                messages=_analysis_prompt(chunks, images, custom_fields, hint),
                temperature=0.0,
                max_tokens=MAX_TOKENS_ANALYSIS,
            )
        except Exception as exc:  # noqa: BLE001 - reported on the result
            record.notes = record.notes or f"model error: {type(exc).__name__}: {exc}"
            return None
        raw = response["choices"][0]["message"]["content"]
        try:
            return _parse_analysis(raw)
        except Exception as exc:  # noqa: BLE001 - ValueError/ValidationError both retry
            record.status = STATUS_PARTIAL
            hint = str(exc)[:220]
    return None


# ------------------------------------------------------- type-specific extraction

def _extraction_prompt(doc_type: str, names: tuple[str, ...], chunks: list[str],
                       images: list[str], repair_hint: str = "") -> list[dict]:
    keys = ", ".join(f'"{name}"' for name in names)
    instruction = (
        f"This document was classified as '{doc_type}'. Extract these fields and "
        "return a JSON object with a 'fields' key containing exactly these keys: "
        f"{keys}. Use an empty string for a field you cannot find. "
        "Join list-like content with '; '. Dates as YYYY-MM-DD where possible."
    )
    if repair_hint:
        instruction += f" Your previous answer was rejected: {repair_hint} Fix it now."

    content: list[dict] = [{"type": "image_url", "image_url": {"url": url}}
                           for url in images]
    content.append({"type": "text", "text": f"{instruction}\n\n" + "\n\n".join(chunks)})
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": content}]


def _parse_extraction(raw: str, names: tuple[str, ...]) -> dict[str, str]:
    text = (raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", text).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("response contained no JSON object")
    data = json.loads(text[start:end + 1])
    fields = data.get("fields") if isinstance(data, dict) else None
    if not isinstance(fields, dict):
        raise ValueError("response had no 'fields' object")
    return {name: str(fields.get(name, ""))[:500] for name in names}


def _ask_extraction(llm: Llama, doc_type: str, chunks: list[str],
                     images: list[str], record: AnalysisResult) -> dict[str, str]:
    """Second model pass: pull the canonical fields for the classified type."""
    names = TYPE_FIELDS.get(doc_type)
    if not names:
        return {}
    hint = ""
    for _attempt in range(MAX_REPAIRS + 1):
        try:
            response = llm.create_chat_completion(
                messages=_extraction_prompt(doc_type, names, chunks, images, hint),
                temperature=0.0,
                max_tokens=700,
            )
        except Exception as exc:  # noqa: BLE001
            record.notes = (record.notes + "; " if record.notes else "") + \
                f"field extraction error: {type(exc).__name__}"
            return {}
        raw = response["choices"][0]["message"]["content"]
        try:
            return _parse_extraction(raw, names)
        except Exception as exc:  # noqa: BLE001
            record.status = STATUS_PARTIAL
            hint = str(exc)[:220]
    return {}


# ------------------------------------------------------------------ quality probe

def _quality_probe(path: str | Path, plan: dict, first_image_b64: str | None) -> dict:
    """Metrics computable without the model: size, skew, contrast, text layer."""
    quality: dict = {"page_count": plan.get("pages", 0),
                     "read_via": plan.get("note", "")}
    if plan.get("has_text"):
        texts = plan.get("page_texts") or []
        quality["text_layer_chars"] = len("".join(texts).strip())
    else:
        quality["text_layer_chars"] = 0

    if first_image_b64:
        try:
            import base64
            import io

            from PIL import Image, ImageStat

            image = Image.open(io.BytesIO(base64.b64decode(first_image_b64.split(",", 1)[1])))
            quality["resolution"] = f"{image.width}x{image.height}"
            quality["skew_deg"] = round(detect_skew_angle(image), 2)
            gray = image.convert("L")
            quality["contrast"] = round(float(ImageStat.Stat(gray).stddev[0]), 1)
        except Exception:  # noqa: BLE001 - a probe failure must not sink the analysis
            pass
    return quality


# ------------------------------------------------------------------ entry point

def analyze_document(path: str | Path, *, model_path: str | Path | None = None,
                     custom_fields: list[str] | tuple[str, ...] | str = (),
                     vision_mode: str = "auto", max_pages: int | None = None,
                     quality: str = DEFAULT_QUALITY, time_budget: float | None = None,
                     progress: ProgressCb | None = None, cancel=None) -> AnalysisResult:
    """Analyse one document (PDF or image). Same cost model as invoice extraction."""
    started = time.perf_counter()
    source = str(path)
    result = AnalysisResult(source=source)
    fields = sanitize_field_names(custom_fields)

    if not Path(source).exists():
        result.status = STATUS_ERROR
        result.notes = "file not found"
        return result

    try:
        plan = plan_input(source, vision_mode)
    except Exception as exc:  # noqa: BLE001
        result.status = STATUS_ERROR
        result.notes = f"could not read document: {type(exc).__name__}: {exc}"
        result.elapsed_ms = int((time.perf_counter() - started) * 1000)
        return result

    if plan["kind"] == "error":
        result.status = STATUS_ERROR
        result.notes = plan.get("note", "unsupported document")
        result.quality = _quality_probe(source, plan, None)
        result.elapsed_ms = int((time.perf_counter() - started) * 1000)
        return result

    limit = MAX_PAGES if max_pages is None else min(int(max_pages), MAX_PAGES)
    if plan["kind"] == "text":
        limit = min(limit, max(1, len(plan.get("page_texts") or [])))

    # Collect page inputs lazily (same interleaved render/read pattern as extraction).
    chunks: list[str] = []
    images: list[str] = []
    first_image: str | None = None
    deadline = (time.perf_counter() + time_budget) if time_budget else None
    try:
        for index, total, page_images, page_chunks in extractor.iter_page_inputs(
                source, plan, max_pages=limit, quality=quality, progress=progress):
            if cancel is not None and cancel.is_set():
                result.notes = (result.notes + "; " if result.notes else "") + \
                    "cancelled by user"
                break
            if deadline and time.perf_counter() > deadline:
                result.notes = (result.notes + "; " if result.notes else "") + \
                    "stopped at the time budget"
                break
            chunks.extend(page_chunks)
            images.extend(page_images)
            if first_image is None and page_images:
                first_image = page_images[0]
            if index >= limit:
                break
    except Exception as exc:  # noqa: BLE001 - a render failure is a document problem
        result.status = STATUS_ERROR
        result.notes = f"could not render document: {type(exc).__name__}: {exc}"
        result.quality = _quality_probe(source, plan, first_image)
        result.elapsed_ms = int((time.perf_counter() - started) * 1000)
        return result

    result.quality = _quality_probe(source, plan, first_image)
    if not chunks and not images:
        result.status = STATUS_ERROR
        result.notes = "no readable content found in the selected pages"
        result.elapsed_ms = int((time.perf_counter() - started) * 1000)
        return result

    try:
        llm = extractor.load_model(model_path)
        _, backend = extractor._active_backend()
        result.quality["backend"] = backend if isinstance(backend, str) else str(backend)
    except Exception as exc:  # noqa: BLE001
        result.status = STATUS_ERROR
        result.notes = f"model unavailable: {type(exc).__name__}: {exc}"
        result.elapsed_ms = int((time.perf_counter() - started) * 1000)
        return result

    payload = _ask_analysis(llm, chunks, images, fields, result)
    if payload is None:
        result.status = STATUS_ERROR if result.status == STATUS_OK else result.status
        result.notes = result.notes or "the model did not return a usable analysis"
        result.elapsed_ms = int((time.perf_counter() - started) * 1000)
        return result

    result.document_type = payload.document_type
    result.summary = payload.summary.strip()
    # Only echo the fields the user asked for - the model may invent extras.
    result.fields = {name: str(payload.fields.get(name, ""))[:500]
                     for name in fields}
    result.extracted = _ask_extraction(llm, result.document_type, chunks,
                                       images, result)
    result.insights = list(payload.insights)
    if payload.legibility != "good":
        result.insights.insert(0, f"legibility assessed as {payload.legibility}")
    if result.status == STATUS_OK and result.notes:
        result.status = STATUS_PARTIAL

    result.elapsed_ms = int((time.perf_counter() - started) * 1000)
    return result
