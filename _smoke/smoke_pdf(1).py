"""Phase 0 smoke test: the PDF/image toolchain used by Product 1 and Product 3.

Generates sample documents with fpdf2 (dev-only dependency), then verifies that
pdfplumber can read text, that pypdfium2 can rasterise a page through the ctypes/pdfium
path, and that Pillow can load the result. Also produces an image-only PDF that must be
detected as "no text layer" (the scan case).

Usage: python smoke_pdf.py
"""

from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SAMPLES = os.path.join(ROOT, "samples")

INVOICE_LINES = [
    "ACME INDUSTRIAL SUPPLY",
    "221B Baker Street, Springfield",
    "Invoice No: INV-2026-0042",
    "Invoice Date: 14/03/2026",
    "Subtotal: $1,250.00",
    "Tax (10%): $125.00",
    "Grand Total: $1,375.00",
]


def write_text_pdf(path: str) -> None:
    from fpdf import FPDF

    doc = FPDF()
    doc.add_page()
    doc.set_font("Helvetica", size=14)
    for line in INVOICE_LINES:
        doc.cell(0, 9, line, new_x="LMARGIN", new_y="NEXT")
    doc.output(path)


def write_scanned_pdf(path: str, image_path: str) -> None:
    """A PDF whose page is nothing but a raster image -> zero extractable text."""
    from fpdf import FPDF

    doc = FPDF()
    doc.add_page()
    doc.image(image_path, x=10, y=10, w=190)
    doc.output(path)


def main() -> int:
    os.makedirs(SAMPLES, exist_ok=True)
    checks: list[dict] = []

    def record(name: str, fn) -> None:
        try:
            detail = fn()
            checks.append({"name": name, "status": "pass", "detail": str(detail or "")})
            print(f"[PASS] {name} :: {detail}")
        except Exception as exc:  # noqa: BLE001 - smoke test records everything
            checks.append({"name": name, "status": "fail",
                           "detail": f"{type(exc).__name__}: {exc}"})
            print(f"[FAIL] {name} :: {type(exc).__name__}: {exc}")

    text_pdf = os.path.join(SAMPLES, "smoke_invoice.pdf")
    scan_pdf = os.path.join(SAMPLES, "smoke_scan.pdf")
    png = os.path.join(SAMPLES, "smoke_page.png")

    record("fpdf2 generates sample invoice PDF", lambda: (write_text_pdf(text_pdf), text_pdf)[1])

    def plumber_text():
        import pdfplumber

        with pdfplumber.open(text_pdf) as doc:
            text = "\n".join((page.extract_text() or "") for page in doc.pages)
        if "ACME" not in text or "Grand Total" not in text:
            raise AssertionError(f"unexpected extraction: {text[:200]!r}")
        return f"{len(text)} chars, {len(text.splitlines())} lines"

    record("pdfplumber extracts text from a digital PDF", plumber_text)

    def plumber_words():
        import pdfplumber

        with pdfplumber.open(text_pdf) as doc:
            words = doc.pages[0].extract_words()
        if len(words) < 15:
            raise AssertionError(f"only {len(words)} words with positions")
        return f"{len(words)} positioned words (right-aligned fallback possible)"

    record("pdfplumber word positions (regex fallback engine)", plumber_words)

    def pdfium_render():
        import pypdfium2 as pdfium

        pdf = pdfium.PdfDocument(text_pdf)
        assert len(pdf) >= 1, "no pages"
        image = pdf[0].render(scale=200 / 72).to_pil()
        image.convert("RGB").save(png)
        return f"rendered {image.size} -> {os.path.relpath(png, ROOT)}"

    record("pypdfium2 renders a page (ctypes pdfium load path)", pdfium_render)

    def pil_reload():
        from PIL import Image

        with Image.open(png) as img:
            img.load()
            return f"PIL loaded {img.size} mode={img.mode}"

    record("Pillow loads the rendered page", pil_reload)

    def scan_detection():
        write_scanned_pdf(scan_pdf, png)
        import pdfplumber

        with pdfplumber.open(scan_pdf) as doc:
            text = "".join((page.extract_text() or "") for page in doc.pages).strip()
        if text:
            raise AssertionError(f"image-only PDF yielded text: {text[:80]!r}")
        return "image-only PDF correctly yields no text layer (scan case)"

    record("image-only PDF has no text layer (scan routing)", scan_detection)

    report = {
        "python": sys.version.split()[0],
        "frozen": bool(getattr(sys, "frozen", False)),
        "checks": checks,
        "ok": all(c["status"] == "pass" for c in checks),
    }
    out = os.path.join(HERE, "smoke_pdf_report.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(f"report -> {out}")
    return 0 if report["ok"] else 2


if __name__ == "__main__":
    sys.exit(main())
