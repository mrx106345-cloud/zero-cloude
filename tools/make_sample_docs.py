"""Development-only sample document generator for the Zero-Cloud suite.

Builds the invoice corpus used by Product 1's unit tests and by manual QA. This module is
never shipped inside a product: ``fpdf2`` is a development dependency only, and the
generated PDFs are written to ``samples/``.

Run directly to (re)generate everything::

    python tools/make_sample_docs.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "samples"


def _new_pdf():
    from fpdf import FPDF

    pdf = FPDF(unit="pt", format="A4")
    pdf.set_margins(40, 40, 40)
    pdf.set_auto_page_break(True, margin=45)
    return pdf


def _write_line(pdf, text: str, size: int = 11, style: str = "") -> None:
    pdf.set_font("Helvetica", style, size)
    pdf.cell(0, 15, text, new_x="LMARGIN", new_y="NEXT")


def _write_row(pdf, label: str, value: str, left_x: float = 40, value_x: float = 380,
               width: float = 175, size: int = 11) -> None:
    """One label/amount line with the amount right-aligned in its own column."""
    y = pdf.get_y()
    pdf.set_font("Helvetica", "", size)
    pdf.set_xy(left_x, y)
    pdf.cell(value_x - left_x, 15, label)
    pdf.set_xy(value_x, y)
    pdf.cell(width, 15, value, align="R", new_x="LMARGIN", new_y="NEXT")


def build_acme(path: Path) -> None:
    """Straightforward USD invoice with a labelled totals block."""
    pdf = _new_pdf()
    pdf.add_page()
    _write_line(pdf, "ACME INDUSTRIAL SUPPLY", 18, "B")
    _write_line(pdf, "221B Baker Street, Springfield")
    _write_line(pdf, "orders@acme.example")
    pdf.ln(8)
    _write_line(pdf, "Invoice No: INV-2026-0042")
    _write_line(pdf, "Invoice Date: 14/03/2026")
    pdf.ln(8)
    _write_line(pdf, "Description                     Qty     Unit      Amount", 10, "B")
    for desc, qty, unit, amount in (
        ("Hydraulic press HP-200", "1", "1,000.00", "1,000.00"),
        ("Steel couplings", "5", "50.00", "250.00"),
    ):
        _write_line(pdf, f"{desc:<30} {qty:>3} {unit:>8} {amount:>13}", 10)
    pdf.ln(6)
    _write_row(pdf, "Subtotal", "$1,250.00")
    _write_row(pdf, "Tax (10%)", "$125.00")
    _write_row(pdf, "Grand Total", "$1,375.00")
    pdf.output(str(path))


def build_euro_vat(path: Path) -> None:
    """European separators (1.250,00), VAT wording and a dotted date."""
    pdf = _new_pdf()
    pdf.add_page()
    _write_line(pdf, "NORDWIND LOGISTIK GmbH", 17, "B")
    _write_line(pdf, "Hafenstrasse 12, Hamburg")
    pdf.ln(8)
    _write_line(pdf, "Invoice No: NW-EU-2026-1188")
    _write_line(pdf, "Invoice Date: 03.04.2026")
    pdf.ln(10)
    _write_row(pdf, "Sub-Total", "1.250,00 EUR")
    _write_row(pdf, "VAT (19%)", "237,50")
    _write_row(pdf, "Total Amount Due", "1.487,50")
    pdf.output(str(path))


def build_multipage(path: Path) -> None:
    """Totals live on page 2, so the engine must not stop at page 1."""
    pdf = _new_pdf()
    pdf.add_page()
    _write_line(pdf, "BLUEPEAK CONSULTING", 17, "B")
    _write_line(pdf, "Level 8, 42 Harbour Road")
    pdf.ln(8)
    _write_line(pdf, "Invoice #: BP-2026-77")
    _write_line(pdf, "Invoice Date: 2026-01-31")
    pdf.ln(10)
    _write_line(pdf, "Consulting services - January", 11)
    for index in range(1, 6):
        _write_line(pdf, f"  Day {index:>2} on-site engineering        800.00", 10)
    pdf.add_page()
    _write_line(pdf, "BLUEPEAK CONSULTING - continued", 12, "B")
    pdf.ln(10)
    _write_row(pdf, "Subtotal", "4,000.00")
    _write_row(pdf, "GST (5%)", "200.00")
    _write_row(pdf, "Grand Total", "4,200.00")
    pdf.output(str(path))


def build_no_tax_line(path: Path) -> None:
    """Zero-rated invoice: no tax line at all, tax must be derived as 0."""
    pdf = _new_pdf()
    pdf.add_page()
    _write_line(pdf, "HARBOUR BOOKS LTD", 17, "B")
    pdf.ln(8)
    _write_line(pdf, "Invoice No: NT-5501")
    _write_line(pdf, "Invoice Date: 05.02.2026")
    pdf.ln(12)
    _write_row(pdf, "Subtotal", "$800.00")
    _write_row(pdf, "Total", "$800.00")
    pdf.output(str(path))


def build_column_layout(path: Path) -> None:
    """Label and amount in separate aligned columns; total amount on the following row."""
    pdf = _new_pdf()
    pdf.add_page()
    _write_line(pdf, "CASCADE MACHINERY LTD", 17, "B")
    _write_line(pdf, "Unit 4, Foundry Park")
    pdf.ln(8)
    _write_line(pdf, "Invoice No: INV/2026/0451")
    _write_line(pdf, "Invoice Date: 11/02/2026")
    pdf.ln(14)
    _write_row(pdf, "Subtotal", "2,000.00", left_x=40, value_x=360)
    _write_row(pdf, "Tax 5%", "100.00", left_x=40, value_x=360)
    _write_row(pdf, "Grand Total", "", left_x=40, value_x=360)
    pdf.set_xy(360, pdf.get_y())
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(175, 15, "2,100.00", align="R", new_x="LMARGIN", new_y="NEXT")
    pdf.output(str(path))


def build_messy_labels(path: Path) -> None:
    """Synonym labels and an ISO date, to exercise the label dictionaries."""
    pdf = _new_pdf()
    pdf.add_page()
    pdf.ln(6)
    _write_line(pdf, "Vendor: Northwind Traders", 12)
    _write_line(pdf, "Doc No: NW-7781")
    _write_line(pdf, "Dated: 2026-02-11")
    pdf.ln(14)
    _write_row(pdf, "Net Amount", "640.00")
    _write_row(pdf, "Sales Tax", "51.20")
    _write_row(pdf, "Balance Due", "691.20")
    pdf.output(str(path))


def _render_page(pdf_path: Path, png_path: Path, scale: float = 1.6) -> Path:
    import pypdfium2 as pdfium

    document = pdfium.PdfDocument(str(pdf_path))
    image = document[0].render(scale=scale).to_pil().convert("RGB")
    image.save(str(png_path))
    return png_path


def build_scan_only(path: Path, source_pdf: Path, page_png: Path) -> None:
    """A PDF whose page is only a raster image: no text layer at all."""
    from fpdf import FPDF

    _render_page(source_pdf, page_png, scale=1.8)
    pdf = FPDF(unit="pt", format="A4")
    pdf.add_page()
    pdf.image(str(page_png), x=20, y=20, w=555)
    pdf.output(str(path))


def build_photo_jpeg(source_pdf: Path, jpeg_path: Path) -> None:
    """Skewed, downscaled JPEG standing in for a mobile-phone capture (Pro Vision QA)."""
    from PIL import Image, ImageFilter

    import pypdfium2 as pdfium

    document = pdfium.PdfDocument(str(source_pdf))
    image = document[0].render(scale=1.4).to_pil().convert("RGB")
    image = image.rotate(-3.5, expand=True, fillcolor=(248, 246, 240))
    image = image.resize((image.width // 2, image.height // 2), Image.LANCZOS)
    image = image.filter(ImageFilter.GaussianBlur(0.4))
    image.save(str(jpeg_path), "JPEG", quality=62)


# --------------------------------------------------------------- expectations

#: Ground truth used by the Product 1 unit tests. ``None`` means "do not assert".
EXPECTED: dict[str, dict[str, object]] = {
    "acme_digital.pdf": {
        "vendor": "ACME INDUSTRIAL SUPPLY", "invoice_number": "INV-2026-0042",
        "invoice_date": "2026-03-14", "subtotal": 1250.0, "tax_amount": 125.0,
        "grand_total": 1375.0, "currency": "USD", "status": "ok", "pages": 1,
    },
    "euro_vat.pdf": {
        "vendor": "NORDWIND LOGISTIK GmbH", "invoice_number": "NW-EU-2026-1188",
        "invoice_date": "2026-04-03", "subtotal": 1250.0, "tax_amount": 237.5,
        "grand_total": 1487.5, "currency": "EUR", "status": "ok", "pages": 1,
    },
    "multipage_totals.pdf": {
        "vendor": "BLUEPEAK CONSULTING", "invoice_number": "BP-2026-77",
        "invoice_date": "2026-01-31", "subtotal": 4000.0, "tax_amount": 200.0,
        "grand_total": 4200.0, "status": "ok", "pages": 2,
    },
    "no_tax_line.pdf": {
        "vendor": "HARBOUR BOOKS LTD", "invoice_number": "NT-5501",
        "invoice_date": "2026-02-05", "subtotal": 800.0, "tax_amount": 0.0,
        "grand_total": 800.0, "status": "ok", "pages": 1,
    },
    "column_layout.pdf": {
        "vendor": "CASCADE MACHINERY LTD", "invoice_number": "INV/2026/0451",
        "invoice_date": "2026-02-11", "subtotal": 2000.0, "tax_amount": 100.0,
        "grand_total": 2100.0, "status": "ok", "pages": 1,
    },
    "messy_labels.pdf": {
        "vendor": "Northwind Traders", "invoice_number": "NW-7781",
        "invoice_date": "2026-02-11", "subtotal": 640.0, "tax_amount": 51.2,
        "grand_total": 691.2, "status": "ok", "pages": 1,
    },
    "scan_only.pdf": {"status": "scanned"},
}

BUILDERS = (
    ("acme_digital.pdf", build_acme),
    ("euro_vat.pdf", build_euro_vat),
    ("multipage_totals.pdf", build_multipage),
    ("no_tax_line.pdf", build_no_tax_line),
    ("column_layout.pdf", build_column_layout),
    ("messy_labels.pdf", build_messy_labels),
)


def ensure_samples(force: bool = False) -> list[Path]:
    """Create any missing sample documents; returns the paths that now exist."""
    SAMPLES.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    for name, builder in BUILDERS:
        target = SAMPLES / name
        if force or not target.exists():
            builder(target)
        written.append(target)

    derived = (
        ("scan_only.pdf", lambda p: build_scan_only(p, SAMPLES / "acme_digital.pdf",
                                                    SAMPLES / "acme_page.png")),
        ("photo_invoice.jpg", lambda p: build_photo_jpeg(SAMPLES / "acme_digital.pdf", p)),
    )
    for name, builder in derived:
        target = SAMPLES / name
        if force or not target.exists():
            builder(target)
        written.append(target)

    return written


def main() -> int:
    force = "--force" in sys.argv
    print(f"samples directory: {SAMPLES}")
    for path in ensure_samples(force=force):
        print(f"  {'rebuilt' if force else 'ready  '} {path.name} "
              f"({path.stat().st_size if path.exists() else 0} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

