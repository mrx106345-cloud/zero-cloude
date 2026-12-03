"""Frozen entry point for the Phase 0 packaging smoke test.

Runs while frozen inside the PyInstaller onedir bundle: first the "payload" checks
(bundled pdfplumber + pypdfium2 + sample PDF actually work from the frozen layout),
then the full CustomTkinter UI check suite from smoke_ui. Writes a merged JSON report
next to the executable and exits non-zero if any fatal check failed - this is how we
prove the packaged app launches cleanly without runtime crashes.

Usage: SmokeApp.exe --auto
"""

from __future__ import annotations

import json
import os
import sys

# Imported statically so PyInstaller's analysis follows it into the bundle.
import smoke_ui

FATAL, ADVISORY = smoke_ui.FATAL, smoke_ui.ADVISORY


def base_dir() -> str:
    return os.path.dirname(os.path.abspath(sys.executable))


def payload_dir() -> str:
    return getattr(sys, "_MEIPASS", base_dir())


def payload_checks() -> list[dict]:
    results: list[dict] = []

    def record(name: str, fn, severity: str = FATAL) -> None:
        try:
            detail = fn() or ""
            results.append({"name": name, "severity": severity, "status": "pass",
                            "detail": str(detail)})
        except Exception as exc:  # noqa: BLE001 - smoke test records everything
            results.append({"name": name, "severity": severity, "status": "fail",
                            "detail": f"{type(exc).__name__}: {exc}"})

    def pdfplumber_extract():
        import pdfplumber

        sample = os.path.join(payload_dir(), "samples", "smoke_invoice.pdf")
        with pdfplumber.open(sample) as doc:
            text = "\n".join((page.extract_text() or "") for page in doc.pages)
        if "ACME" not in text:
            raise AssertionError(f"bundled sample unreadable: {text[:120]!r}")
        return f"{len(text)} chars from bundled sample"

    def pypdfium2_render():
        import pypdfium2 as pdfium

        sample = os.path.join(payload_dir(), "samples", "smoke_invoice.pdf")
        pdf = pdfium.PdfDocument(sample)
        image = pdf[0].render(scale=2).to_pil()
        out = os.path.join(base_dir(), "frozen_render.png")
        image.convert("RGB").save(out)
        return f"rendered {image.size} -> {os.path.basename(out)}"

    record("frozen: pdfplumber text extraction from bundled sample", pdfplumber_extract)
    record("frozen: pypdfium2 render->PIL (pdfium.dll lookup path)", pypdfium2_render)
    return results


def main() -> int:
    payload = payload_checks()
    gui_code = smoke_ui.main()

    ui_report_file = os.path.join(base_dir(), "smoke_ui_report.json")
    ui_report: dict = {}
    if os.path.exists(ui_report_file):
        with open(ui_report_file, encoding="utf-8") as fh:
            ui_report = json.load(fh)

    checks = payload + list(ui_report.get("checks", []))
    fatal = [c for c in checks if c["severity"] == FATAL and c["status"] == "fail"]
    advisory = [c for c in checks if c["severity"] == ADVISORY and c["status"] == "fail"]
    report = {
        "frozen": True,
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "gui_exit_code": gui_code,
        "checks": checks,
        "fatal_failures": len(fatal),
        "advisory_failures": len(advisory),
        "ok": not fatal,
    }
    with open(os.path.join(base_dir(), "smoke_frozen_report.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    return 0 if report["ok"] else 2


if __name__ == "__main__":
    sys.exit(main())
