"""Zero-Cloud Lite Edition - local invoice extraction desktop app.

The UI, settings store, licence check, crash handler and entry point live in :mod:`zc_ui`,
which is shared by all three editions. This file is the product's *manifest*: everything
that makes Lite different from Standard and Pro Vision. The engine is the sibling
``extractor.py`` in this same directory.

Run with ``python app.py``. ``--selftest`` exercises the engine and writes
``selftest_report.json`` next to the executable.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import zc_ui                                                    # noqa: E402

# ------------------------------------------------------------------ product identity
PRODUCT = "lite"
PRODUCT_TITLE = "Zero-Cloud Lite"
PRODUCT_EDITION = "Lite"
PRODUCT_EXE = "ZeroCloudLite"
PRODUCT_SPEC = "ZeroCloudLite.spec"
PRODUCT_ISS = "ZeroCloudLite.iss"
LICENCE_PREFIX = "ZC-LITE"
ENGINE_SUMMARY = "rule-based invoice extraction (pdfplumber + regex/geometry)"
ENGINE_LIMITATION = (
    "PDFs with a text layer only. Image-only scans are reported as "
    "'Scanned - use Pro Vision' rather than returning blank fields.")
APP_VERSION = "1.0.0"

zc_ui.configure(
    PRODUCT=PRODUCT, PRODUCT_TITLE=PRODUCT_TITLE, PRODUCT_EDITION=PRODUCT_EDITION,
    PRODUCT_EXE=PRODUCT_EXE, PRODUCT_SPEC=PRODUCT_SPEC, PRODUCT_ISS=PRODUCT_ISS,
    LICENCE_PREFIX=LICENCE_PREFIX, ENGINE_SUMMARY=ENGINE_SUMMARY,
    ENGINE_LIMITATION=ENGINE_LIMITATION, APP_VERSION=APP_VERSION,
    REQUIRE_LICENSE=True,
)

# Re-exported so the tests, ``--selftest`` and build_installer.py keep importing the
# public names from ``app`` exactly as they did before the split.
from zc_ui import (                                                # noqa: E402,F401
    APP_DIR, APP_NAME, CONFIG_FILE, CRASH_LOG, DND_AVAILABLE, HISTORY_FILE, Settings,
    ZeroCloudLiteApp, app_base_dir, bundled_sample, engine_versions, fmt_money,
    install_crash_handler, issue_license, load_history, main, report_crash,
    resolve_app_class, run_launch_check, run_selftest_cli, save_history, verify_license,
)

if __name__ == "__main__":
    sys.exit(main())
