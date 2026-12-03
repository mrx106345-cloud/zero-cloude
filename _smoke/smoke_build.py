"""Phase 0 smoke test: PyInstaller packaging + frozen-executable verification.

Builds the onedir/windowed bundle for the smoke app, then launches the frozen executable
with --auto and validates the merged JSON report it writes. This is the same mechanism the
three products will use (`build_installer.py`), so a pass here means the packaging recipe is
sound before any product code exists.

Key packaging detail: pypdfium2 loads pdfium.dll via ctypes from *inside its package
directory*. PyInstaller's bundled hook only collects version.json and native libraries get
flattened into `_internal/`, which breaks that lookup. We therefore add the native library
as *data* with a package-relative destination so the frozen layout mirrors the installed one.

Usage: python smoke_build.py
"""

from __future__ import annotations

import glob
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DIST = os.path.join(HERE, "dist")
WORK = os.path.join(HERE, "build")
ENTRY = os.path.join(HERE, "smoke_frozen_app.py")
APP_NAME = "SmokeApp"
NATIVE_SUFFIXES = (".dll", ".so", ".dylib", ".pyd")
# pypdfium2 5.x split into several distributions; the ctypes bindings in
# `pypdfium2_raw` load `./pdfium.dll` relative to that module's own directory.
PAYLOAD_PACKAGES = ("pypdfium2", "pypdfium2_raw", "pypdfium2_cfg")


def native_payload_args() -> list[str]:
    """Preserve in-package native library locations inside the bundle.

    PyInstaller's hook for pypdfium2 only collects version.json, and native libraries are
    otherwise flattened into `_internal/`, which breaks the ctypes lookup performed by
    `pypdfium2_raw.bindings._get_library()` (it resolves `./pdfium.dll` against
    `Path(__file__).parent`). Copying the payload as *data* with a package-relative
    destination makes the frozen layout mirror the installed layout.
    """
    import importlib.util

    args: list[str] = []
    for pkg in PAYLOAD_PACKAGES:
        spec = importlib.util.find_spec(pkg)
        if spec is None or not spec.origin:
            print(f"{pkg}: not installed")
            continue
        pkg_dir = os.path.dirname(os.path.abspath(spec.origin))
        count = 0
        for path in glob.glob(os.path.join(pkg_dir, "**", "*"), recursive=True):
            if not os.path.isfile(path):
                continue
            if os.path.splitext(path)[1].lower() not in NATIVE_SUFFIXES + (".json",):
                continue
            rel_dir = os.path.relpath(os.path.dirname(path), pkg_dir)
            dest = pkg if rel_dir == "." else os.path.join(pkg, rel_dir)
            args += ["--add-data", f"{path}{os.pathsep}{dest}"]
            count += 1
        print(f"{pkg}: {count} payload file(s) forced as data")
    return args


def build() -> int:
    sample = os.path.join(ROOT, "samples", "smoke_invoice.pdf")
    if not os.path.exists(sample):
        print("sample missing - run smoke_pdf.py first")
        return 3

    cmd = [
        sys.executable, "-m", "PyInstaller", "--noconfirm", "--onedir", "--windowed",
        "--name", APP_NAME,
        "--distpath", DIST,
        "--workpath", WORK,
        "--specpath", HERE,
        "--collect-all", "customtkinter",
        "--add-data", f"{sample}{os.pathsep}samples",
        ENTRY,
    ] + native_payload_args()

    print("$ " + " ".join(cmd))
    proc = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True)
    for line in (proc.stdout or "").splitlines()[-12:]:
        print(line)
    if proc.returncode != 0:
        print("--- stderr tail ---")
        print((proc.stderr or "")[-3000:])
    return proc.returncode


def run_frozen() -> tuple[int, dict]:
    app_dir = os.path.join(DIST, APP_NAME)
    exe = os.path.join(app_dir, APP_NAME + ".exe")
    if not os.path.exists(exe):
        print(f"frozen executable missing: {exe}")
        return 127, {}

    for name in ("smoke_ui_report.json", "smoke_frozen_report.json"):
        stale = os.path.join(app_dir, name)
        if os.path.exists(stale):
            os.remove(stale)

    kwargs: dict = {"capture_output": True, "text": True, "timeout": 300}
    if os.name == "nt":
        kwargs["creationflags"] = 0x08000000  # CREATE_NO_WINDOW
    proc = subprocess.run([exe, "--auto"], cwd=app_dir, **kwargs)

    report_file = os.path.join(app_dir, "smoke_frozen_report.json")
    report: dict = {}
    if os.path.exists(report_file):
        with open(report_file, encoding="utf-8") as fh:
            report = json.load(fh)
    return proc.returncode, report


def main() -> int:
    rc = build()
    if rc != 0:
        print(f"BUILD FAILED rc={rc}")
        return rc

    code, report = run_frozen()
    print(json.dumps({
        "frozen_exe_exit_code": code,
        "report_ok": report.get("ok"),
        "fatal_failures": report.get("fatal_failures"),
        "advisory_failures": report.get("advisory_failures"),
        "checks": len(report.get("checks", [])),
    }, indent=2))

    for check in report.get("checks", []):
        if check["status"] == "fail":
            print(f"  [{check['severity']}] {check['name']} :: {check['detail']}")

    ok = bool(report.get("ok")) and code == 0
    print("PHASE 0 FROZEN VERDICT:", "PASS" if ok else "FAIL")
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
