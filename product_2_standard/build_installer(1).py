"""Build a distributable Zero-Cloud Standard application and verify the frozen result.

What this does, in order:

1. runs the product's unit + GUI test suites (unless ``--skip-tests``);
2. generates ``ZeroCloudStandard.spec`` and builds a onedir/windowed bundle with
   PyInstaller;
3. launches the frozen ``ZeroCloudStandard.exe --selftest`` and asserts a green
   report, then launches it *with no arguments* and requires a real window to appear;
4. emits ``install.ps1`` (Start Menu + Desktop shortcuts, plus an uninstaller) and an
   Inno Setup ``.iss`` script for anyone who later installs Inno Setup.

Step 3 does two separate launches on purpose. ``--selftest`` proves the bundle
imports and extracts, but it never touches ``main()``. A build whose ``main()`` was
instantly crashing shipped green and showed customers nothing; only the plain
GUI launch exercises the real entry point.

Two packaging traps found during Phase 0 are handled here and must not be removed:

* ``pypdfium2_raw/pdfium.dll`` is loaded via ctypes *relative to its own package
  directory*. PyInstaller's hook only collects ``version.json`` and would otherwise flatten
  the DLL into ``_internal/``, so ``pdfplumber`` dies at import. The DLL is therefore added
  as **data** with a package-relative destination.
* ``tkinterdnd2`` ships its ``tkdnd`` Tcl files inside the package; they must be collected
  or drag & drop silently disappears in the frozen app.

Usage (from this folder)::

    ..\\.venvs\\lite\\Scripts\\python.exe build_installer.py
    ..\\.venvs\\lite\\Scripts\\python.exe build_installer.py --skip-tests
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

#: When set, the build is a *release* build: unsigned output and skipped tests are hard
#: failures rather than warnings. Set the same way in every edition so a release run is
#: reproducible from the shell:  $env:ZEROCLOUD_RELEASE_MODE="1"; python build_installer.py
RELEASE_MODE = os.environ.get("ZEROCLOUD_RELEASE_MODE", "").strip().lower() in (
    "1", "true", "yes", "on")

PRODUCT_DIR = Path(__file__).resolve().parent
SUITE_ROOT = PRODUCT_DIR.parent
APP_NAME = "ZeroCloudStandard"
EXE_NAME = f"{APP_NAME}.exe"
WINDOW_TITLE = "Zero-Cloud Standard"
# Every edition installs side by side under one shared parent, with its own leaf. The
# leaf must differ per product: uninstalling one edition must never delete another.
# This must stay equal to the Inno `DefaultDirName` below, so both installers agree.
INSTALL_LEAF = f"ZeroCloud\\{WINDOW_TITLE}"


def log(message: str) -> None:
    print(f"[build] {message}", flush=True)


def _literal_assignment(path: Path, name: str) -> str | None:
    """Read a module-level string constant without importing the module.

    The build script must not import ``zc_ui``: that pulls in customtkinter, Tk and the
    drag-and-drop Tcl extension, none of which belong in a packaging step and which fail
    outright on a headless box. An AST walk keeps this a pure text read.
    """
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError) as exc:
        log(f"ERROR: cannot read {path}: {exc}")
        return None
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id == name:
                if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                    return node.value.value
    return None


def project_version() -> str:
    """Return the single source of truth for the version, and refuse to build on drift.

    ``APP_VERSION`` lives in ``app.py``; ``zc_ui.py`` re-exports it and the UI reads it
    from there. The ``.iss`` used to hard-code "1.0.0" as well, so the three could - and
    did - disagree. Read ``zc_ui.py``, verify ``app.py`` matches, and fail loudly if not.
    """
    version = _literal_assignment(PRODUCT_DIR / "zc_ui.py", "APP_VERSION")
    if not version:
        log("ERROR: could not find APP_VERSION in zc_ui.py")
        raise SystemExit(3)
    app_version = _literal_assignment(PRODUCT_DIR / "app.py", "APP_VERSION")
    if app_version and app_version != version:
        log(f"ERROR: version drift - zc_ui.py says {version!r}, app.py says {app_version!r}")
        log("       fix the source before building; an installer must not lie about itself.")
        raise SystemExit(3)
    return version


def make_version_info(version: str) -> Path:
    """Write a PyInstaller version_info.txt and return its path."""
    parts = version.split(".")
    major = int(parts[0]) if parts[0].isdigit() else 1
    minor = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0
    patch = int(parts[2]) if len(parts) > 2 and parts[2].isdigit() else 0
    filevers = (major, minor, patch, 0)
    prodvers = filevers

    content = f'''# Generated by build_installer.py -- do not edit. Regenerated on every build.
VSVersionInfo(
  ffi=FixedFileInfo(
    filevers={filevers},
    prodvers={prodvers},
    mask=0x3f,
    flags=0x0,
    OS=0x40004,
    fileType=0x1,
    subtype=0x0,
    date=(0, 0)
  ),
  kids=[
    StringFileInfo([
      StringTable(
        '040904B0',
        [StringStruct('CompanyName', 'Pryonx'),
         StringStruct('FileDescription', '{WINDOW_TITLE} - offline invoice extraction'),
         StringStruct('FileVersion', '{version}'),
         StringStruct('InternalName', '{APP_NAME}'),
         StringStruct('LegalCopyright', 'Copyright (C) 2026 Pryonx. All rights reserved.'),
         StringStruct('OriginalFilename', '{EXE_NAME}'),
         StringStruct('ProductName', '{WINDOW_TITLE}'),
         StringStruct('ProductVersion', '{version}')])
    ]),
    VarFileInfo([VarStruct('Translation', [1033, 1200])])
  ]
)
'''
    out = dist_dir() / "version_info.txt"
    out.write_text(content, encoding="utf-8")
    return out


def dist_dir() -> Path:
    return PRODUCT_DIR / "dist" / APP_NAME


def ensure_samples() -> Path | None:
    """Return the bundled sample invoice, generating the corpus if it is missing.

    ``samples/*.pdf`` is gitignored (it is generated, not authored), but the build,
    the selftest and the test suites all need it. Without this, a fresh checkout
    fails with "sample missing" and no indication of how to fix it beyond running a
    script by hand. Regenerate on demand instead, and only fail if we genuinely
    cannot - at which point the message names the exact dependency to install.
    """
    sample = SUITE_ROOT / "samples" / "acme_digital.pdf"
    if sample.exists():
        return sample

    generator = SUITE_ROOT / "tools" / "make_sample_docs.py"
    if not generator.exists():
        log(f"ERROR: sample corpus missing and no generator at {generator}")
        return None

    log(f"sample corpus missing; regenerating with {generator.name} ...")
    try:
        result = subprocess.run([sys.executable, str(generator)], cwd=str(SUITE_ROOT))
    except OSError as exc:
        log(f"ERROR: could not run the sample generator: {exc}")
        return None
    if result.returncode != 0 or not sample.exists():
        log("ERROR: the sample corpus could not be generated.")
        log("       It needs the dev-only dependency fpdf2:  pip install fpdf2")
        return None

    log("sample corpus regenerated.")
    return sample


# ---------------------------------------------------------------------- testing

def run_tests() -> bool:
    log("running unit + GUI test suites ...")
    proc = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests"],
        cwd=PRODUCT_DIR, capture_output=True, text=True)
    combined = (proc.stderr or "") + (proc.stdout or "")
    for line in combined.strip().splitlines()[-6:]:
        log(line)
    if proc.returncode != 0:
        log("TESTS FAILED - build aborted")
        return False
    # A skipped test is an unproven claim. `unittest` still exits 0, which is how a suite
    # that never ran its accuracy tests (missing GGUF weights) could pass a build. Treat a
    # skip as a failure in a release build, and shout about it otherwise.
    skipped = re.search(r"skipped=(\d+)", combined)
    count = int(skipped.group(1)) if skipped else 0
    if count:
        log(f"WARNING: {count} test(s) were skipped - they did not run, so they prove nothing.")
        if RELEASE_MODE:
            log("RELEASE MODE: skipped tests are a hard failure. Download the model weights.")
            return False
    return True


# ------------------------------------------------------------- Inno Setup helper

def find_iscc() -> str | None:
    """Locate Inno Setup's command-line compiler.

    Checked in order: an explicit override, then PATH, then the usual install folders,
    then the registry. Returns None when Inno Setup is not installed, which is the common
    case - this project ships a PowerShell installer as the default path and only uses
    Inno when it is available.
    """
    override = os.environ.get("INNO_SETUP_ISCC")
    if override and Path(override).is_file():
        return override
    found = shutil.which("ISCC.exe") or shutil.which("iscc")
    if found:
        return found
    for candidate in (
            Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"))
            / "Inno Setup 6" / "ISCC.exe",
            Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
            / "Inno Setup 6" / "ISCC.exe"):
        if candidate.is_file():
            return str(candidate)
    try:
        import winreg
        for hive in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
            key = (r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\Inno Setup 6_is1")
            try:
                with winreg.OpenKey(hive, key) as handle:
                    install_dir, _ = winreg.QueryValueEx(handle, "InstallLocation")
                candidate = Path(install_dir) / "ISCC.exe"
                if candidate.is_file():
                    return str(candidate)
            except OSError:
                continue
    except ImportError:  # pragma: no cover - winreg is Windows-only
        pass
    return None


def run_iscc(version: str) -> bool:
    """Compile the .iss into a real installer with Inno Setup, if it is installed."""
    iscc = find_iscc()
    if iscc is None:
        log("Inno Setup not found - skipping the .exe installer.")
        log("  install it, or set INNO_SETUP_ISCC to ISCC.exe, to also produce a setup .exe")
        if RELEASE_MODE:
            log("RELEASE MODE: a setup .exe is required, but Inno Setup is missing.")
            return False
        return True
    log(f"compiling installer with {iscc} ...")
    proc = subprocess.run([iscc, str(PRODUCT_DIR / f"{APP_NAME}.iss")],
                          cwd=str(PRODUCT_DIR), capture_output=True, text=True)
    for line in (proc.stdout or "").strip().splitlines()[-4:]:
        log(line)
    if proc.returncode != 0:
        log("ERROR: Inno Setup failed to compile the installer.")
        for line in (proc.stderr or "").strip().splitlines()[-6:]:
            log(line)
        return False
    log(f"installer written under {PRODUCT_DIR / 'installer'}")
    return True


def sign_file(path: Path) -> bool:
    """Sign a binary if a certificate is configured; hard-fail in release mode if not.

    Windows SmartScreen blocks an unsigned installer for most users, so a release without
    a signature is not a release. The certificate is supplied through the environment so it
    never lives in the repository:

        ZEROCLOUD_SIGN_CERT   path to a .pfx
        ZEROCLOUD_SIGN_PASS   its password
        ZEROCLOUD_SIGN_SHA1   optional /sha1 thumbprint selector for a store cert
    """
    cert = os.environ.get("ZEROCLOUD_SIGN_CERT", "").strip()
    thumbprint = os.environ.get("ZEROCLOUD_SIGN_SHA1", "").strip()
    if not cert and not thumbprint:
        if RELEASE_MODE:
            log(f"RELEASE MODE: {path.name} is unsigned and no certificate is configured.")
            log("  set ZEROCLOUD_SIGN_CERT/ZEROCLOUD_SIGN_PASS (or ZEROCLOUD_SIGN_SHA1).")
            return False
        log(f"not signing {path.name} (no certificate configured).")
        return True
    signtool = shutil.which("signtool.exe") or shutil.which("signtool")
    if not signtool:
        log("ERROR: signtool.exe not found (install the Windows SDK).")
        return False
    command = [signtool, "sign", "/fd", "sha256", "/tr", "http://timestamp.digicert.com",
               "/td", "sha256"]
    if thumbprint:
        command += ["/sha1", thumbprint]
    else:
        command += ["/f", cert]
        password = os.environ.get("ZEROCLOUD_SIGN_PASS", "")
        if password:
            command += ["/p", password]
    command.append(str(path))
    proc = subprocess.run(command, capture_output=True, text=True)
    for line in (proc.stdout or proc.stderr or "").strip().splitlines()[-4:]:
        log(line)
    if proc.returncode != 0:
        log(f"ERROR: signing {path.name} failed.")
        return False
    log(f"signed {path.name}")
    return True


# ----------------------------------------------------------------- spec template

SPEC_TEMPLATE = '''# -*- mode: python ; coding: utf-8 -*-
# Generated by build_installer.py - edit that script, not this file.
#
# Everything the build needs is collected here rather than on the command line, because
# PyInstaller only accepts --distpath/--workpath/--noconfirm/--clean/--log-level together
# with a .spec file.
import glob
import importlib.util
import os

from PyInstaller.utils.hooks import collect_all

APP_NAME = %(app_name)r
PRODUCT_DIR = %(product_dir)r
SUITE_ROOT = %(suite_root)r

# pypdfium2 5.x loads pypdfium2_raw/pdfium.dll through ctypes *relative to its own package
# directory*, so that DLL has to be added as DATA with a package-relative destination.
# PyInstaller's hook only collects version.json and would otherwise flatten the library
# into _internal/, which breaks the lookup and kills pdfplumber at import time.
PAYLOAD_PACKAGES = ('pypdfium2', 'pypdfium2_raw', 'pypdfium2_cfg')
NATIVE_SUFFIXES = ('.dll', '.so', '.dylib', '.pyd')

# The self-test also runs a locked document, so that fixture must travel with the
# frozen bundle or the check cannot run in the shipped build.
datas = [(%(sample)r, 'samples')]
for _name in ('password_protected.pdf',):
    _fixture = os.path.join(SUITE_ROOT, 'samples', _name)
    if os.path.exists(_fixture):
        datas.append((_fixture, 'samples'))

# Brand artwork: the task-bar/window icon and the launch splash are loaded from 'assets'
# at runtime (see app_base_dir in zc_ui), so they must travel inside the bundle.
BRAND_DIR = os.path.join(SUITE_ROOT, 'assets')
for _name in ('zero_cloud.ico', 'zero_cloud.png', 'zero_cloud-splash.png', 'pryonx-mark.png'):
    _asset = os.path.join(BRAND_DIR, _name)
    if os.path.exists(_asset):
        datas.append((_asset, 'assets'))
_icon = os.path.join(BRAND_DIR, 'zero_cloud.ico')
ICON = _icon if os.path.exists(_icon) else None
VERSION_INFO = %(version_info)r
binaries = []
hiddenimports = ['tkinterdnd2']

# Themes/fonts (customtkinter) and the tkdnd Tcl library (drag & drop) must ship in full.
# llama_cpp is collected whole so its ggml/llama DLLs travel with the bundle - the frozen
# app loads them through ctypes and cannot start without them.
for package in ('customtkinter', 'tkinterdnd2', 'llama_cpp'):
    package_datas, package_binaries, package_hidden = collect_all(package)
    datas += package_datas
    binaries += package_binaries
    hiddenimports += package_hidden

for package in PAYLOAD_PACKAGES:
    spec = importlib.util.find_spec(package)
    if spec is None or not spec.origin:
        continue
    package_dir = os.path.dirname(os.path.abspath(spec.origin))
    for path in glob.glob(os.path.join(package_dir, '**', '*'), recursive=True):
        if not os.path.isfile(path):
            continue
        if os.path.splitext(path)[1].lower() not in NATIVE_SUFFIXES + ('.json',):
            continue
        relative_dir = os.path.relpath(os.path.dirname(path), package_dir)
        destination = package if relative_dir == '.' else os.path.join(package, relative_dir)
        datas.append((path, destination))

a = Analysis(
    ['app.py'],
    pathex=[PRODUCT_DIR, SUITE_ROOT],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
)
pyz = PYZ(a.pure, a.zipped_data)

# onedir layout: EXE() with exclude_binaries=True, then COLLECT() gathers the tree.
# (Passing a.binaries/a.datas straight into EXE() would produce a ONEFILE build instead.)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name=APP_NAME,
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,          # windowed: no console on Windows
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=ICON,              # embedded in the .exe: what Explorer and the task bar show
    version=VERSION_INFO,   # FileVersion/ProductVersion in Explorer Details tab
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name=APP_NAME,
)
'''


# ----------------------------------------------------------------------- build

def build(sample: Path, version: str) -> bool:
    version_info_path = make_version_info(version)
    spec_path = PRODUCT_DIR / f"{APP_NAME}.spec"
    spec_path.write_text(SPEC_TEMPLATE % {
        "app_name": APP_NAME,
        "product_dir": str(PRODUCT_DIR),
        "suite_root": str(SUITE_ROOT),
        "sample": str(sample),
        "version_info": str(version_info_path),
    }, encoding="utf-8")
    log(f"spec written: {spec_path.name}")

    for stale in (PRODUCT_DIR / "build", dist_dir()):
        if stale.exists():
            shutil.rmtree(stale, ignore_errors=True)

    # A previous one-file build leaves a stale EXE at the dist root, next to the onedir
    # bundle. It is never shipped, only inflates the reported size and confuses the
    # installer, so drop it (and any old zip) before building.
    dist_root = PRODUCT_DIR / "dist"
    if dist_root.exists():
        for leftover in dist_root.iterdir():
            if leftover.is_file() and leftover.suffix.lower() in (".exe", ".zip"):
                log(f"removing stale artifact: {leftover.name} "
                    f"({leftover.stat().st_size / 1024 / 1024:.1f} MB)")
                leftover.unlink()

    # With a .spec file, PyInstaller only accepts these makespec-adjacent options.
    command = [
        sys.executable, "-m", "PyInstaller",
        "--noconfirm", "--clean",
        f"--distpath={PRODUCT_DIR / 'dist'}",
        f"--workpath={PRODUCT_DIR / 'build'}",
        str(spec_path),
    ]

    log("running PyInstaller ...")
    started = time.perf_counter()
    proc = subprocess.run(command, cwd=PRODUCT_DIR, capture_output=True, text=True)
    for line in (proc.stdout or "").splitlines()[-8:]:
        log(line)
    if proc.returncode != 0:
        log("--- stderr tail ---")
        log((proc.stderr or "")[-3000:])
        return False

    exe = dist_dir() / EXE_NAME
    if not exe.exists():
        log(f"build finished but {EXE_NAME} is missing")
        return False

    # The customer-facing README is not a Python file, so PyInstaller will not pick it
    # up. Copy it into the bundle so it ships with the install.
    readme = PRODUCT_DIR / "README.md"
    if readme.exists():
        shutil.copy2(readme, dist_dir() / "README.md")

    total = sum(f.stat().st_size for f in dist_dir().rglob("*") if f.is_file())
    log(f"build OK in {time.perf_counter() - started:.1f}s -> {dist_dir()} "
        f"({total / 1024 / 1024:.1f} MB)")
    return True


# ------------------------------------------------------------- frozen verification

# How long the GUI gets to put a window on screen before we call it a failure.
# Standard/Pro load real GGUF weights, so this is generous on purpose.
GUI_STARTUP_TIMEOUT = 90
# How often to poll for the window while waiting.
GUI_POLL_INTERVAL = 2


def verify_frozen_gui(app_dir: Path, exe: Path) -> bool:
    """Start the frozen exe the way a customer does and require a real window.

    ``--selftest`` is NOT a substitute for this. The shipped Lite build passed its
    self-test *and* ``--launch-check`` while being completely unable to start, because
    ``main()`` called ``mainloop()`` on the app *class* rather than an instance:

        CTk.mainloop() missing 1 required positional argument: 'self'

    Both of those checks avoided the broken code path, so the build looked green and
    every customer saw "nothing happens". Only launching the real binary and demanding
    an actual window exercises ``main()``. Do not "optimise" this away.
    """
    if os.name != "nt":
        log("SKIP: GUI launch verification only implemented for Windows")
        return True

    log(f"launching frozen GUI (no args) and waiting up to "
        f"{GUI_STARTUP_TIMEOUT}s for a window ...")
    proc = subprocess.Popen([str(exe)], cwd=app_dir)
    deadline = time.monotonic() + GUI_STARTUP_TIMEOUT
    title = ""
    try:
        while time.monotonic() < deadline:
            # A crash handler may already have written a report next to the exe.
            if proc.poll() is not None:
                log(f"GUI LAUNCH FAILED: executable exited immediately with code "
                    f"{proc.returncode} - it never showed a window")
                return False
            title = _window_title(proc.pid)
            if title:
                break
            time.sleep(GUI_POLL_INTERVAL)

        if not title:
            log(f"GUI LAUNCH FAILED: no window appeared within {GUI_STARTUP_TIMEOUT}s")
            return False
        if WINDOW_TITLE.lower() not in title.lower():
            log(f"GUI LAUNCH FAILED: window title {title!r} does not contain "
                f"{WINDOW_TITLE!r}")
            return False
        log(f"GUI LAUNCH OK     : {title}")
    finally:
        _terminate(proc)

    return True


def _window_title(pid: int) -> str:
    """Return the main window title for ``pid``, or "" if it has none yet."""
    try:
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        found = ""

        EnumWindowsProc = ctypes.WINFUNCTYPE(
            wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

        def callback(hwnd, _lparam):
            nonlocal found
            if not user32.IsWindowVisible(hwnd):
                return True
            owner = wintypes.DWORD()
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(owner))
            if owner.value != pid:
                return True
            length = user32.GetWindowTextLengthW(hwnd)
            if length:
                buf = ctypes.create_unicode_buffer(length + 1)
                user32.GetWindowTextW(hwnd, buf, length + 1)
                if buf.value.strip():
                    found = buf.value
                    return False
            return True

        user32.EnumWindows(EnumWindowsProc(callback), 0)
        return found
    except Exception:                      # pragma: no cover - diagnostics only
        return ""


def _terminate(proc: subprocess.Popen) -> None:
    """Close the probe process, escalating if it ignores the polite request."""
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        log("WARNING: probe process ignored terminate(); killing it")
        proc.kill()


def verify_frozen() -> bool:
    """Launch the frozen exe in self-test mode: proves the bundle really runs."""
    app_dir = dist_dir()
    exe = app_dir / EXE_NAME
    report_file = app_dir / "selftest_report.json"
    for stale in (report_file, app_dir / "selftest_output"):
        if stale.is_dir():
            shutil.rmtree(stale, ignore_errors=True)
        elif stale.exists():
            stale.unlink()

    log("launching frozen executable with --selftest ...")
    kwargs: dict = {"capture_output": True, "text": True, "timeout": 300}
    if os.name == "nt":
        kwargs["creationflags"] = 0x08000000      # CREATE_NO_WINDOW
    proc = subprocess.run([str(exe), "--selftest"], cwd=app_dir, **kwargs)

    if not report_file.exists():
        log("FROZEN VERIFICATION FAILED: no selftest_report.json was written")
        return False

    report = json.loads(report_file.read_text(encoding="utf-8"))
    log(f"frozen exit code : {proc.returncode}")
    log(f"frozen ok        : {report.get('ok')}")
    log(f"frozen python    : {report.get('python')} (frozen={report.get('frozen')})")
    log(f"dnd available    : {report.get('dnd_available')}")
    status = report.get("model_status") or {}
    log(f"model            : {status.get('message', 'n/a')}")
    record = report.get("record", {})
    log(f"extracted        : vendor={record.get('vendor')!r} total={record.get('grand_total')} "
        f"{record.get('currency')} conf={record.get('confidence')} "
        f"items={len(record.get('line_items') or [])}")
    for fmt, path in (report.get("exports") or {}).items():
        log(f"  export {fmt:<5}: {Path(path).name} "
            f"({Path(path).stat().st_size if Path(path).exists() else 0} bytes)")

    if report.get("error"):
        log(f"error: {report['error']}")
    if not report.get("ok") or proc.returncode != 0:
        log("FROZEN VERIFICATION FAILED")
        return False
    if not verify_frozen_gui(app_dir, exe):
        return False
    if not (app_dir / "_internal" / "pypdfium2_raw" / "pdfium.dll").exists():
        log("WARNING: pdfium.dll is not at its expected location in the bundle")
    log("FROZEN VERIFICATION PASSED")
    return True


# ------------------------------------------------------------------- installer

INSTALL_PS1 = '''# Zero-Cloud Standard - installer / uninstaller
# Portable onedir build: copies the app to a target folder, creates Start Menu and
# Desktop shortcuts, and registers an uninstaller. No admin rights required.
[CmdletBinding()]
param(
    [string]$InstallDir = "$env:LOCALAPPDATA\\Programs\\{install_dir}",
    [switch]$Uninstall
)

$ErrorActionPreference = 'Stop'
$title = '{title}'
# This script lives inside the application folder, so the payload is the script's own
# directory (not a nested subfolder).
$source = $PSScriptRoot
$exe = '{exe_name}'
$startMenu = Join-Path $env:APPDATA 'Microsoft\\Windows\\Start Menu\\Programs'
$desktop = [Environment]::GetFolderPath('Desktop')
$uninstallExe = Join-Path $InstallDir 'uninstall.ps1'

function New-Shortcut([string]$Path) {{
    $shell = New-Object -ComObject WScript.Shell
    $shortcut = $shell.CreateShortcut($Path)
    $shortcut.TargetPath = Join-Path $InstallDir $exe
    $shortcut.WorkingDirectory = $InstallDir
    $shortcut.Description = '{title} - fully local invoice extraction'
    $shortcut.Save()
}}

if ($Uninstall) {{
    foreach ($path in @((Join-Path $startMenu '{title}.lnk'), (Join-Path $desktop '{title}.lnk'))) {{
        if (Test-Path $path) {{ Remove-Item $path -Force }}
    }}
    # Do NOT wipe $InstallDir wholesale. Air-gapped users are told to drop the .gguf
    # weights into a models folder beside the executable, and those are gigabytes the
    # customer downloaded themselves - deleting them on uninstall is data loss, not
    # cleanup. Remove only what this installer put there, and keep every .gguf.
    $keptWeights = @()
    if (Test-Path $InstallDir) {{
        Get-ChildItem -LiteralPath $InstallDir -Force -ErrorAction SilentlyContinue |
            Where-Object {{ $_.Name -ne 'models' }} |
            Remove-Item -Recurse -Force -ErrorAction SilentlyContinue

        # This build ships no weights of its own, so anything inside models/ was put
        # there by the customer. Keep the folder and its entire contents untouched
        # rather than guessing which files are ours - a wrong guess deletes data.
        $modelsDir = Join-Path $InstallDir 'models'
        if (Test-Path $modelsDir) {{
            $keptWeights = @(Get-ChildItem -LiteralPath $modelsDir -Force -ErrorAction SilentlyContinue)
        }}
    }}
    Write-Host "Uninstalled $title from $InstallDir"
    if ($keptWeights.Count -gt 0) {{
        Write-Host ("Kept {{0}} model file(s) in the models folder - delete it by hand if you no longer need them:" -f $keptWeights.Count)
        foreach ($w in $keptWeights) {{ Write-Host "  $($w.Name)  ($([math]::Round($w.Length / 1MB, 1)) MB)" }}
    }}
    return
}}

if (-not (Test-Path $source)) {{ throw "Application folder not found: $source" }}
if (Get-Process -Name '{process_name}' -ErrorAction SilentlyContinue) {{
    Write-Warning "Close the running application first, then re-run this script."
}}

New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
Copy-Item -Path (Join-Path $source '*') -Destination $InstallDir -Recurse -Force

New-Item -ItemType Directory -Force -Path $startMenu | Out-Null
New-Shortcut (Join-Path $startMenu '{title}.lnk')
if (Test-Path $desktop) {{ New-Shortcut (Join-Path $desktop '{title}.lnk') }}

# Bake the *actual* install directory into the uninstaller: it must not fall back to the
# default, otherwise uninstalling a custom -InstallDir silently does nothing.
$uninstaller = @"
param([switch]`$Uninstall)
& "`$PSScriptRoot\\install.ps1" -InstallDir "$InstallDir" -Uninstall
"@
$uninstaller | Set-Content -Path $uninstallExe -Encoding UTF8

Write-Host ""
Write-Host "Installed $title to $InstallDir"
Write-Host "Start Menu / Desktop shortcut created."
Write-Host "Uninstall:  powershell -ExecutionPolicy Bypass -File `"$uninstallExe`""
Write-Host ""
'''

INNO_ISS = r'''; Generated by build_installer.py - requires Inno Setup 6 to compile a real MSI/setup.exe.
; This project intentionally does not depend on Inno Setup; run install.ps1 instead.
#define MyAppName "{title}"
#define MyAppExeName "{exe_name}"
#define MyAppVersion "{version}"

[Setup]
AppId={{{{2B7F1D83-4C52-4A7B-9E21-3D6B8C4FA02}}}}
AppName={{#MyAppName}}
AppVersion={{#MyAppVersion}}
DefaultDirName={{localappdata}}\\Programs\\ZeroCloud\\{{#MyAppName}}
DefaultGroupName={{#MyAppName}}
OutputDir=installer
OutputBaseFilename={app_dir_name}-Setup-{{#MyAppVersion}}
Compression=lzma2
SolidCompression=yes
PrivilegesRequired=lowest
ArchitecturesInstallIn64BitMode=x64compatible
SetupIconFile=..\assets\zero_cloud.ico
UninstallDisplayIcon={{app}}\\{{#MyAppExeName}}

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Shortcuts:"

[Files]
Source: "dist\\{app_dir_name}\\*"; DestDir: "{{app}}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{{group}}\\{{#MyAppName}}"; Filename: "{{app}}\\{{#MyAppExeName}}"
Name: "{{autodesktop}}\\{{#MyAppName}}"; Filename: "{{app}}\\{{#MyAppExeName}}"; Tasks: desktopicon

[UninstallDelete]
; Runtime artefacts (selftest_report.json, launch_check.json, selftest_output/) are
; written next to the executable and are not tracked by [Files], so they must be named
; explicitly or the install folder survives an uninstall.
;
; Deliberately NOT "Type: filesandordirs; Name: {{app}}": every file listed under [Files]
; is already removed by Inno, and the only things in {{app}} that are not ours are the model
; weights an air-gapped user dropped into the models folder -- several GB of their own data.
; Deleting those on uninstall is data loss, not cleanup. Anything we did not ship is left.
Type: files; Name: "{{app}}\\selftest_report.json"
Type: files; Name: "{{app}}\\launch_check.json"
Type: filesandordirs; Name: "{{app}}\\selftest_output"
Type: files; Name: "{{app}}\\crash.log"

[Run]
Filename: "{{app}}\\{{#MyAppExeName}}"; Description: "Launch {{#MyAppName}}"; Flags: nowait postinstall skipifsilent
'''


def write_installer_scripts(version: str) -> None:
    dist_dir().mkdir(parents=True, exist_ok=True)
    (dist_dir() / "install.ps1").write_text(
        INSTALL_PS1.format(exe_name=EXE_NAME, title=WINDOW_TITLE, process_name=APP_NAME,
                               install_dir=INSTALL_LEAF),
        encoding="utf-8")
    (PRODUCT_DIR / f"{APP_NAME}.iss").write_text(
        INNO_ISS.format(app_dir_name=APP_NAME, exe_name=EXE_NAME, title=WINDOW_TITLE,
                        version=version),
        encoding="utf-8")
    log(f"installer scripts written: dist\\{APP_NAME}\\install.ps1 and {APP_NAME}.iss")


# -------------------------------------------------------------------------- main

def main() -> int:
    parser = argparse.ArgumentParser(description="Build and verify the Zero-Cloud Standard app")
    parser.add_argument("--skip-tests", action="store_true",
                        help="do not run the test suites before building")
    parser.add_argument("--installer", action="store_true",
                        help="also compile the .exe installer with Inno Setup, if installed")
    parser.add_argument("--sign", action="store_true",
                        help="sign the built .exe and installer (needs a configured certificate)")
    parser.add_argument("--release", action="store_true",
                        help="release build: unsigned output and skipped tests are fatal")
    args = parser.parse_args()

    if args.release:
        globals()["RELEASE_MODE"] = True

    version = project_version()
    log(f"{WINDOW_TITLE} {version}" + (" (RELEASE MODE)" if RELEASE_MODE else ""))

    sample = ensure_samples()
    if sample is None:
        log("build aborted: the sample corpus is required and could not be produced.")
        return 3

    if not args.skip_tests and not run_tests():
        return 1
    if not build(sample, version):
        return 1
    if not verify_frozen():
        return 2

    exe = dist_dir() / EXE_NAME
    if args.sign and not sign_file(exe):
        return 4

    write_installer_scripts(version)
    if args.installer and not run_iscc(version):
        return 5

    log("")
    log("=" * 66)
    log(f"{WINDOW_TITLE} {version} build complete -> {dist_dir()}")
    log("To install:  powershell -ExecutionPolicy Bypass -File install.ps1")
    log("=" * 66)
    return 0


if __name__ == "__main__":
    sys.exit(main())

