"""Run every product's test suite from one place, on this machine.

Why this exists
---------------
There is no CI service for this project (and none is wanted): the product is a local,
offline desktop tool and the tests that matter - the accuracy tests - need multi-gigabyte
GGUF weights and a working Vulkan/CUDA backend that no hosted runner provides. So the
"pipeline" is a script a human runs before cutting a release, on the machine that actually
has the models.

It runs each product in its own virtual environment (``.venvs/<name>``) because the three
editions deliberately do not share dependencies, then reports a single PASS/FAIL summary.

Usage::

    python tools/run_tests.py                # every edition that has a venv
    python tools/run_tests.py --product lite
    python tools/run_tests.py --product standard --product pro
    python tools/run_tests.py --verbose

Exit code is 0 only when every selected suite passed with **no skipped tests** - a skip is
an unproven claim, and the whole point of running here is to prove the claims before a
release.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRODUCTS = {
    "lite": ROOT / "product_1_lite",
    "standard": ROOT / "product_2_standard",
    "pro": ROOT / "product_3_pro_vision",
}


def venv_python(name: str) -> Path | None:
    for candidate in (
            ROOT / ".venvs" / name / "Scripts" / "python.exe",   # Windows
            ROOT / ".venvs" / name / "bin" / "python"):           # POSIX
        if candidate.exists():
            return candidate
    return None


def run_suite(name: str, verbose: bool) -> dict:
    product = PRODUCTS[name]
    python = venv_python(name)
    if python is None:
        return {"name": name, "ok": False, "skipped": 0, "ran": 0,
                "detail": "no virtualenv at .venvs/%s" % name}
    command = [str(python), "-m", "unittest", "discover", "-s", "tests"]
    if verbose:
        command.append("-v")
    proc = subprocess.run(command, cwd=str(product), capture_output=True, text=True)
    combined = (proc.stderr or "") + (proc.stdout or "")
    ran = re.search(r"Ran (\d+) test", combined)
    skipped = re.search(r"skipped=(\d+)", combined)
    failures = re.search(r"failures=(\d+)", combined)
    errors = re.search(r"errors=(\d+)", combined)
    bad = int(failures.group(1) if failures else 0) + int(errors.group(1) if errors else 0)
    skip_count = int(skipped.group(1)) if skipped else 0
    ok = proc.returncode == 0 and bad == 0 and skip_count == 0
    return {"name": name, "ok": ok, "skipped": skip_count,
            "ran": int(ran.group(1)) if ran else 0,
            "detail": "" if ok else "returncode=%d failures/errors=%d skipped=%d"
                      % (proc.returncode, bad, skip_count),
            "output": combined}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--product", action="append", choices=sorted(PRODUCTS),
                    help="only run this edition (repeatable)")
    ap.add_argument("--verbose", action="store_true", help="per-test output")
    args = ap.parse_args(argv)

    selected = args.product or list(PRODUCTS)
    results = []
    for name in selected:
        print(f"=== {name} ===", flush=True)
        result = run_suite(name, args.verbose)
        results.append(result)
        print(f"    {'PASS' if result['ok'] else 'FAIL'}: "
              f"{result['ran']} run, {result['skipped']} skipped  {result['detail']}")
        if not result["ok"] and not args.verbose and result.get("output"):
            for line in result["output"].strip().splitlines()[-12:]:
                print(f"    | {line}")

    failed = [r["name"] for r in results if not r["ok"]]
    print()
    if failed:
        print(f"FAILED: {', '.join(failed)}")
        return 1
    print(f"ALL GREEN: {', '.join(r['name'] for r in results)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
