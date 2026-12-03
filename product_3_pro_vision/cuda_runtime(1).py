"""Make the CUDA runtime importable *before* ``llama_cpp`` is loaded.

The prebuilt ``cu124`` wheel of ``llama-cpp-python`` ships ``ggml-cuda.dll`` but **not** the
CUDA runtime it links against (``cudart64_12.dll``, ``cublas64_12.dll``,
``cublasLt64_12.dll``). On a machine with an NVIDIA driver but no CUDA Toolkit, importing
``llama_cpp`` therefore dies with::

    RuntimeError: Failed to load shared library '...llama.dll': ... or one of its dependencies

Rather than require a ~4 GB toolkit install and administrator rights, the runtime ships in
the ``nvidia-*-cu12`` pip packages. This module adds their ``bin`` directories to the DLL
search path (both ``os.add_dll_directory`` and ``PATH``, because the two mechanisms cover
different loader paths on Windows).

Import this module **before** ``llama_cpp`` anywhere - see ``extractor.py``. It is a no-op
on CPU-only installs and harmless when CUDA is already on the system.
"""

from __future__ import annotations

import glob
import os
import site
import sys

_done = False
_added: list[str] = []


def _candidate_dirs() -> list[str]:
    roots: list[str] = []
    for getter in (getattr(site, "getsitepackages", None), getattr(site, "getusersitepackages", None)):
        if getter is None:
            continue
        try:
            value = getter()
        except Exception:  # noqa: BLE001 - a broken site-packages must not be fatal
            continue
        roots.extend(value if isinstance(value, (list, tuple)) else [value])
    roots.append(os.path.join(sys.prefix, "Lib", "site-packages"))
    roots.append(os.path.join(sys.base_prefix, "Lib", "site-packages"))
    if getattr(sys, "frozen", False):          # PyInstaller onedir
        roots.append(os.path.join(os.path.dirname(sys.executable), "_internal"))

    found: list[str] = []
    for root in roots:
        if not root or not os.path.isdir(root):
            continue
        found += glob.glob(os.path.join(root, "nvidia", "*", "bin"))
    return found


def enable() -> list[str]:
    """Register the NVIDIA runtime directories. Idempotent; returns what was added."""
    global _done, _added
    if _done:
        return list(_added)

    _done = True
    for folder in sorted(set(_candidate_dirs())):
        if not os.path.isdir(folder):
            continue
        os.environ["PATH"] = folder + os.pathsep + os.environ.get("PATH", "")
        try:
            os.add_dll_directory(folder)       # Python 3.8+, Windows only
        except (AttributeError, OSError):
            pass
        _added.append(folder)
    return list(_added)


def cuda_runtime_dirs() -> list[str]:
    """The directories that :func:`enable` registered (empty before it runs)."""
    return list(_added)


def describe() -> dict:
    """Diagnostics for the Settings page."""
    return {"runtime_dirs": cuda_runtime_dirs(), "enabled": _done}
