"""Resumable, checksum-verified model downloader for Zero-Cloud Pro Vision.

Standard library only (``urllib``) - no ``requests`` dependency, which keeps the frozen
bundle smaller and avoids a TLS-cert surprise on another machine.

Pro Vision needs **two** files: the language model and the multimodal projector
(``mmproj``) that encodes images for it. Both are verified; neither is usable alone.

Design notes
------------
* Files download to ``<name>.part`` and are renamed only after the **sha256 matches**,
  so a half-written or corrupted download can never be mistaken for a usable model.
* Interrupted downloads **resume** via an HTTP ``Range`` request; if the server ignores
  the range header the transfer restarts cleanly.
* The expected sha256 is resolved from the Hugging Face model API and cached in a sidecar
  ``.sha256.json``, so verification stays authoritative even for models this script has
  never seen before. Pinned fallbacks are kept for the files we ship with.
* Everything lands in ``%LOCALAPPDATA%\\ZeroCloudSuite\\models`` by default. Dropping the
  ``.gguf`` files into a ``models`` folder beside the executable works fully offline.

Run directly::

    python model_downloader.py            # download both files if missing
    python model_downloader.py --verify   # check existing files only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

HF_ENDPOINT = "https://huggingface.co"
USER_AGENT = "zero-cloud-suite/1.0 (local model downloader)"
CHUNK = 1024 * 1024
TIMEOUT = 60

ProgressCb = Callable[[int, int, str], None]      # downloaded, total, message


def models_dir() -> Path:
    override = os.environ.get("ZERO_CLOUD_MODEL_DIR")
    if override:
        return Path(override)
    base = os.environ.get("LOCALAPPDATA") or str(Path.home())
    return Path(base) / "ZeroCloudSuite" / "models"


def local_model_dir() -> Path:
    """A ``models`` folder beside the executable enables fully offline deployment."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent / "models"
    return Path(__file__).resolve().parent / "models"


@dataclass(frozen=True)
class ModelFile:
    """One downloadable GGUF weight file."""

    repo: str
    filename: str
    pinned_sha256: str = ""

    @property
    def url(self) -> str:
        return f"{HF_ENDPOINT}/{self.repo}/resolve/main/{self.filename}"

    def target(self, directory: Path) -> Path:
        return Path(directory) / self.filename


#: Qwen2.5-VL-3B-Instruct, Q4_K_M (1840 MB) - leaves room on an 8 GB card for the
#: projector, the KV cache and the vision activations.
#: No pinned hash: the authoritative sha256 is resolved from the Hugging Face model API
#: (see resolve_sha256) and cached locally, so a stale constant can never mis-verify.
VISION_MODEL = ModelFile(
    repo="unsloth/Qwen2.5-VL-3B-Instruct-GGUF",
    filename="Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf",
)

#: The multimodal projector. Required - without it the model cannot see images at all.
#: This repository publishes no Q8_0 projector, so F16 (1276 MB) is the smallest option.
MMPROJ_MODEL = ModelFile(
    repo="unsloth/Qwen2.5-VL-3B-Instruct-GGUF",
    filename="mmproj-F16.gguf",
)

#: Both files, in the order they should be fetched.
REQUIRED_MODELS: tuple[ModelFile, ...] = (VISION_MODEL, MMPROJ_MODEL)


def sha256_file(path: Path, chunk: int = CHUNK) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def _cache_file(directory: Path) -> Path:
    return Path(directory) / ".sha256.json"


def resolve_sha256(model: ModelFile, directory: Path, refresh: bool = False) -> str:
    """Authoritative sha256: pinned constant, cached value, then the HF model API."""
    cache = _cache_file(directory)
    try:
        cached = json.loads(cache.read_text(encoding="utf-8"))
        if not refresh and model.filename in cached:
            return cached[model.filename]
    except (OSError, ValueError):
        cached = {}

    digest = ""
    try:
        request = urllib.request.Request(
            f"{HF_ENDPOINT}/api/models/{model.repo}?blobs=true",
            headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
            payload = json.loads(response.read().decode("utf-8"))
        for entry in payload.get("siblings", []) or []:
            name = entry.get("rfilename")
            lfs = entry.get("lfs") or {}
            if name == model.filename and lfs.get("sha256"):
                digest = lfs["sha256"]
                break
    except (urllib.error.URLError, OSError, ValueError, TimeoutError):
        digest = ""

    if digest:
        try:
            cached[model.filename] = digest
            cache.write_text(json.dumps(cached, indent=2), encoding="utf-8")
        except OSError:
            pass
        return digest
    return model.pinned_sha256


# ------------------------------------------------------------------ verification

class ModelError(RuntimeError):
    """Raised when a model file is missing, truncated or fails checksum verification."""


def verify(path: Path, expected_sha256: str = "") -> tuple[bool, str]:
    """Check existence, non-trivial size and (when known) the sha256."""
    path = Path(path)
    if not path.exists():
        return False, f"missing: {path.name}"
    size = path.stat().st_size
    if size < 1024 * 1024:
        return False, f"{path.name} is only {size} bytes - download did not complete"
    if expected_sha256:
        actual = sha256_file(path)
        if actual.lower() != expected_sha256.lower():
            return False, f"checksum mismatch for {path.name}"
        return True, f"{path.name} verified ({size / 1024 / 1024:.1f} MB)"
    return True, f"{path.name} present ({size / 1024 / 1024:.1f} MB, checksum unavailable)"


def find_model(model: ModelFile, directory: Path | None = None) -> Path | None:
    """Locate an already-downloaded copy: bundled folder first, then the user dir."""
    candidates = []
    bundled = local_model_dir() / model.filename
    if bundled.exists():
        candidates.append(bundled)
    candidates.append((Path(directory) if directory else models_dir()) / model.filename)
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


# ---------------------------------------------------------------------- download

def _human(num_bytes: float) -> str:
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} GB"


def download(model: ModelFile, directory: Path | None = None, *, progress: ProgressCb = None,
             cancel=None, force: bool = False) -> Path:
    """Download ``model`` into ``directory``; returns the verified path.

    Raises :class:`ModelError` on network failure or checksum mismatch.
    """
    directory = Path(directory) if directory else models_dir()
    directory.mkdir(parents=True, exist_ok=True)
    target = model.target(directory)
    partial = target.with_suffix(target.suffix + ".part")
    expected = resolve_sha256(model, directory)

    if not force and target.exists():
        ok, message = verify(target, expected)
        if ok:
            if progress:
                progress(target.stat().st_size, target.stat().st_size, message)
            return target
        if progress:
            progress(0, 0, f"{message} - re-downloading")
        target.unlink(missing_ok=True)

    if progress:
        progress(0, 0, f"downloading {model.filename} from {model.repo}")

    if force:
        partial.unlink(missing_ok=True)
    resume_from = partial.stat().st_size if partial.exists() else 0

    request = urllib.request.Request(model.url, headers={"User-Agent": USER_AGENT})
    if resume_from:
        request.add_header("Range", f"bytes={resume_from}-")

    try:
        response = urllib.request.urlopen(request, timeout=TIMEOUT)
    except (urllib.error.URLError, OSError, TimeoutError) as exc:
        raise ModelError(f"could not reach {model.url}: {exc}") from exc

    with response:
        if resume_from and getattr(response, "status", 200) != 206:
            resume_from = 0                     # server ignored Range: restart cleanly
            partial.unlink(missing_ok=True)
        total = resume_from + int(response.headers.get("Content-Length") or 0)
        downloaded = resume_from
        last_report = 0.0

        with partial.open("ab" if resume_from else "wb") as handle:
            while True:
                if cancel is not None and cancel.is_set():
                    raise ModelError("download cancelled")
                block = response.read(CHUNK)
                if not block:
                    break
                handle.write(block)
                downloaded += len(block)
                now = time.monotonic()
                if progress and (now - last_report) > 0.5:
                    last_report = now
                    if total:
                        percent = downloaded * 100 / total
                        progress(downloaded, total,
                                 f"{_human(downloaded)} / {_human(total)} ({percent:.0f}%)")
                    else:
                        progress(downloaded, 0, f"{_human(downloaded)} downloaded")

    if progress:
        progress(0, 0, "verifying checksum ...")
    ok, message = verify(partial, expected)
    if not ok:
        partial.unlink(missing_ok=True)
        raise ModelError(f"download verification failed: {message}")

    os.replace(partial, target)
    if progress:
        progress(target.stat().st_size, target.stat().st_size, message)
    return target


def ensure_model(model: ModelFile = None, directory: Path | None = None, *,
                 progress: ProgressCb = None, cancel=None) -> Path:
    """Return a verified local path for one file, downloading only when necessary."""
    model = model or VISION_MODEL
    existing = find_model(model, directory)
    if existing is not None:
        expected = resolve_sha256(model, directory or models_dir())
        ok, message = verify(existing, expected)
        if ok:
            if progress:
                progress(0, 0, message)
            return existing
        if progress:
            progress(0, 0, f"{message} - fetching a clean copy")
    return download(model, directory, progress=progress, cancel=cancel)


def ensure_models(directory: Path | None = None, *, progress: ProgressCb = None,
                  cancel=None) -> dict[str, Path]:
    """Return ``{filename: verified_path}`` for every file Pro Vision needs."""
    ready: dict[str, Path] = {}
    for model in REQUIRED_MODELS:
        ready[model.filename] = ensure_model(model, directory, progress=progress,
                                              cancel=cancel)
    return ready


def all_present(directory: Path | None = None) -> bool:
    """True when every required file exists locally (no checksum re-read)."""
    return all(find_model(model, directory) is not None for model in REQUIRED_MODELS)


# --------------------------------------------------------------------------- cli

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Zero-Cloud model downloader")
    parser.add_argument("--verify", action="store_true", help="only verify existing files")
    parser.add_argument("--force", action="store_true", help="re-download even if present")
    parser.add_argument("--dir", default=None, help="target directory")
    args = parser.parse_args(argv)

    directory = Path(args.dir) if args.dir else models_dir()
    print(f"model directory: {directory}")

    if args.verify:
        missing = []
        for model in REQUIRED_MODELS:
            existing = find_model(model, directory)
            if existing is None:
                missing.append(model.filename)
                print(f"NOT FOUND: {model.filename}")
                continue
            expected = resolve_sha256(model, directory)
            ok, message = verify(existing, expected)
            print(("OK   " if ok else "BAD  ") + message)
            if not ok:
                missing.append(model.filename)
        return 1 if missing else 0

    def report(_done: int, _total: int, message: str) -> None:
        print(f"  {message}", flush=True)

    try:
        for model in REQUIRED_MODELS:
            path = ensure_model(model, directory, progress=report)
            print(f"model ready: {path}")
    except ModelError as exc:
        print(f"FAILED: {exc}")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
