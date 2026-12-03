"""Document search for Pro Vision - by filename, by content, and over extraction records.

Three scopes, deliberately separate because they cost wildly different amounts:

* ``search_filenames`` walks a folder and matches names - instant, no model.
* ``search_content`` reads documents looking for text - fast for PDFs with a text
  layer, expensive for scans (one vision pass per page), so it is capped, cancellable
  and reports exactly which engine produced each match.
* ``search_records`` filters already-extracted history rows - instant, no I/O.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Callable, Iterable

import extractor

ProgressCb = Callable[[int, int, str], None]
ResultCb = Callable[[dict], None]

SUPPORTED_SUFFIXES = extractor.IMAGE_SUFFIXES | {".pdf"}

#: Folders never worth descending into when searching a user's disk.
_SKIP_DIRS = {".git", "node_modules", "__pycache__", "$recycle.bin", "system volume information",
              ".venv", "venv", ".cache"}

MAX_FILENAME_RESULTS = 500
MAX_SEARCH_DOCS = 50          # content search default cap - scans are slow on CPU
TRANSCRIBE_MAX_PAGES = 2      # pages per document the content search will read as pixels


def _iter_documents(root: Path) -> Iterable[Path]:
    """Yield supported document files under ``root``, directories first-seen order."""
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames
                       if d.lower() not in _SKIP_DIRS and not d.startswith(".")]
        for name in sorted(filenames):
            path = Path(dirpath) / name
            if path.suffix.lower() in SUPPORTED_SUFFIXES:
                yield path


# ------------------------------------------------------------------ filename search

def search_filenames(root: str | Path, query: str, *,
                     max_results: int = MAX_FILENAME_RESULTS) -> list[dict]:
    """Find files whose *name* contains ``query`` (case-insensitive).

    The "my computer has a doc named hr" case: pure filesystem matching, no document is
    opened, so this is instant even over a whole drive subtree.
    """
    root_path = Path(root).expanduser()
    if not root_path.is_dir():
        return []
    needle = (query or "").strip().lower()
    if not needle:
        return []

    results: list[dict] = []
    for path in _iter_documents(root_path):
        if needle in path.name.lower():
            try:
                stat = path.stat()
                size_kb = round(stat.st_size / 1024, 1)
                modified = stat.st_mtime
            except OSError:
                size_kb, modified = 0.0, 0.0
            results.append({"path": str(path), "name": path.name,
                            "folder": str(path.parent), "size_kb": size_kb,
                            "modified": modified, "match": "filename"})
            if len(results) >= max_results:
                break
    return results


# ------------------------------------------------------------------ content search

def _document_text(path: Path) -> tuple[str, str]:
    """Best-effort text for one document. Returns ``(text, source)``.

    ``source`` is "text-layer" or "vision" so the UI can label how trustworthy a match
    is - a vision transcription can hallucinate a word that is not really there.
    """
    if path.suffix.lower() == ".pdf":
        try:
            texts, _count = extractor.extract_text(path)
            text = "\n".join(t for t in texts if t)
            if len(text.strip()) >= extractor.MIN_TEXT_CHARS:
                return text, "text-layer"
        except Exception:  # noqa: BLE001 - fall through to the pixel read
            pass
    return "", "unreadable"


def _default_transcriber(path: Path, *, model_path=None, quality: str = "quick",
                         max_pages: int = TRANSCRIBE_MAX_PAGES,
                         progress: ProgressCb | None = None, cancel=None) -> tuple[str, str]:
    """Text-layer fast path, then a vision transcription for scans and images.

    Kept as one injectable callable so tests can stub it and the UI can swap quality.
    """
    text, source = _document_text(path)
    if source == "text-layer":
        return text, source

    # Pixel path: render up to ``max_pages`` and ask the model to transcribe.
    try:
        llm = extractor.load_model(model_path)
    except Exception:  # noqa: BLE001 - model missing is a per-file failure, not fatal
        return "", "model-unavailable"

    plan = extractor.plan_input(str(path), "always")
    images: list[str] = []
    try:
        for _i, _t, page_images, _c in extractor.iter_page_inputs(
                path, plan, max_pages=max_pages, quality=quality, progress=progress):
            if cancel is not None and cancel.is_set():
                break
            images.extend(page_images)
    except Exception:  # noqa: BLE001
        return "", "render-failed"
    if not images:
        return "", "unreadable"

    prompt = [
        {"role": "system", "content":
            "Transcribe every piece of visible text in this document image, in reading "
            "order. Output plain text only - no commentary, no JSON."},
        {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": url}} for url in images] + [
            {"type": "text", "text": "Transcribe the text."}]},
    ]
    try:
        response = llm.create_chat_completion(
            messages=prompt, temperature=0.0, max_tokens=1200)
        text = response["choices"][0]["message"]["content"] or ""
    except Exception:  # noqa: BLE001
        return "", "vision-failed"
    return text, "vision"


def search_content(paths: Iterable[str | Path], query: str, *,
                   model_path=None, quality: str = "quick",
                   max_pages: int = TRANSCRIBE_MAX_PAGES,
                   max_docs: int = MAX_SEARCH_DOCS,
                   transcribe=None,
                   progress: ProgressCb | None = None,
                   on_result: ResultCb | None = None,
                   cancel=None) -> list[dict]:
    """Find documents whose *content* contains ``query`` (case-insensitive).

    ``transcribe`` is injectable for tests; the default reads the text layer first and
    falls back to a bounded vision transcription. One bad file never stops the scan.
    """
    needle = (query or "").strip().lower()
    if not needle:
        return []
    read = transcribe or (
        lambda p, **kw: _default_transcriber(p, model_path=model_path, **kw))

    results: list[dict] = []
    seen = 0
    for raw in paths:
        if cancel is not None and cancel.is_set():
            break
        if seen >= max_docs:
            break
        path = Path(raw)
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        seen += 1
        if progress:
            progress(seen, max_docs, f"searching {path.name}")
        try:
            text, source = read(path, quality=quality, max_pages=max_pages,
                                progress=None, cancel=cancel)
        except Exception:  # noqa: BLE001 - one unreadable file must not kill the scan
            continue
        lowered = (text or "").lower()
        if needle in lowered:
            idx = lowered.find(needle)
            snippet = text[max(0, idx - 60): idx + len(needle) + 60].replace("\n", " ")
            results.append({"path": str(path), "name": path.name,
                            "folder": str(path.parent), "match": "content",
                            "engine": source, "snippet": snippet.strip()})
            if on_result:
                on_result(results[-1])
    return results


# ------------------------------------------------------------------ record search

def search_records(rows: Iterable[dict], query: str) -> list[dict]:
    """Filter extraction-history rows by vendor / invoice number / file / notes."""
    needle = (query or "").strip().lower()
    if not needle:
        return list(rows)
    out = []
    for row in rows:
        haystack = " ".join(str(row.get(key, "")) for key in
                           ("vendor", "invoice_number", "file", "source",
                            "notes", "invoice_date")).lower()
        if needle in haystack:
            out.append(row)
    return out


def expand_search_root(root: str | Path) -> list[Path]:
    """Normalise a user-picked search root into the file list content search walks.

    Accepts a single file (searched alone), a folder (walked recursively up to the
    document cap), or a list already produced by :func:`search_filenames`.
    """
    root_path = Path(root)
    if root_path.is_file():
        return [root_path]
    if root_path.is_dir():
        docs = list(_iter_documents(root_path))
        return docs[:MAX_SEARCH_DOCS]
    return []
