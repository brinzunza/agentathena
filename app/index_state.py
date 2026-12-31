"""
What each document was indexed with.

Chunk size, overlap, the splitter and the per-chunk summary line are fixed when a document is indexed. Change them
afterwards and the documents already in the index no longer match the settings; nothing breaks, but the developer
should know, and be able to rebuild. This file remembers, per document, how it was indexed (index.json, beside the
chat's chroma_db folder), so the difference can be shown and the rebuild offered.

A document indexed before this existed has no record: it was built with the app's original settings.
"""

import json
import math
import os
import threading
from typing import Dict, Iterable, List, Optional

PARAMS = ("chunk_size", "chunk_overlap", "chunk_splitter", "chunk_summary_line")
ORIGINAL = {"chunk_size": 1200, "chunk_overlap": 200, "chunk_splitter": "recursive", "chunk_summary_line": True}

_lock = threading.Lock()


def path_for(chroma_db_path: str) -> str:
    return os.path.join(os.path.dirname(chroma_db_path), "index.json")


def params_of(settings: Optional[dict]) -> dict:
    """The indexing settings out of a chat's settings."""
    settings = settings or {}
    return {key: settings.get(key, ORIGINAL[key]) for key in PARAMS}


def read(chroma_db_path: str) -> Dict[str, dict]:
    """file name -> how it was indexed. Empty when nothing was recorded or the file is unreadable."""
    try:
        with open(path_for(chroma_db_path), "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return {}
    files = data.get("files") if isinstance(data, dict) else None
    return {name: params for name, params in files.items() if isinstance(params, dict)} if isinstance(files, dict) else {}


def _write(chroma_db_path: str, files: Dict[str, dict]) -> None:
    # Only ever written under _lock, so one temporary name is enough
    path = path_for(chroma_db_path)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"files": files}, f)
    os.replace(tmp, path)


def record(chroma_db_path: str, file_names: Iterable[str], settings: Optional[dict]) -> None:
    """Note that these documents were just indexed with `settings`."""
    with _lock:
        files = read(chroma_db_path)
        for name in file_names:
            files[os.path.basename(name)] = params_of(settings)
        _write(chroma_db_path, files)


def forget(chroma_db_path: str, file_name: str) -> None:
    with _lock:
        files = read(chroma_db_path)
        if files.pop(os.path.basename(file_name), None) is not None:
            _write(chroma_db_path, files)


def clear(chroma_db_path: str) -> None:
    with _lock:
        try:
            os.remove(path_for(chroma_db_path))
        except FileNotFoundError:
            pass


def estimate(files_path: str, settings: Optional[dict], names: Optional[List[str]] = None) -> dict:
    """About how many chunks indexing these documents makes, and how many model calls that is (one per chunk with a summary line)."""
    params = params_of(settings)
    step = max(1, params["chunk_size"] - params["chunk_overlap"])
    chunks = 0
    try:
        listing = sorted(f for f in os.listdir(files_path) if f.endswith(".md"))
    except OSError:
        listing = []
    for name in listing:
        if names is not None and name not in names:
            continue
        try:
            length = os.path.getsize(os.path.join(files_path, name))      # bytes: close enough for a warning
        except OSError:
            continue
        chunks += max(1, math.ceil(max(0, length - params["chunk_overlap"]) / step))
    return {"chunks": chunks, "model_calls": chunks if params["chunk_summary_line"] else 0}


def status(chroma_db_path: str, files_path: str, settings: Optional[dict], indexed: List[str]) -> dict:
    """
    How the index compares with the settings. `indexed` is the names of the documents in it (without .md).
    `stale` lists those built with different chunking than the settings now ask for, with what differs.
    """
    wanted = params_of(settings)
    recorded = read(chroma_db_path)
    built, stale = [], []
    for name in indexed:
        params = {**ORIGINAL, **recorded.get(f"{name}.md", {})}
        built.append({"name": name, **{key: params[key] for key in PARAMS}, "recorded": f"{name}.md" in recorded})
        differs = [key for key in PARAMS if params[key] != wanted[key]]
        if differs:
            stale.append({"name": name, "differs": differs})
    names = [f"{item['name']}.md" for item in stale]
    return {"wanted": wanted, "built": built, "stale": stale, "estimate": estimate(files_path, settings, names)}
