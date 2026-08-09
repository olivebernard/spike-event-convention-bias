"""Filesystem boundary checks for selected inputs and immutable outputs."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any


def resolve_inside(root: Path, relative: Any, label: str) -> Path:
    """Resolve a manifest path while rejecting absolute paths and root escape."""

    if not isinstance(relative, str) or not relative:
        raise ValueError(f"{label} must be a non-empty relative path")
    relative_path = Path(relative)
    if relative_path.is_absolute():
        raise ValueError(f"{label} must be relative")
    resolved_root = root.resolve()
    candidate = (resolved_root / relative_path).resolve()
    try:
        candidate.relative_to(resolved_root)
    except ValueError as exc:
        raise ValueError(f"{label} escapes its declared root") from exc
    return candidate


def prepare_empty_output_directory(path: Path) -> Path:
    """Create an output directory or require an existing directory to be empty."""

    destination = path.resolve()
    if destination.exists():
        if not destination.is_dir():
            raise FileExistsError(f"output destination is not a directory: {destination}")
        if any(destination.iterdir()):
            raise FileExistsError(f"output directory is not empty: {destination}")
    else:
        destination.mkdir(parents=True, exist_ok=False)
    return destination


def write_new_bytes(path: Path, payload: bytes) -> None:
    """Write one output atomically with respect to pre-existing destinations."""

    destination = path.resolve()
    try:
        with destination.open("xb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
    except FileExistsError:
        raise FileExistsError(f"output artifact already exists: {destination}") from None
