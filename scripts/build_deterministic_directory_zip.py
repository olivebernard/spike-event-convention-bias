"""Build and verify a deterministic ZIP from one explicitly staged directory."""

from __future__ import annotations

import argparse
import hashlib
import os
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

ZIP_TIMESTAMP = (2026, 7, 28, 0, 0, 0)
ZIP_MODE = 0o100644


class DeterministicZipError(RuntimeError):
    """Raised when staged input or archive verification fails."""


def _is_link_like(path: Path) -> bool:
    """Reject links and Windows reparse points before reading staged content."""

    try:
        metadata = path.lstat()
    except OSError as exc:
        raise DeterministicZipError(f"cannot inspect staged path: {path}") from exc
    windows_reparse_point = bool(getattr(metadata, "st_file_attributes", 0) & 0x0400)
    return path.is_symlink() or path.is_junction() or windows_reparse_point


def _zip_info(name: str) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo(name, date_time=ZIP_TIMESTAMP)
    info.compress_type = zipfile.ZIP_STORED
    info.create_system = 3
    info.create_version = 20
    info.extract_version = 20
    info.external_attr = ZIP_MODE << 16
    info.flag_bits = 0x800
    return info


def _inventory(source: Path) -> list[tuple[str, bytes]]:
    if not source.is_dir():
        raise DeterministicZipError(f"source directory does not exist: {source}")
    source = source.resolve(strict=True)
    files: list[tuple[str, bytes]] = []
    for path in source.rglob("*"):
        if _is_link_like(path):
            raise DeterministicZipError(f"links are not allowed: {path}")
        try:
            resolved = path.resolve(strict=True)
            resolved.relative_to(source)
        except (OSError, ValueError) as exc:
            raise DeterministicZipError(f"staged path escapes source directory: {path}") from exc
        if not resolved.is_file():
            continue
        relative = PurePosixPath(path.relative_to(source).as_posix()).as_posix()
        if not relative or relative.startswith("../"):
            raise DeterministicZipError(f"unsafe staged path: {relative!r}")
        files.append((relative, resolved.read_bytes()))
    if not files:
        raise DeterministicZipError("staged directory contains no files")
    return sorted(files, key=lambda item: item[0].encode("utf-8"))


def build(source: Path, output: Path) -> str:
    if _is_link_like(source):
        raise DeterministicZipError(f"links are not allowed: {source}")
    source = source.resolve(strict=True)
    output = output.resolve(strict=False)
    inventory = _inventory(source)
    output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=output.parent, prefix=f".{output.name}.", suffix=".tmp"
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        with zipfile.ZipFile(
            temporary, "w", compression=zipfile.ZIP_STORED, strict_timestamps=True
        ) as archive:
            for name, data in inventory:
                archive.writestr(_zip_info(name), data)
        with zipfile.ZipFile(temporary, "r") as archive:
            infos = archive.infolist()
            if archive.testzip() is not None:
                raise DeterministicZipError("ZIP CRC verification failed")
            if [info.filename for info in infos] != [name for name, _ in inventory]:
                raise DeterministicZipError("ZIP member order or inventory differs")
            for info, (_, expected) in zip(infos, inventory, strict=True):
                if (
                    info.compress_type != zipfile.ZIP_STORED
                    or info.date_time != ZIP_TIMESTAMP
                    or info.external_attr >> 16 != ZIP_MODE
                    or archive.read(info) != expected
                ):
                    raise DeterministicZipError(f"ZIP verification failed: {info.filename}")
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return hashlib.sha256(output.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    digest = build(args.source_dir, args.output)
    print(f"{digest}  {args.output.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
