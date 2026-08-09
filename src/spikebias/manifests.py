"""Canonical checksums, immutable run manifests, and append-only failure records."""

from __future__ import annotations

import csv
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any

GIT_EXECUTABLE_ENV = "SPIKEBIAS_GIT_EXECUTABLE"


def canonical_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def checksum_bytes(value: bytes) -> str:
    return sha256(value).hexdigest()


def checksum_file(path: str | Path) -> str:
    digest = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _trusted_git_candidates() -> tuple[Path, ...]:
    if os.name == "nt":
        roots = {
            Path(r"C:\Program Files"),
            Path(r"C:\Program Files (x86)"),
        }
        program_files = os.environ.get("PROGRAMFILES")
        if program_files:
            roots.add(Path(program_files))
        return tuple(
            candidate
            for root in sorted(roots, key=str)
            for candidate in (root / "Git" / "cmd" / "git.exe", root / "Git" / "bin" / "git.exe")
        )
    return (Path("/usr/bin/git"), Path("/usr/local/bin/git"))


def resolve_git_executable(executable: str | Path | None = None) -> Path:
    """Resolve Git without consulting PATH; explicit overrides must be absolute."""

    configured = executable if executable is not None else os.environ.get(GIT_EXECUTABLE_ENV)
    if configured is not None:
        candidate = Path(configured)
        if not candidate.is_absolute():
            raise ValueError(f"{GIT_EXECUTABLE_ENV} must name an absolute executable path")
        resolved = candidate.resolve(strict=True)
        if not resolved.is_file():
            raise FileNotFoundError(f"Git executable is not a file: {resolved}")
        return resolved
    for candidate in _trusted_git_candidates():
        if candidate.is_file():
            return candidate.resolve(strict=True)
    raise FileNotFoundError(
        f"Git was not found in a trusted system location; set {GIT_EXECUTABLE_ENV} "
        "to an explicit absolute path"
    )


def git_commit(
    cwd: str | Path | None = None,
    *,
    git_executable: str | Path | None = None,
) -> str:
    try:
        executable = resolve_git_executable(git_executable)
        return subprocess.run(
            [str(executable), "rev-parse", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError, ValueError):
        return "unavailable"


def git_is_dirty(
    cwd: str | Path | None = None,
    *,
    include_untracked: bool = False,
    git_executable: str | Path | None = None,
) -> bool | None:
    try:
        executable = resolve_git_executable(git_executable)
        untracked = "normal" if include_untracked else "no"
        output = subprocess.run(
            [str(executable), "status", "--porcelain", f"--untracked-files={untracked}"],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        ).stdout
        return bool(output.strip())
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


@dataclass(frozen=True)
class RunManifest:
    schema_version: int
    run_id: str
    run_kind: str
    status: str
    created_utc: str
    code_commit: str
    config_path: str
    config_sha256: str
    input_checksums: dict[str, str]
    seed: int
    environment: dict[str, str]
    environment_sha256: str
    git_dirty: bool | None
    trajectory_checksums: dict[str, str]
    artifact_checksums: dict[str, str]
    cell_ledger: tuple[dict[str, Any], ...]
    failures: tuple[dict[str, str], ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_manifest(
    *,
    run_id: str,
    run_kind: str,
    status: str,
    config_path: str | Path,
    seed: int,
    trajectory_checksums: dict[str, str],
    artifact_checksums: dict[str, str],
    cell_ledger: tuple[dict[str, Any], ...],
    input_paths: dict[str, str | Path] | None = None,
    failures: tuple[dict[str, str], ...] = (),
    repository: str | Path | None = None,
) -> RunManifest:
    config = Path(config_path)
    repository_path = Path(repository).resolve() if repository is not None else None
    try:
        portable_config_path = (
            config.resolve().relative_to(repository_path).as_posix()
            if repository_path is not None
            else config.as_posix()
        )
    except ValueError:
        portable_config_path = config.name
    inputs = {
        name: checksum_file(path)
        for name, path in sorted((input_paths or {"config": config}).items())
    }
    packages = {
        distribution: importlib.metadata.version(distribution)
        for distribution in ("matplotlib", "numpy", "pandas", "PyYAML", "scipy")
    }
    environment = {
        "python": sys.version.split()[0],
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        **{f"package_{key.lower()}": value for key, value in packages.items()},
    }
    environment_sha256 = checksum_bytes(canonical_json_bytes(environment))
    return RunManifest(
        schema_version=1,
        run_id=run_id,
        run_kind=run_kind,
        status=status,
        created_utc=datetime.now(UTC).isoformat(),
        code_commit=git_commit(repository),
        config_path=portable_config_path,
        config_sha256=checksum_file(config),
        input_checksums=inputs,
        seed=seed,
        environment=environment,
        environment_sha256=environment_sha256,
        git_dirty=git_is_dirty(repository),
        trajectory_checksums=dict(sorted(trajectory_checksums.items())),
        artifact_checksums=dict(sorted(artifact_checksums.items())),
        cell_ledger=cell_ledger,
        failures=failures,
    )


def write_immutable_json(path: str | Path, value: Any) -> str:
    """Create a canonical JSON artifact, refusing all overwrites."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = canonical_json_bytes(value)
    try:
        with destination.open("xb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
    except FileExistsError:
        raise FileExistsError(f"immutable artifact already exists: {destination}") from None
    return checksum_bytes(payload)


FAILURE_FIELDS = (
    "attempt_id",
    "run_id",
    "stage",
    "failure_class",
    "reason_code",
    "started_utc",
    "ended_utc",
    "retry_of",
    "resolution",
    "manifest_path",
)


def _csv_safe_cell(value: str) -> str:
    """Neutralize spreadsheet formulas while preserving the original text."""

    text = str(value)
    if text.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + text
    return text


def append_failure_record(path: str | Path, record: dict[str, str]) -> None:
    """Append one complete failure row, preserving every attempted run."""

    missing = set(FAILURE_FIELDS) - record.keys()
    if missing:
        raise ValueError(f"missing failure fields: {sorted(missing)}")
    unexpected = record.keys() - set(FAILURE_FIELDS)
    if unexpected:
        raise ValueError(f"unexpected failure fields: {sorted(unexpected)}")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    needs_header = not destination.exists() or destination.stat().st_size == 0
    safe_record = {field: _csv_safe_cell(record[field]) for field in FAILURE_FIELDS}
    with destination.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FAILURE_FIELDS, extrasaction="raise")
        if needs_header:
            writer.writeheader()
        writer.writerow(safe_record)

