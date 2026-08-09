"""Focused regressions for local CLI filesystem and process boundaries."""

from __future__ import annotations

import csv
import os
import subprocess
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import build_deterministic_directory_zip as deterministic_zip
from spikebias import manifests
from spikebias.path_safety import prepare_empty_output_directory, write_new_bytes
from validation import (
    edge_censor_sensitivity,
    endpoint_coverage_audit,
    numerical_boundary_sensitivity,
    reference_characterization,
)

PayloadWriter = Callable[[Path, dict[str, bytes]], None]


def _edge_writer(output_dir: Path, payloads: dict[str, bytes]) -> None:
    edge_censor_sensitivity._write_outputs(payloads, output_dir)


@pytest.mark.parametrize(
    "writer",
    [
        _edge_writer,
        endpoint_coverage_audit._write_payloads,
        reference_characterization._write_payloads,
        numerical_boundary_sensitivity._write_payloads,
    ],
)
def test_post_confirmatory_writers_refuse_existing_outputs(
    tmp_path: Path,
    writer: PayloadWriter,
) -> None:
    destination = tmp_path / writer.__module__.replace(".", "_")
    writer(destination, {"manifest.json": b"first\n"})
    assert (destination / "manifest.json").read_bytes() == b"first\n"

    with pytest.raises(FileExistsError, match="not empty"):
        writer(destination, {"manifest.json": b"replacement\n"})
    assert (destination / "manifest.json").read_bytes() == b"first\n"


def test_exclusive_output_write_closes_check_write_race(tmp_path: Path) -> None:
    destination = prepare_empty_output_directory(tmp_path / "output")
    artifact = destination / "manifest.json"
    artifact.write_bytes(b"attacker-created\n")

    with pytest.raises(FileExistsError, match="already exists"):
        write_new_bytes(artifact, b"replacement\n")
    assert artifact.read_bytes() == b"attacker-created\n"


def test_failure_ledger_neutralizes_every_formula_like_cell(tmp_path: Path) -> None:
    destination = tmp_path / "FAILURES.csv"
    record = {
        field: (" =SUM(1,1)" if index % 2 == 0 else "@external")
        for index, field in enumerate(manifests.FAILURE_FIELDS)
    }
    manifests.append_failure_record(destination, record)

    with destination.open(newline="", encoding="utf-8") as stream:
        row = next(csv.DictReader(stream))
    assert set(row) == set(manifests.FAILURE_FIELDS)
    assert all(value.startswith("'") for value in row.values())


@pytest.mark.skipif(os.name != "nt", reason="requires a Windows directory junction")
def test_deterministic_zip_rejects_windows_directory_junction(tmp_path: Path) -> None:
    source = tmp_path / "source"
    outside = tmp_path / "outside"
    source.mkdir()
    outside.mkdir()
    private_file = outside / "private.txt"
    private_file.write_text("must not enter archive\n", encoding="utf-8")
    junction = source / "linked"

    system_root = os.environ.get("SYSTEMROOT")
    if not system_root:
        pytest.skip("SystemRoot is unavailable")
    powershell = Path(system_root) / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe"
    environment = {
        **os.environ,
        "SPIKEBIAS_TEST_JUNCTION": str(junction),
        "SPIKEBIAS_TEST_TARGET": str(outside),
    }
    subprocess.run(
        [
            str(powershell),
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            "$null = New-Item -ItemType Junction "
            "-Path $env:SPIKEBIAS_TEST_JUNCTION -Target $env:SPIKEBIAS_TEST_TARGET",
        ],
        check=True,
        capture_output=True,
        text=True,
        env=environment,
    )
    try:
        assert junction.is_junction()
        with pytest.raises(deterministic_zip.DeterministicZipError, match="links are not allowed"):
            deterministic_zip._inventory(source)
    finally:
        junction.rmdir()
    assert private_file.read_text(encoding="utf-8") == "must not enter archive\n"


def test_git_provenance_does_not_execute_path_candidate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attacker_directory = tmp_path / "attacker-bin"
    attacker_directory.mkdir()
    (attacker_directory / ("git.exe" if manifests.os.name == "nt" else "git")).touch()
    monkeypatch.setenv("PATH", str(attacker_directory))
    monkeypatch.delenv(manifests.GIT_EXECUTABLE_ENV, raising=False)
    monkeypatch.setattr(manifests, "_trusted_git_candidates", lambda: ())

    invoked = False

    def unexpected_run(*args, **kwargs):
        nonlocal invoked
        invoked = True
        raise AssertionError("PATH-selected Git must not execute")

    monkeypatch.setattr(manifests.subprocess, "run", unexpected_run)
    assert manifests.git_commit(tmp_path) == "unavailable"
    assert manifests.git_is_dirty(tmp_path) is None
    assert invoked is False


def test_explicit_absolute_git_path_is_used(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    executable = (tmp_path / "trusted-git.exe").resolve()
    executable.touch()
    monkeypatch.setenv(manifests.GIT_EXECUTABLE_ENV, str(executable))
    commands: list[list[str]] = []

    def completed(command, **kwargs):
        commands.append(command)
        return SimpleNamespace(stdout="a" * 40 + "\n")

    monkeypatch.setattr(manifests.subprocess, "run", completed)
    assert manifests.git_commit(tmp_path) == "a" * 40
    assert commands == [[str(executable), "rev-parse", "HEAD"]]


def test_release_scripts_do_not_use_path_for_external_commands() -> None:
    repository = Path(__file__).parents[1]
    reproduction = (repository / "scripts" / "reproduce_release.ps1").read_text(
        encoding="utf-8"
    )
    manuscript = (repository / "manuscript" / "springer" / "build.ps1").read_text(
        encoding="utf-8"
    )

    assert "Get-Command uv" not in reproduction
    assert "@(git status" not in reproduction
    assert "& powershell.exe" not in reproduction
    assert "& $gitExecutable status" in reproduction
    assert "(Get-Process -Id $PID).Path" in reproduction
    assert "Get-Command tectonic" not in manuscript
    assert "Start-Process -FilePath $TectonicPath" in manuscript
    assert '"--untrusted"' in manuscript
