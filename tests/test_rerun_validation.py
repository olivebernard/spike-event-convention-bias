"""Tests for the governed confirmatory rerun gate."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest
import yaml

from spikebias.cli import main
from spikebias.manifests import (
    canonical_json_bytes,
    checksum_bytes,
    checksum_file,
    write_immutable_json,
)
from spikebias.rerun import (
    read_rerun_report,
    select_stratified_cells,
    validate_confirmatory_rerun,
)


def _make_repository(tmp_path: Path, cell_ids: list[str], tolerance: float = 0.001) -> Path:
    repository = tmp_path / "repository"
    configs = repository / "configs"
    configs.mkdir(parents=True)
    config = {
        "schema_version": 1,
        "run_kind": "confirmatory",
        "master_seed": 13014,
        "detector_tolerances": {cell_id: tolerance for cell_id in cell_ids},
    }
    (configs / "confirmatory.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )
    for name in (
        "analytic_controls.yaml",
        "conventions.yaml",
        "event_metadata.schema.json",
        "models.yaml",
    ):
        (configs / name).write_text(f"{name}\n", encoding="utf-8")
    (repository / "uv.lock").write_text("lock\n", encoding="utf-8")
    return repository


def _input_checksums(repository: Path) -> dict[str, str]:
    configs = repository / "configs"
    return {
        "analytic_controls_config": checksum_file(configs / "analytic_controls.yaml"),
        "conventions_config": checksum_file(configs / "conventions.yaml"),
        "environment_lock": checksum_file(repository / "uv.lock"),
        "event_metadata_schema": checksum_file(configs / "event_metadata.schema.json"),
        "models_config": checksum_file(configs / "models.yaml"),
        "run_config": checksum_file(configs / "confirmatory.yaml"),
    }


def _artifact(cell_id: str, shift: float = 0.0) -> dict:
    return {
        "schema_version": 2,
        "cell_id": cell_id,
        "conventions": {
            "vth_mid_root": {
                "events": [
                    {"time": 1.0 + shift, "sample_index": 10},
                    {"time": 2.0 + shift, "sample_index": 20},
                ],
                "suppressed": [],
            }
        },
    }


def _write_manifest(
    repository: Path,
    directory: Path,
    cell_ids: list[str],
    *,
    run_id: str,
    shifts: dict[str, float] | None = None,
    environment: dict[str, str] | None = None,
) -> Path:
    directory.mkdir(parents=True)
    artifact_checksums: dict[str, str] = {}
    ledger: list[dict] = []
    for ordinal, cell_id in enumerate(cell_ids, start=1):
        filename = cell_id.replace(":", "__") + ".json"
        digest = write_immutable_json(
            directory / filename,
            _artifact(cell_id, (shifts or {}).get(cell_id, 0.0)),
        )
        artifact_checksums[filename] = digest
        ledger.append(
            {
                "cell_id": cell_id,
                "attempt_id": f"{run_id}:{ordinal:03d}",
                "status": "complete",
                "started_utc": "2026-07-29T00:00:00+00:00",
                "ended_utc": "2026-07-29T00:00:01+00:00",
                "artifact_path": filename,
                "artifact_sha256": digest,
                "failure_class": None,
                "reason_code": None,
                "retry_of": None,
            }
        )
    environment = environment or {"python": "3.12.10", "platform": "test"}
    config = repository / "configs" / "confirmatory.yaml"
    manifest = {
        "schema_version": 1,
        "run_id": run_id,
        "run_kind": "confirmatory",
        "status": "complete",
        "created_utc": "2026-07-29T00:00:02+00:00",
        "code_commit": "a" * 40,
        "config_path": "configs/confirmatory.yaml",
        "config_sha256": checksum_file(config),
        "input_checksums": _input_checksums(repository),
        "seed": 13014,
        "environment": environment,
        "environment_sha256": checksum_bytes(canonical_json_bytes(environment)),
        "git_dirty": False,
        "trajectory_checksums": {cell_id: "b" * 64 for cell_id in cell_ids},
        "artifact_checksums": artifact_checksums,
        "cell_ledger": ledger,
        "failures": [],
    }
    path = directory / "manifest.json"
    write_immutable_json(path, manifest)
    return path


def test_selection_is_seeded_stratified_and_all_in_scope_when_small() -> None:
    small = [f"model_{index % 3}:regime_{index}" for index in range(12)]
    assert select_stratified_cells(small) == tuple(sorted(small))

    large = [f"model_{index % 4}:regime_{index}" for index in range(40)]
    first = select_stratified_cells(large)
    second = select_stratified_cells(list(reversed(large)))
    assert first == second
    assert len(first) == 20
    assert {cell.split(":", 1)[0] for cell in first} == {
        "model_0",
        "model_1",
        "model_2",
        "model_3",
    }
    assert first != select_stratified_cells(large, seed=13016)


def test_exact_compare_passes_and_report_refuses_overwrite(tmp_path: Path) -> None:
    cells = [f"model_{index}:regime" for index in range(3)]
    repository = _make_repository(tmp_path, cells)
    baseline = _write_manifest(repository, tmp_path / "baseline", cells, run_id="baseline")
    candidate = _write_manifest(repository, tmp_path / "candidate", cells, run_id="candidate")
    report_path = tmp_path / "report.json"

    result_path = validate_confirmatory_rerun(
        baseline,
        candidate_manifest_path=candidate,
        repository=repository,
        report_path=report_path,
        failure_ledger=tmp_path / "failures.csv",
    )
    report = read_rerun_report(result_path)
    assert report["gate"]["passed"]
    assert report["selection"]["seed"] == 13015
    assert report["selection"]["selected_cells"] == sorted(cells)
    assert report["exact_agreement"] == {
        "numerator": 3,
        "denominator": 3,
        "fraction": 1.0,
    }
    assert report["accepted_agreement"]["passed"]
    assert not (tmp_path / "failures.csv").exists()
    with pytest.raises(FileExistsError):
        validate_confirmatory_rerun(
            baseline,
            candidate_manifest_path=candidate,
            repository=repository,
            report_path=report_path,
            failure_ledger=tmp_path / "failures.csv",
        )


def test_nineteen_of_twenty_exact_with_bounded_event_fallback_passes(
    tmp_path: Path,
) -> None:
    cells = [f"model_{index % 4}:regime_{index}" for index in range(20)]
    repository = _make_repository(tmp_path, cells, tolerance=0.001)
    baseline = _write_manifest(repository, tmp_path / "baseline", cells, run_id="baseline")
    candidate = _write_manifest(
        repository,
        tmp_path / "candidate",
        cells,
        run_id="candidate",
        shifts={cells[0]: 0.0005},
    )

    report_path = validate_confirmatory_rerun(
        baseline,
        candidate_manifest_path=candidate,
        repository=repository,
        report_path=tmp_path / "report.json",
        failure_ledger=tmp_path / "failures.csv",
    )
    report = read_rerun_report(report_path)
    assert report["exact_agreement"]["numerator"] == 19
    assert report["exact_agreement"]["denominator"] == 20
    assert report["accepted_agreement"]["numerator"] == 20
    assert report["accepted_agreement"]["passed"]
    assert report["event_time_fallback"] == {
        "required_cells": 1,
        "passed_cells": 1,
        "all_required_passed": True,
    }
    assert report["gate"]["passed"]


def test_out_of_tolerance_rerun_fails_and_appends_complete_retry_record(
    tmp_path: Path,
) -> None:
    cells = [f"model_{index % 4}:regime_{index}" for index in range(20)]
    repository = _make_repository(tmp_path, cells, tolerance=0.001)
    baseline = _write_manifest(repository, tmp_path / "baseline", cells, run_id="baseline")
    candidate = _write_manifest(
        repository,
        tmp_path / "candidate",
        cells,
        run_id="candidate",
        shifts={cells[0]: 0.01, cells[1]: 0.01},
    )
    failure_ledger = tmp_path / "failures.csv"
    report_path = validate_confirmatory_rerun(
        baseline,
        candidate_manifest_path=candidate,
        repository=repository,
        report_path=tmp_path / "report.json",
        failure_ledger=failure_ledger,
        retry_of="failed-attempt-007",
    )

    report = read_rerun_report(report_path)
    assert report["exact_agreement"]["fraction"] == 0.9
    assert not report["accepted_agreement"]["passed"]
    assert not report["event_time_fallback"]["all_required_passed"]
    assert not report["gate"]["passed"]
    assert report["gate"]["reason_codes"] == ["AGREEMENT_BELOW_95_PERCENT"]
    with failure_ledger.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1
    assert set(rows[0]) == {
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
    }
    assert rows[0]["retry_of"] == "failed-attempt-007"
    assert rows[0]["failure_class"] == "REFERENCE_DISAGREEMENT"


def test_numeric_tolerance_is_the_declared_alternative_to_bitwise_agreement(
    tmp_path: Path,
) -> None:
    cells = [f"model_{index % 4}:regime_{index}" for index in range(20)]
    repository = _make_repository(tmp_path, cells, tolerance=0.001)
    baseline = _write_manifest(repository, tmp_path / "baseline", cells, run_id="baseline")
    candidate = _write_manifest(
        repository,
        tmp_path / "candidate",
        cells,
        run_id="candidate",
        shifts={cells[0]: 0.0005, cells[1]: 0.0005},
    )
    report_path = validate_confirmatory_rerun(
        baseline,
        candidate_manifest_path=candidate,
        repository=repository,
        report_path=tmp_path / "report.json",
        failure_ledger=tmp_path / "failures.csv",
    )
    report = read_rerun_report(report_path)
    assert report["exact_agreement"]["numerator"] == 18
    assert report["accepted_agreement"]["numerator"] == 20
    assert report["event_time_fallback"]["all_required_passed"]
    assert report["gate"]["passed"]
    assert report["gate"]["reason_codes"] == []


def test_execution_mode_uses_a_new_manifest_and_marks_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cells = ["model:regime"]
    repository = _make_repository(tmp_path, cells)
    baseline = _write_manifest(repository, tmp_path / "baseline", cells, run_id="baseline")
    candidate = _write_manifest(repository, tmp_path / "candidate", cells, run_id="candidate")
    calls: list[tuple[Path, Path]] = []

    def fake_run(config_path: Path, *, output_root: Path) -> Path:
        calls.append((config_path, output_root))
        return candidate

    monkeypatch.setattr("spikebias.rerun.git_commit", lambda repository_path: "a" * 40)
    monkeypatch.setattr("spikebias.rerun.git_is_dirty", lambda repository_path: False)
    monkeypatch.setattr("spikebias.rerun.run_bounded", fake_run)
    report_path = validate_confirmatory_rerun(
        baseline,
        repository=repository,
        output_root=tmp_path / "new-runs",
        report_path=tmp_path / "report.json",
        failure_ledger=tmp_path / "failures.csv",
    )
    report = read_rerun_report(report_path)
    assert calls == [
        (
            repository / "configs" / "confirmatory.yaml",
            tmp_path / "new-runs",
        )
    ]
    assert report["candidate_was_executed"]
    assert report["gate"]["passed"]


def test_missing_candidate_artifact_is_reported_as_provenance_failure(
    tmp_path: Path,
) -> None:
    cells = ["model:regime"]
    repository = _make_repository(tmp_path, cells)
    baseline = _write_manifest(repository, tmp_path / "baseline", cells, run_id="baseline")
    candidate = _write_manifest(repository, tmp_path / "candidate", cells, run_id="candidate")
    (candidate.parent / "model__regime.json").unlink()
    failure_ledger = tmp_path / "failures.csv"

    report_path = validate_confirmatory_rerun(
        baseline,
        candidate_manifest_path=candidate,
        repository=repository,
        report_path=tmp_path / "report.json",
        failure_ledger=failure_ledger,
    )
    report = read_rerun_report(report_path)
    assert not report["provenance"]["passed"]
    assert not report["gate"]["passed"]
    failed_check = next(
        row
        for row in report["provenance"]["checks"]
        if row["name"] == "candidate_artifact_integrity"
    )
    assert not failed_check["passed"]
    with failure_ledger.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert rows[-1]["failure_class"] == "IMPLEMENTATION_FAILURE"


def test_candidate_run_id_cannot_escape_the_default_report_directory(
    tmp_path: Path,
) -> None:
    cells = ["model:regime"]
    repository = _make_repository(tmp_path, cells)
    baseline = _write_manifest(repository, tmp_path / "baseline", cells, run_id="baseline")
    candidate = _write_manifest(
        repository,
        tmp_path / "candidate",
        cells,
        run_id="../../outside",
    )

    with pytest.raises(ValueError, match="candidate run_id"):
        validate_confirmatory_rerun(
            baseline,
            candidate_manifest_path=candidate,
            repository=repository,
            output_root=tmp_path / "reports",
            failure_ledger=tmp_path / "failures.csv",
        )
    assert not (tmp_path / "outside.json").exists()


def test_candidate_failure_fields_are_safe_for_spreadsheet_import(
    tmp_path: Path,
) -> None:
    cells = ["model:regime"]
    repository = _make_repository(tmp_path, cells)
    baseline = _write_manifest(repository, tmp_path / "baseline", cells, run_id="baseline")
    candidate = _write_manifest(repository, tmp_path / "candidate", cells, run_id="candidate")
    manifest = read_rerun_report(candidate)
    manifest["cell_ledger"][0].update(
        {
            "status": "failed",
            "failure_class": "=DANGEROUS()",
            "reason_code": "+FORMULA",
        }
    )
    candidate.unlink()
    write_immutable_json(candidate, manifest)
    failure_ledger = tmp_path / "failures.csv"

    validate_confirmatory_rerun(
        baseline,
        candidate_manifest_path=candidate,
        repository=repository,
        report_path=tmp_path / "report.json",
        failure_ledger=failure_ledger,
    )
    with failure_ledger.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert rows[0]["failure_class"] == "'=DANGEROUS()"
    assert rows[0]["reason_code"] == "'+FORMULA"


def test_cli_compare_mode_returns_the_gate_status(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cells = ["model:regime"]
    repository = _make_repository(tmp_path, cells)
    baseline = _write_manifest(repository, tmp_path / "baseline", cells, run_id="baseline")
    candidate = _write_manifest(repository, tmp_path / "candidate", cells, run_id="candidate")
    report = tmp_path / "report.json"

    status = main(
        [
            "validate-rerun",
            "--baseline-manifest",
            str(baseline),
            "--candidate-manifest",
            str(candidate),
            "--repository",
            str(repository),
            "--report",
            str(report),
            "--failure-ledger",
            str(tmp_path / "failures.csv"),
        ]
    )
    assert status == 0
    assert Path(capsys.readouterr().out.strip()) == report
