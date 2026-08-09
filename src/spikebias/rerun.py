"""Governed, immutable validation of a confirmatory rerun."""

from __future__ import annotations

import json
import math
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from .manifests import (
    append_failure_record,
    canonical_json_bytes,
    checksum_bytes,
    checksum_file,
    git_commit,
    git_is_dirty,
    write_immutable_json,
)
from .runner import run_bounded

RERUN_SEED = 13015
RERUN_SAMPLE_LIMIT = 20
EXACT_AGREEMENT_THRESHOLD = 0.95
_RUN_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\Z")


def _validated_run_id(value: Any) -> str:
    if not isinstance(value, str) or _RUN_ID_PATTERN.fullmatch(value) is None:
        raise ValueError(
            "candidate run_id must contain only letters, digits, dots, underscores, "
            "or hyphens and be at most 128 characters"
        )
    return value


def _csv_safe_external(value: Any) -> str:
    """Neutralize spreadsheet formulas in manifest-controlled ledger fields."""

    text = str(value)
    if text.lstrip().startswith(("=", "+", "-", "@", "\t", "\r")):
        return "'" + text
    return text


def select_stratified_cells(
    cell_ids: list[str] | tuple[str, ...],
    *,
    seed: int = RERUN_SEED,
    limit: int = RERUN_SAMPLE_LIMIT,
) -> tuple[str, ...]:
    """Select a deterministic model-stratified cell sample.

    Every model stratum is represented when the number of strata permits it.
    Remaining seats are sampled without replacement from the remaining cells.
    """

    if limit <= 0:
        raise ValueError("sample limit must be positive")
    cells = sorted(set(cell_ids))
    if len(cells) != len(cell_ids):
        raise ValueError("eligible cell identifiers must be unique")
    if len(cells) <= limit:
        return tuple(cells)

    strata: dict[str, list[str]] = {}
    for cell_id in cells:
        model, separator, _ = cell_id.partition(":")
        if not separator or not model:
            raise ValueError(f"cell identifier lacks a model stratum: {cell_id!r}")
        strata.setdefault(model, []).append(cell_id)

    def rank(value: str) -> str:
        return checksum_bytes(f"{seed}\0{value}".encode())

    ranked = {
        model: sorted(values, key=rank) for model, values in sorted(strata.items())
    }
    models = sorted(ranked, key=lambda model: rank(f"stratum:{model}"))
    if len(models) > limit:
        selected = [ranked[model][0] for model in models[:limit]]
        return tuple(sorted(selected))

    selected = [ranked[model][0] for model in models]
    remainder = sorted(
        (cell for model in models for cell in ranked[model][1:]),
        key=rank,
    )
    selected.extend(remainder[: limit - len(selected)])
    return tuple(sorted(selected))


def _portable_path(path: Path, repository: Path) -> str:
    try:
        return path.resolve().relative_to(repository.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def _load_canonical_json(path: Path) -> tuple[dict[str, Any], str, bool]:
    raw = path.read_bytes()
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return value, checksum_bytes(raw), raw == canonical_json_bytes(value)


def _ledger_by_cell(manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
    rows = manifest.get("cell_ledger")
    if not isinstance(rows, list):
        raise ValueError("manifest cell_ledger must be a list")
    indexed: dict[str, dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("cell_id"), str):
            raise ValueError("each manifest cell ledger row requires a string cell_id")
        cell_id = row["cell_id"]
        if cell_id in indexed:
            raise ValueError(f"duplicate manifest cell_id: {cell_id}")
        indexed[cell_id] = row
    return indexed


def _safe_artifact_path(manifest_path: Path, relative: str) -> Path:
    if Path(relative).is_absolute():
        raise ValueError(f"artifact path is not portable: {relative}")
    run_directory = manifest_path.resolve().parent
    artifact = (run_directory / relative).resolve()
    if not artifact.is_relative_to(run_directory):
        raise ValueError(f"artifact path escapes its run directory: {relative}")
    return artifact


def _verify_artifacts(
    manifest_path: Path,
    manifest: dict[str, Any],
) -> tuple[dict[str, Path], list[str]]:
    declared = manifest.get("artifact_checksums")
    errors: list[str] = []
    paths: dict[str, Path] = {}
    if not isinstance(declared, dict):
        return paths, ["artifact_checksums is not a mapping"]
    for relative, expected in sorted(declared.items()):
        try:
            if not isinstance(relative, str) or not isinstance(expected, str):
                raise ValueError("artifact checksum entries must map strings to strings")
            artifact = _safe_artifact_path(manifest_path, relative)
            if not artifact.is_file():
                raise FileNotFoundError(f"missing artifact: {relative}")
            actual = checksum_file(artifact)
            if actual != expected:
                raise ValueError(
                    f"artifact checksum mismatch: {relative} expected={expected} actual={actual}"
                )
            _, _, canonical = _load_canonical_json(artifact)
            if not canonical:
                raise ValueError(f"artifact is not canonical JSON: {relative}")
            paths[relative] = artifact
        except (OSError, TypeError, ValueError) as error:
            errors.append(str(error))

    try:
        ledger = _ledger_by_cell(manifest)
    except ValueError as error:
        errors.append(str(error))
        return paths, errors
    for cell_id, row in ledger.items():
        if row.get("status") != "complete":
            continue
        relative = row.get("artifact_path")
        digest = row.get("artifact_sha256")
        if not isinstance(relative, str) or relative not in declared:
            errors.append(f"complete cell {cell_id} lacks a declared artifact")
        elif digest != declared[relative]:
            errors.append(f"complete cell {cell_id} ledger checksum disagrees with manifest")
    return paths, errors


def _input_paths(repository: Path, config_path: Path) -> dict[str, Path]:
    return {
        "analytic_controls_config": config_path.parent / "analytic_controls.yaml",
        "conventions_config": config_path.parent / "conventions.yaml",
        "environment_lock": repository / "uv.lock",
        "event_metadata_schema": config_path.parent / "event_metadata.schema.json",
        "models_config": config_path.parent / "models.yaml",
        "run_config": config_path,
    }


def _provenance_checks(
    *,
    baseline_manifest_path: Path,
    candidate_manifest_path: Path,
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    baseline_is_canonical: bool,
    candidate_is_canonical: bool,
    repository: Path,
    config_path: Path,
    baseline_integrity_errors: list[str],
    candidate_integrity_errors: list[str],
    config: dict[str, Any],
) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []

    def check(name: str, passed: bool, expected: Any, observed: Any) -> None:
        checks.append(
            {
                "name": name,
                "passed": bool(passed),
                "expected": expected,
                "observed": observed,
            }
        )

    check("baseline_manifest_canonical", baseline_is_canonical, True, baseline_is_canonical)
    check("candidate_manifest_canonical", candidate_is_canonical, True, candidate_is_canonical)
    check(
        "run_kind",
        baseline.get("run_kind") == candidate.get("run_kind") == "confirmatory",
        "confirmatory",
        [baseline.get("run_kind"), candidate.get("run_kind")],
    )
    check(
        "run_status",
        baseline.get("status") == candidate.get("status") == "complete",
        "complete",
        [baseline.get("status"), candidate.get("status")],
    )
    check(
        "code_commit",
        baseline.get("code_commit") == candidate.get("code_commit")
        and isinstance(baseline.get("code_commit"), str)
        and re.fullmatch(r"[0-9a-f]{40,64}", baseline["code_commit"]) is not None,
        baseline.get("code_commit"),
        candidate.get("code_commit"),
    )
    check(
        "clean_worktree",
        baseline.get("git_dirty") is False and candidate.get("git_dirty") is False,
        [False, False],
        [baseline.get("git_dirty"), candidate.get("git_dirty")],
    )
    check(
        "config_path",
        baseline.get("config_path") == candidate.get("config_path"),
        baseline.get("config_path"),
        candidate.get("config_path"),
    )
    check(
        "config_sha256",
        baseline.get("config_sha256") == candidate.get("config_sha256"),
        baseline.get("config_sha256"),
        candidate.get("config_sha256"),
    )
    actual_config_checksum = checksum_file(config_path)
    check(
        "config_file_integrity",
        baseline.get("config_sha256")
        == candidate.get("config_sha256")
        == actual_config_checksum,
        baseline.get("config_sha256"),
        actual_config_checksum,
    )
    check(
        "master_seed",
        baseline.get("seed") == candidate.get("seed") == config.get("master_seed"),
        config.get("master_seed"),
        [baseline.get("seed"), candidate.get("seed")],
    )
    check(
        "input_checksum_map",
        baseline.get("input_checksums") == candidate.get("input_checksums"),
        baseline.get("input_checksums"),
        candidate.get("input_checksums"),
    )
    expected_inputs = _input_paths(repository, config_path)
    declared_inputs = baseline.get("input_checksums")
    actual_inputs: dict[str, str] = {}
    input_error: str | None = None
    try:
        if not isinstance(declared_inputs, dict):
            raise ValueError("input_checksums is not a mapping")
        if set(declared_inputs) != set(expected_inputs):
            raise ValueError(
                f"input names differ: declared={sorted(declared_inputs)} "
                f"expected={sorted(expected_inputs)}"
            )
        actual_inputs = {
            name: checksum_file(path) for name, path in sorted(expected_inputs.items())
        }
    except (OSError, ValueError) as error:
        input_error = str(error)
    check(
        "input_file_integrity",
        input_error is None and declared_inputs == actual_inputs,
        declared_inputs,
        actual_inputs if input_error is None else input_error,
    )

    baseline_environment = baseline.get("environment")
    candidate_environment = candidate.get("environment")
    baseline_environment_hash = (
        checksum_bytes(canonical_json_bytes(baseline_environment))
        if isinstance(baseline_environment, dict)
        else None
    )
    candidate_environment_hash = (
        checksum_bytes(canonical_json_bytes(candidate_environment))
        if isinstance(candidate_environment, dict)
        else None
    )
    check(
        "environment_hash_self_consistent",
        baseline.get("environment_sha256") == baseline_environment_hash
        and candidate.get("environment_sha256") == candidate_environment_hash,
        [baseline_environment_hash, candidate_environment_hash],
        [
            baseline.get("environment_sha256"),
            candidate.get("environment_sha256"),
        ],
    )
    check(
        "environment",
        baseline.get("environment_sha256") == candidate.get("environment_sha256")
        and baseline_environment == candidate_environment,
        baseline.get("environment_sha256"),
        candidate.get("environment_sha256"),
    )
    check(
        "trajectory_checksums",
        baseline.get("trajectory_checksums") == candidate.get("trajectory_checksums"),
        baseline.get("trajectory_checksums"),
        candidate.get("trajectory_checksums"),
    )
    check(
        "baseline_artifact_integrity",
        not baseline_integrity_errors,
        [],
        baseline_integrity_errors,
    )
    check(
        "candidate_artifact_integrity",
        not candidate_integrity_errors,
        [],
        candidate_integrity_errors,
    )
    check(
        "distinct_manifests",
        baseline_manifest_path.resolve() != candidate_manifest_path.resolve(),
        "different immutable manifest paths",
        [
            baseline_manifest_path.resolve().as_posix(),
            candidate_manifest_path.resolve().as_posix(),
        ],
    )
    check(
        "distinct_run_ids",
        isinstance(baseline.get("run_id"), str)
        and isinstance(candidate.get("run_id"), str)
        and baseline["run_id"] != candidate["run_id"],
        "different run identifiers",
        [baseline.get("run_id"), candidate.get("run_id")],
    )
    return checks


def _pointer(parts: tuple[str, ...]) -> str:
    return "/" + "/".join(part.replace("~", "~0").replace("/", "~1") for part in parts)


def _event_time_vectors(
    value: Any,
    *,
    path: tuple[str, ...] = (),
    within_event_sets: bool = False,
) -> dict[str, tuple[float, ...]]:
    vectors: dict[str, tuple[float, ...]] = {}
    if isinstance(value, dict):
        for key, item in value.items():
            item_path = (*path, str(key))
            if (
                key in {"events", "suppressed"}
                and isinstance(item, list)
                and all(
                    isinstance(row, dict)
                    and isinstance(row.get("time"), (int, float))
                    and not isinstance(row.get("time"), bool)
                    for row in item
                )
            ):
                vectors[_pointer(item_path)] = tuple(float(row["time"]) for row in item)
                continue
            vectors.update(
                _event_time_vectors(
                    item,
                    path=item_path,
                    within_event_sets=within_event_sets or key == "event_sets",
                )
            )
    elif (
        isinstance(value, list)
        and within_event_sets
        and all(isinstance(item, (int, float)) and not isinstance(item, bool) for item in value)
    ):
        vectors[_pointer(path)] = tuple(float(item) for item in value)
    return vectors


def _compare_event_times(
    baseline_artifact: dict[str, Any],
    candidate_artifact: dict[str, Any],
    tolerance: float | None,
) -> dict[str, Any]:
    baseline_vectors = _event_time_vectors(baseline_artifact)
    candidate_vectors = _event_time_vectors(candidate_artifact)
    shared_paths = sorted(set(baseline_vectors) & set(candidate_vectors))
    same_paths = set(baseline_vectors) == set(candidate_vectors)
    same_lengths = same_paths and all(
        len(baseline_vectors[path]) == len(candidate_vectors[path]) for path in shared_paths
    )
    differences = [
        abs(left - right)
        for path in shared_paths
        if len(baseline_vectors[path]) == len(candidate_vectors[path])
        for left, right in zip(baseline_vectors[path], candidate_vectors[path], strict=True)
    ]
    available = bool(baseline_vectors) and tolerance is not None
    maximum = max(differences, default=0.0) if same_lengths else None
    passed = bool(
        available
        and same_lengths
        and maximum is not None
        and maximum <= float(tolerance)
    )
    return {
        "available": available,
        "declared_tolerance": tolerance,
        "vector_count": len(baseline_vectors),
        "event_time_count": sum(len(values) for values in baseline_vectors.values()),
        "paths_match": same_paths,
        "lengths_match": same_lengths,
        "maximum_absolute_difference": maximum,
        "passed": passed,
    }


def _read_cell_artifact(
    manifest_path: Path,
    row: dict[str, Any],
) -> tuple[dict[str, Any], str]:
    relative = row.get("artifact_path")
    if not isinstance(relative, str):
        raise ValueError(f"complete cell lacks artifact_path: {row.get('cell_id')}")
    artifact = _safe_artifact_path(manifest_path, relative)
    value, digest, canonical = _load_canonical_json(artifact)
    if not canonical:
        raise ValueError(f"cell artifact is not canonical JSON: {relative}")
    return value, digest


def _append_failed_candidate_cells(
    *,
    failure_ledger: Path,
    baseline_ledger: dict[str, dict[str, Any]],
    candidate_manifest_path: Path,
    candidate: dict[str, Any],
    repository: Path,
) -> int:
    appended = 0
    for row in _ledger_by_cell(candidate).values():
        if row.get("status") != "failed":
            continue
        baseline_attempt = baseline_ledger.get(row["cell_id"], {}).get("attempt_id", "")
        append_failure_record(
            failure_ledger,
            {
                "attempt_id": _csv_safe_external(row.get("attempt_id", "")),
                "run_id": _csv_safe_external(candidate.get("run_id", "")),
                "stage": "confirmatory_rerun_execution",
                "failure_class": _csv_safe_external(
                    row.get("failure_class", "IMPLEMENTATION_FAILURE")
                ),
                "reason_code": _csv_safe_external(row.get("reason_code", "UNKNOWN")),
                "started_utc": _csv_safe_external(row.get("started_utc", "")),
                "ended_utc": _csv_safe_external(row.get("ended_utc", "")),
                "retry_of": _csv_safe_external(baseline_attempt),
                "resolution": "unresolved; rerun cell did not produce an artifact",
                "manifest_path": _portable_path(candidate_manifest_path, repository),
            },
        )
        appended += 1
    return appended


def validate_confirmatory_rerun(
    baseline_manifest_path: str | Path,
    *,
    candidate_manifest_path: str | Path | None = None,
    config_path: str | Path | None = None,
    repository: str | Path = ".",
    output_root: str | Path = "results/reruns",
    report_path: str | Path | None = None,
    failure_ledger: str | Path | None = None,
    retry_of: str | None = None,
) -> Path:
    """Execute or compare a confirmatory rerun and emit an immutable gate report."""

    repository_path = Path(repository).resolve()
    baseline_path = Path(baseline_manifest_path).resolve()
    ledger_path = (
        Path(failure_ledger).resolve()
        if failure_ledger is not None
        else repository_path / "governance" / "FAILURES.csv"
    )
    validation_started = datetime.now(UTC)
    attempt_stamp = validation_started.strftime("%Y%m%dT%H%M%S.%fZ")
    validation_attempt_id = f"rerun-validation-{attempt_stamp}"
    try:
        baseline, baseline_manifest_sha, baseline_is_canonical = _load_canonical_json(
            baseline_path
        )
        resolved_config = (
            Path(config_path).resolve()
            if config_path is not None
            else (repository_path / str(baseline.get("config_path", ""))).resolve()
        )
        if not resolved_config.is_file():
            raise FileNotFoundError(
                f"confirmatory config is unavailable: {resolved_config}"
            )
        with resolved_config.open(encoding="utf-8") as stream:
            config = yaml.safe_load(stream)
        if not isinstance(config, dict) or config.get("run_kind") != "confirmatory":
            raise ValueError("rerun validation requires a confirmatory configuration")
        tolerances = config.get("detector_tolerances")
        if not isinstance(tolerances, dict):
            raise ValueError("confirmatory config lacks detector_tolerances")
        invalid_tolerances = {
            key: value
            for key, value in tolerances.items()
            if not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(float(value))
            or float(value) < 0.0
        }
        if invalid_tolerances:
            raise ValueError(
                f"invalid confirmatory detector tolerances: {invalid_tolerances}"
            )
    except Exception as error:
        append_failure_record(
            ledger_path,
            {
                "attempt_id": validation_attempt_id,
                "run_id": "unavailable",
                "stage": "confirmatory_rerun_preflight",
                "failure_class": (
                    "ENVIRONMENT_FAILURE"
                    if isinstance(error, OSError)
                    else "IMPLEMENTATION_FAILURE"
                ),
                "reason_code": type(error).__name__.upper(),
                "started_utc": validation_started.isoformat(),
                "ended_utc": datetime.now(UTC).isoformat(),
                "retry_of": retry_of or "",
                "resolution": f"unresolved; {type(error).__name__}: {error}",
                "manifest_path": _portable_path(baseline_path, repository_path),
            },
        )
        raise

    executed = candidate_manifest_path is None
    if executed:
        try:
            if git_commit(repository_path) != baseline.get("code_commit"):
                raise RuntimeError("current commit does not match the baseline manifest")
            if git_is_dirty(repository_path) is not False:
                raise RuntimeError("confirmatory rerun execution requires a clean worktree")
            candidate_path = run_bounded(
                resolved_config,
                output_root=Path(output_root),
            ).resolve()
        except Exception as error:
            ended = datetime.now(UTC).isoformat()
            append_failure_record(
                ledger_path,
                {
                    "attempt_id": validation_attempt_id,
                    "run_id": "unavailable",
                    "stage": "confirmatory_rerun_execution",
                    "failure_class": (
                        "ENVIRONMENT_FAILURE"
                        if isinstance(error, OSError)
                        else "IMPLEMENTATION_FAILURE"
                    ),
                    "reason_code": type(error).__name__.upper(),
                    "started_utc": validation_started.isoformat(),
                    "ended_utc": ended,
                    "retry_of": retry_of or str(baseline.get("run_id", "")),
                    "resolution": f"unresolved; {type(error).__name__}: {error}",
                    "manifest_path": "",
                },
            )
            raise
    else:
        candidate_path = Path(candidate_manifest_path).resolve()

    try:
        candidate, candidate_manifest_sha, candidate_is_canonical = _load_canonical_json(
            candidate_path
        )
        candidate_run_id = _validated_run_id(candidate.get("run_id"))
    except Exception as error:
        append_failure_record(
            ledger_path,
            {
                "attempt_id": validation_attempt_id,
                "run_id": "unavailable",
                "stage": "confirmatory_rerun_manifest_read",
                "failure_class": (
                    "ENVIRONMENT_FAILURE"
                    if isinstance(error, OSError)
                    else "IMPLEMENTATION_FAILURE"
                ),
                "reason_code": type(error).__name__.upper(),
                "started_utc": validation_started.isoformat(),
                "ended_utc": datetime.now(UTC).isoformat(),
                "retry_of": retry_of or str(baseline.get("run_id", "")),
                "resolution": f"unresolved; {type(error).__name__}: {error}",
                "manifest_path": _portable_path(candidate_path, repository_path),
            },
        )
        raise
    baseline_paths, baseline_integrity_errors = _verify_artifacts(baseline_path, baseline)
    candidate_paths, candidate_integrity_errors = _verify_artifacts(candidate_path, candidate)
    del baseline_paths, candidate_paths
    provenance_checks = _provenance_checks(
        baseline_manifest_path=baseline_path,
        candidate_manifest_path=candidate_path,
        baseline=baseline,
        candidate=candidate,
        baseline_is_canonical=baseline_is_canonical,
        candidate_is_canonical=candidate_is_canonical,
        repository=repository_path,
        config_path=resolved_config,
        baseline_integrity_errors=baseline_integrity_errors,
        candidate_integrity_errors=candidate_integrity_errors,
        config=config,
    )
    provenance_passed = all(row["passed"] for row in provenance_checks)

    try:
        baseline_ledger = _ledger_by_cell(baseline)
        candidate_ledger = _ledger_by_cell(candidate)
    except ValueError as error:
        append_failure_record(
            ledger_path,
            {
                "attempt_id": validation_attempt_id,
                "run_id": str(candidate.get("run_id", "")),
                "stage": "confirmatory_rerun_validation",
                "failure_class": "IMPLEMENTATION_FAILURE",
                "reason_code": type(error).__name__.upper(),
                "started_utc": validation_started.isoformat(),
                "ended_utc": datetime.now(UTC).isoformat(),
                "retry_of": retry_of or str(baseline.get("run_id", "")),
                "resolution": f"unresolved; {type(error).__name__}: {error}",
                "manifest_path": _portable_path(candidate_path, repository_path),
            },
        )
        raise
    eligible = sorted(
        cell_id for cell_id, row in baseline_ledger.items() if row.get("status") == "complete"
    )
    ledger_layout_matches = set(baseline_ledger) == set(candidate_ledger)
    candidate_complete = all(
        candidate_ledger.get(cell_id, {}).get("status") == "complete" for cell_id in eligible
    )
    provenance_checks.extend(
        [
            {
                "name": "cell_ledger_layout",
                "passed": ledger_layout_matches,
                "expected": sorted(baseline_ledger),
                "observed": sorted(candidate_ledger),
            },
            {
                "name": "eligible_candidate_cells_complete",
                "passed": candidate_complete,
                "expected": eligible,
                "observed": sorted(
                    cell_id
                    for cell_id, row in candidate_ledger.items()
                    if row.get("status") == "complete"
                ),
            },
        ]
    )
    provenance_passed = all(row["passed"] for row in provenance_checks)
    selected = select_stratified_cells(eligible)

    cell_results: list[dict[str, Any]] = []
    for cell_id in selected:
        baseline_row = baseline_ledger[cell_id]
        candidate_row = candidate_ledger.get(cell_id)
        if candidate_row is None or candidate_row.get("status") != "complete":
            cell_results.append(
                {
                    "cell_id": cell_id,
                    "exact_hash_match": False,
                    "baseline_sha256": baseline_row.get("artifact_sha256"),
                    "candidate_sha256": (
                        None if candidate_row is None else candidate_row.get("artifact_sha256")
                    ),
                    "event_time_fallback": {
                        "available": False,
                        "declared_tolerance": tolerances.get(cell_id),
                        "passed": False,
                        "reason": "candidate cell is unavailable",
                    },
                }
            )
            continue
        try:
            baseline_artifact, baseline_digest = _read_cell_artifact(
                baseline_path, baseline_row
            )
            candidate_artifact, candidate_digest = _read_cell_artifact(
                candidate_path, candidate_row
            )
        except (OSError, TypeError, ValueError) as error:
            cell_results.append(
                {
                    "cell_id": cell_id,
                    "exact_hash_match": False,
                    "baseline_sha256": baseline_row.get("artifact_sha256"),
                    "candidate_sha256": candidate_row.get("artifact_sha256"),
                    "event_time_fallback": {
                        "available": False,
                        "declared_tolerance": tolerances.get(cell_id),
                        "passed": False,
                        "reason": f"{type(error).__name__}: {error}",
                    },
                }
            )
            continue
        exact = baseline_digest == candidate_digest
        tolerance = tolerances.get(cell_id)
        numeric_tolerance = float(tolerance) if tolerance is not None else None
        fallback = (
            {
                "available": False,
                "declared_tolerance": numeric_tolerance,
                "passed": True,
                "reason": "not needed; canonical artifact hashes agree",
            }
            if exact
            else _compare_event_times(
                baseline_artifact,
                candidate_artifact,
                numeric_tolerance,
            )
        )
        cell_results.append(
            {
                "cell_id": cell_id,
                "exact_hash_match": exact,
                "baseline_sha256": baseline_digest,
                "candidate_sha256": candidate_digest,
                "event_time_fallback": fallback,
            }
        )

    denominator = len(cell_results)
    numerator = sum(row["exact_hash_match"] for row in cell_results)
    exact_fraction = numerator / denominator if denominator else 0.0
    accepted_numerator = sum(
        row["exact_hash_match"] or row["event_time_fallback"]["passed"]
        for row in cell_results
    )
    accepted_fraction = accepted_numerator / denominator if denominator else 0.0
    agreement_gate = (
        denominator > 0 and accepted_fraction >= EXACT_AGREEMENT_THRESHOLD
    )
    all_fallbacks_passed = all(
        row["exact_hash_match"] or row["event_time_fallback"]["passed"]
        for row in cell_results
    )
    gate_passed = provenance_passed and agreement_gate
    candidate_failed_records = _append_failed_candidate_cells(
        failure_ledger=ledger_path,
        baseline_ledger=baseline_ledger,
        candidate_manifest_path=candidate_path,
        candidate=candidate,
        repository=repository_path,
    )

    reason_codes: list[str] = []
    if not provenance_passed:
        reason_codes.append("PROVENANCE_MISMATCH")
    if not agreement_gate:
        reason_codes.append("AGREEMENT_BELOW_95_PERCENT")
    governance_failure_appended = False
    if not gate_passed:
        append_failure_record(
            ledger_path,
            {
                "attempt_id": validation_attempt_id,
                "run_id": str(candidate.get("run_id", "")),
                "stage": "confirmatory_rerun_validation",
                "failure_class": (
                    "IMPLEMENTATION_FAILURE"
                    if not provenance_passed
                    else "REFERENCE_DISAGREEMENT"
                ),
                "reason_code": "+".join(reason_codes),
                "started_utc": validation_started.isoformat(),
                "ended_utc": datetime.now(UTC).isoformat(),
                "retry_of": retry_of or str(baseline.get("run_id", "")),
                "resolution": (
                    f"unresolved; exact agreement {numerator}/{denominator}, "
                    f"accepted agreement {accepted_numerator}/{denominator}"
                ),
                "manifest_path": _portable_path(candidate_path, repository_path),
            },
        )
        governance_failure_appended = True

    report = {
        "schema_version": 1,
        "validation_kind": "confirmatory_rerun",
        "validation_attempt_id": validation_attempt_id,
        "created_utc": datetime.now(UTC).isoformat(),
        "candidate_was_executed": executed,
        "baseline_manifest": _portable_path(baseline_path, repository_path),
        "candidate_manifest": _portable_path(candidate_path, repository_path),
        "baseline_manifest_sha256": baseline_manifest_sha,
        "candidate_manifest_sha256": candidate_manifest_sha,
        "selection": {
            "method": "model_stratified_sha256_rank_without_replacement",
            "seed": RERUN_SEED,
            "limit": RERUN_SAMPLE_LIMIT,
            "eligible_cell_count": len(eligible),
            "eligible_cells": eligible,
            "selected_cell_count": len(selected),
            "selected_cells": list(selected),
        },
        "provenance": {
            "passed": provenance_passed,
            "checks": provenance_checks,
        },
        "cell_results": cell_results,
        "exact_agreement": {
            "numerator": numerator,
            "denominator": denominator,
            "fraction": exact_fraction,
        },
        "accepted_agreement": {
            "numerator": accepted_numerator,
            "denominator": denominator,
            "fraction": accepted_fraction,
            "threshold": EXACT_AGREEMENT_THRESHOLD,
            "passed": agreement_gate,
        },
        "event_time_fallback": {
            "required_cells": sum(not row["exact_hash_match"] for row in cell_results),
            "passed_cells": sum(
                not row["exact_hash_match"] and row["event_time_fallback"]["passed"]
                for row in cell_results
            ),
            "all_required_passed": all_fallbacks_passed,
        },
        "gate": {
            "passed": gate_passed,
            "criterion": (
                "provenance passes and at least 95% of selected cells agree either "
                "bitwise or, when needed, within the cell's frozen event-time tolerance"
            ),
            "reason_codes": reason_codes,
        },
        "governance": {
            "failure_ledger": _portable_path(ledger_path, repository_path),
            "failed_candidate_cell_records_appended": candidate_failed_records,
            "validation_failure_record_appended": governance_failure_appended,
            "retry_of": retry_of or str(baseline.get("run_id", "")),
        },
    }
    if report_path is None:
        destination = (
            Path(output_root).resolve()
            / f"{validation_attempt_id}__{candidate_run_id}.json"
        )
    else:
        destination = Path(report_path).resolve()
    try:
        write_immutable_json(destination, report)
    except Exception as error:
        append_failure_record(
            ledger_path,
            {
                "attempt_id": validation_attempt_id,
                "run_id": str(candidate.get("run_id", "")),
                "stage": "confirmatory_rerun_report",
                "failure_class": (
                    "ENVIRONMENT_FAILURE"
                    if isinstance(error, OSError)
                    else "IMPLEMENTATION_FAILURE"
                ),
                "reason_code": type(error).__name__.upper(),
                "started_utc": validation_started.isoformat(),
                "ended_utc": datetime.now(UTC).isoformat(),
                "retry_of": retry_of or str(baseline.get("run_id", "")),
                "resolution": f"unresolved; {type(error).__name__}: {error}",
                "manifest_path": _portable_path(candidate_path, repository_path),
            },
        )
        raise
    return destination


def read_rerun_report(path: str | Path) -> dict[str, Any]:
    """Read a rerun report and require its canonical immutable representation."""

    report, _, canonical = _load_canonical_json(Path(path))
    if not canonical:
        raise ValueError("rerun report is not canonical JSON")
    return report
