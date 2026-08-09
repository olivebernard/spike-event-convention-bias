"""Deterministic, provenance-checked analysis of one completed frozen run.

The raw run is treated as immutable.  Every quantitative table is derived
programmatically from checksummed cell artifacts; convention-pair rows are
never used as independent bootstrap units.
"""

from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import os
import platform
import re
import sys
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from spikebias.manifests import (
    canonical_json_bytes,
    checksum_bytes,
    checksum_file,
    git_commit,
    git_is_dirty,
)
from validation.statistics_reference import (
    BOOTSTRAP_DRAWS,
    BOOTSTRAP_SEED,
    CellClassificationInput,
    ReversalCell,
    UnitEstimate,
    classify_cell,
    leave_one_model_out,
    stratified_bootstrap,
    summarize_reversals,
    wilson_interval,
)

ANALYSIS_SCHEMA_VERSION = 2
BLINDING_SEED = 13016
MATCHER_SENSITIVITY_ISI_FRACTION = 0.10
CONVENTION_IDS = (
    "vth_low_root",
    "vth_mid_root",
    "vth_high_root",
    "vth_mid_grid",
    "vth_mid_linear",
    "vpeak_quadratic",
    "dvdt_peak_quadratic",
    "dvdt_threshold_linear",
)
EXPECTED_PAIR_IDS = tuple(f"{left}__vs__{right}" for left, right in combinations(CONVENTION_IDS, 2))
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")

PAIRWISE_COLUMNS = (
    "run_id",
    "cell_id",
    "model",
    "regime",
    "trajectory_checksum",
    "stratum_id",
    "stratum_type",
    "sample_mode",
    "sample_interval",
    "pair_id",
    "left_convention",
    "right_convention",
    "classification",
    "classification_reason",
    "reference_median_isi",
    "q95_absolute_shift",
    "q95_normalized_isi",
    "median_signed_shift",
    "unmatched_fraction",
    "left_count",
    "right_count",
    "count_change",
    "burst_label_change_fraction",
    "van_rossum_0_02_isi",
    "van_rossum_0_05_isi",
    "van_rossum_0_10_isi",
    "normalized_van_rossum_primary",
    "phase_locking_magnitude",
    "phase_lag_radians",
    "matched_pairs",
)

CELL_COLUMNS = (
    "run_id",
    "cell_id",
    "model",
    "regime",
    "trajectory_checksum",
    "classification",
    "pair_row_count",
    "dense_pair_count",
    "sampled_strata_count",
    "sampled_pair_count",
    "safe_pair_count",
    "timing_sensitive_pair_count",
    "unsafe_pair_count",
    "non_evaluable_pair_count",
    "max_q95_absolute_shift",
    "max_q95_normalized_isi",
    "max_unmatched_fraction",
    "max_burst_label_change_fraction",
    "max_normalized_van_rossum_primary",
)

STRATUM_COLUMNS = (
    "run_id",
    "cell_id",
    "model",
    "regime",
    "trajectory_checksum",
    "stratum_id",
    "stratum_type",
    "sample_mode",
    "sample_interval",
    "classification",
    "pair_count",
    "safe_pair_count",
    "timing_sensitive_pair_count",
    "unsafe_pair_count",
    "non_evaluable_pair_count",
    "max_q95_absolute_shift",
    "max_q95_normalized_isi",
    "max_unmatched_fraction",
    "max_absolute_count_change",
    "max_burst_label_change_fraction",
    "max_normalized_van_rossum_primary",
)

BLINDED_PAIRWISE_COLUMNS = (
    "run_id",
    "cell_id",
    "model",
    "regime",
    "trajectory_checksum",
    "stratum_id",
    "stratum_type",
    "sample_mode",
    "sample_interval",
    "blind_pair_id",
    "left_blind_id",
    "right_blind_id",
    "classification",
    "classification_reason",
    "reference_median_isi",
    "q95_absolute_shift",
    "q95_normalized_isi",
    "median_signed_shift",
    "unmatched_fraction",
    "left_count",
    "right_count",
    "count_change",
    "burst_label_change_fraction",
    "van_rossum_0_02_isi",
    "van_rossum_0_05_isi",
    "van_rossum_0_10_isi",
    "normalized_van_rossum_primary",
    "phase_locking_magnitude",
    "phase_lag_radians",
    "matched_pairs",
)

MATCHER_SENSITIVITY_COLUMNS = (
    "run_id",
    "cell_id",
    "model",
    "regime",
    "trajectory_checksum",
    "stratum_id",
    "stratum_type",
    "sample_mode",
    "sample_interval",
    "pair_id",
    "left_convention",
    "right_convention",
    "cost_scale_isi_fraction",
    "primary_classification",
    "sensitivity_classification",
    "classification_changed",
    "primary_unmatched_fraction",
    "sensitivity_unmatched_fraction",
    "unmatched_fraction_change",
    "sensitivity_q95_absolute_shift",
    "sensitivity_q95_normalized_isi",
    "sensitivity_median_signed_shift",
    "sensitivity_matched_pairs",
)

MERGE_SENSITIVITY_COLUMNS = (
    "run_id",
    "cell_id",
    "model",
    "regime",
    "trajectory_checksum",
    "convention_id",
    "time_unit",
    "zero_window",
    "primary_window",
    "double_window",
    "zero_event_count",
    "primary_event_count",
    "double_event_count",
    "zero_suppressed_count",
    "primary_suppressed_count",
    "double_suppressed_count",
    "primary_count_change_from_zero",
    "double_count_change_from_primary",
)

CALIBRATION_REFINEMENT_COLUMNS = (
    "run_id",
    "cell_id",
    "model",
    "regime",
    "trajectory_checksum",
    "derivative_threshold",
    "upstroke_peak_derivative_proxy",
    "derivative_calibration",
    "detector_tolerance",
    "reference_method",
    "reference_refinements",
    "coarse_refinement_change",
    "fine_refinement_change",
    "reference_error_limit",
    "stable_decrease",
    "refinement_accepted",
    "refinement_reason",
)

MODEL_SUMMARY_COLUMNS = (
    "run_id",
    "model",
    "metric",
    "n",
    "total_cells",
    "excluded_cells",
    "median",
    "q1",
    "q3",
    "minimum",
    "maximum",
)

EXACT_COUNT_COLUMNS = (
    "run_id",
    "family",
    "scope",
    "outcome",
    "numerator",
    "denominator",
    "total_units",
    "structural_non_evaluable",
    "fraction",
    "wilson_95_lower",
    "wilson_95_upper",
)

BOOTSTRAP_COLUMNS = (
    "run_id",
    "metric",
    "estimand",
    "unit_count",
    "excluded_units",
    "point_estimate",
    "lower",
    "upper",
    "draws",
    "seed",
    "resampling_unit",
    "strata",
    "units_per_stratum",
)

LOMO_COLUMNS = (
    "run_id",
    "metric",
    "estimand",
    "omitted_model",
    "estimate",
    "units_retained",
)

PRC_COLUMNS = (
    "run_id",
    "cell_id",
    "model",
    "regime",
    "left_type",
    "right_type",
    "reversal",
    "structural_non_evaluable",
    "exclusion_reason",
    "error_budget",
    "rms_difference",
    "max_absolute_difference",
)

SYNCHRONY_COLUMNS = (
    "run_id",
    "cell_id",
    "model",
    "regime",
    "tau_label",
    "tau",
    "is_primary",
    "peak_condition_a",
    "peak_condition_b",
    "mid_condition_a",
    "mid_condition_b",
    "peak_delta",
    "mid_delta",
    "ranking_reversal",
    "structural_non_evaluable",
    "exclusion_reason",
    "tie_budget",
)

EXCLUSION_COLUMNS = (
    "run_id",
    "family",
    "cell_id",
    "reason",
)


class AnalysisValidationError(ValueError):
    """Raised when a raw run cannot support a complete derived analysis."""


@dataclass(frozen=True)
class ValidatedRun:
    """A fully checked raw run and its parsed immutable artifacts."""

    manifest_path: Path
    manifest_sha256: str
    manifest: dict[str, Any]
    config: dict[str, Any]
    cells: tuple[dict[str, Any], ...]


def deterministic_blind_mapping(
    convention_ids: tuple[str, ...] = CONVENTION_IDS,
    *,
    seed: int = BLINDING_SEED,
) -> dict[str, str]:
    """Assign opaque IDs by a result-independent seeded SHA-256 ranking."""

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise AnalysisValidationError("blinding seed must be an integer")
    if len(set(convention_ids)) != len(convention_ids) or any(
        not isinstance(value, str) or not value for value in convention_ids
    ):
        raise AnalysisValidationError("convention IDs for blinding must be unique strings")

    def rank(value: str) -> str:
        return sha256(f"{seed}|{value}".encode()).hexdigest()

    ordered = sorted(convention_ids, key=lambda value: (rank(value), value))
    return {
        convention_id: f"K{index:02d}"
        for index, convention_id in enumerate(ordered, start=1)
    }


def _git_dirty_at_analysis_start(repository: Path) -> bool | None:
    if not (repository / ".git").exists():
        return None
    return git_is_dirty(repository, include_untracked=True)


def _analysis_environment() -> dict[str, str]:
    packages: dict[str, str] = {}
    for distribution in ("matplotlib", "numpy", "pandas", "PyYAML", "scipy", "spikebias"):
        try:
            packages[distribution] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            packages[distribution] = "unavailable"
    return {
        "python": sys.version.split()[0],
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        **{f"package_{key.lower()}": value for key, value in packages.items()},
    }


def capture_analysis_provenance(repository_root: str | Path) -> dict[str, Any]:
    """Capture analysis-code state before any derived output is created."""

    repository = Path(repository_root).resolve()
    environment = _analysis_environment()
    analysis_code_commit = (
        git_commit(repository) if (repository / ".git").exists() else "unavailable"
    )
    return {
        "analysis_code_commit": analysis_code_commit,
        "analysis_start_git_dirty": _git_dirty_at_analysis_start(repository),
        "analysis_environment": environment,
        "analysis_environment_sha256": checksum_bytes(canonical_json_bytes(environment)),
    }


def _reject_json_constant(value: str) -> None:
    raise AnalysisValidationError(f"non-finite JSON constant is forbidden: {value}")


def _load_canonical_json(path: Path) -> dict[str, Any]:
    try:
        payload = path.read_bytes()
    except OSError as error:
        raise AnalysisValidationError(f"cannot read required JSON file {path}: {error}") from error
    try:
        value = json.loads(payload, parse_constant=_reject_json_constant)
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise AnalysisValidationError(f"invalid strict JSON in {path}: {error}") from error
    if not isinstance(value, dict):
        raise AnalysisValidationError(f"JSON root must be an object: {path}")
    if canonical_json_bytes(value) != payload:
        raise AnalysisValidationError(f"JSON is not in canonical serialized form: {path}")
    return value


def _require_mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise AnalysisValidationError(f"{label} must be an object")
    return value


def _require_list(value: Any, label: str) -> list[Any]:
    if not isinstance(value, list):
        raise AnalysisValidationError(f"{label} must be an array")
    return value


def _require_sha256(value: Any, label: str) -> str:
    if not isinstance(value, str) or not SHA256_PATTERN.fullmatch(value):
        raise AnalysisValidationError(f"{label} must be a lowercase SHA-256 digest")
    return value


def _finite_number(value: Any, label: str, *, nullable: bool = False) -> float | None:
    if value is None and nullable:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AnalysisValidationError(f"{label} must be numeric")
    result = float(value)
    if not np.isfinite(result):
        raise AnalysisValidationError(f"{label} must be finite")
    return result


def _nonnegative_integer(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise AnalysisValidationError(f"{label} must be a non-negative integer")
    return value


def _resolve_inside(root: Path, relative: Any, label: str) -> Path:
    if not isinstance(relative, str) or not relative:
        raise AnalysisValidationError(f"{label} must be a non-empty relative path")
    relative_path = Path(relative)
    if relative_path.is_absolute():
        raise AnalysisValidationError(f"{label} must be relative")
    destination = (root / relative_path).resolve()
    try:
        destination.relative_to(root.resolve())
    except ValueError as error:
        raise AnalysisValidationError(f"{label} escapes its declared root") from error
    return destination


def _load_config(path: Path) -> dict[str, Any]:
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise AnalysisValidationError(f"cannot parse frozen config {path}: {error}") from error
    return _require_mapping(value, "frozen config")


def _input_paths(repository_root: Path, config_path: Path) -> dict[str, Path]:
    return {
        "run_config": config_path,
        "models_config": config_path.parent / "models.yaml",
        "conventions_config": config_path.parent / "conventions.yaml",
        "analytic_controls_config": config_path.parent / "analytic_controls.yaml",
        "event_metadata_schema": config_path.parent / "event_metadata.schema.json",
        "environment_lock": repository_root / "uv.lock",
    }


def _configured_cell_ids(config: dict[str, Any]) -> tuple[str, ...]:
    models = _require_mapping(config.get("models"), "config.models")
    result: list[str] = []
    for model, regimes_value in models.items():
        if not isinstance(model, str) or not model:
            raise AnalysisValidationError("config model identifiers must be non-empty strings")
        regimes = _require_list(regimes_value, f"config.models.{model}")
        for regime in regimes:
            if not isinstance(regime, str) or not regime:
                raise AnalysisValidationError(f"config.models.{model} has an invalid regime")
            result.append(f"{model}:{regime}")
    if len(set(result)) != len(result):
        raise AnalysisValidationError("configured cell identifiers are not unique")
    return tuple(result)


def _sample_keys(config: dict[str, Any], interval_key: str) -> set[str]:
    modes = _require_list(config.get("sample_modes"), "config.sample_modes")
    intervals = _require_list(config.get(interval_key), f"config.{interval_key}")
    keys: set[str] = set()
    for mode in modes:
        if not isinstance(mode, str) or not mode:
            raise AnalysisValidationError("sample mode identifiers must be non-empty strings")
        for value in intervals:
            numeric = _finite_number(value, f"{interval_key} value")
            assert numeric is not None
            if numeric <= 0.0:
                raise AnalysisValidationError(f"{interval_key} values must be positive")
            keys.add(f"{mode}:{numeric:g}")
    return keys


def validate_completed_run(
    manifest_path: str | Path,
    *,
    repository_root: str | Path,
) -> ValidatedRun:
    """Validate a complete run manifest and every file it indexes."""

    manifest_file = Path(manifest_path).resolve()
    run_directory = manifest_file.parent
    repository = Path(repository_root).resolve()
    manifest = _load_canonical_json(manifest_file)
    if manifest.get("schema_version") != 1:
        raise AnalysisValidationError("unsupported raw manifest schema")
    if manifest.get("status") != "complete":
        raise AnalysisValidationError("analysis requires a manifest with status='complete'")
    if manifest.get("run_kind") not in {"pilot", "confirmatory"}:
        raise AnalysisValidationError("manifest run_kind must be pilot or confirmatory")
    if _require_list(manifest.get("failures"), "manifest.failures"):
        raise AnalysisValidationError("a completed manifest cannot retain failures")

    environment = _require_mapping(manifest.get("environment"), "manifest.environment")
    expected_environment = _require_sha256(
        manifest.get("environment_sha256"), "manifest.environment_sha256"
    )
    actual_environment = sha256(canonical_json_bytes(environment)).hexdigest()
    if actual_environment != expected_environment:
        raise AnalysisValidationError("manifest environment checksum mismatch")

    config_path = _resolve_inside(repository, manifest.get("config_path"), "manifest.config_path")
    if checksum_file(config_path) != _require_sha256(
        manifest.get("config_sha256"), "manifest.config_sha256"
    ):
        raise AnalysisValidationError("frozen run config checksum mismatch")
    config = _load_config(config_path)
    if config.get("run_kind") != manifest.get("run_kind"):
        raise AnalysisValidationError("manifest/config run_kind mismatch")
    conventions = tuple(_require_list(config.get("conventions"), "config.conventions"))
    if conventions != CONVENTION_IDS:
        raise AnalysisValidationError("analysis requires all eight frozen conventions in order")

    input_checksums = _require_mapping(
        manifest.get("input_checksums"), "manifest.input_checksums"
    )
    expected_inputs = _input_paths(repository, config_path)
    if set(input_checksums) != set(expected_inputs):
        raise AnalysisValidationError(
            "manifest input checksum inventory is incomplete or unexpected"
        )
    for name, source in expected_inputs.items():
        expected = _require_sha256(input_checksums[name], f"input_checksums.{name}")
        if not source.is_file() or checksum_file(source) != expected:
            raise AnalysisValidationError(f"input checksum mismatch: {name}")

    configured_cells = _configured_cell_ids(config)
    ledger = _require_list(manifest.get("cell_ledger"), "manifest.cell_ledger")
    if len(ledger) != len(configured_cells):
        raise AnalysisValidationError("cell ledger length differs from the frozen matrix")
    ledger_ids: list[str] = []
    ledger_paths: dict[str, tuple[str, str]] = {}
    attempt_ids: set[str] = set()
    for index, item_value in enumerate(ledger):
        item = _require_mapping(item_value, f"cell_ledger[{index}]")
        cell_id = item.get("cell_id")
        if not isinstance(cell_id, str) or not cell_id:
            raise AnalysisValidationError("cell ledger has an invalid cell_id")
        ledger_ids.append(cell_id)
        attempt_id = item.get("attempt_id")
        if not isinstance(attempt_id, str) or not attempt_id or attempt_id in attempt_ids:
            raise AnalysisValidationError("cell ledger attempt_id values must be unique")
        attempt_ids.add(attempt_id)
        if item.get("status") != "complete":
            raise AnalysisValidationError(f"cell is not complete: {cell_id}")
        if any(item.get(key) is not None for key in ("failure_class", "reason_code")):
            raise AnalysisValidationError(f"completed cell carries a failure: {cell_id}")
        artifact_path = item.get("artifact_path")
        artifact_sha = _require_sha256(
            item.get("artifact_sha256"), f"cell ledger artifact digest for {cell_id}"
        )
        if not isinstance(artifact_path, str) or not artifact_path:
            raise AnalysisValidationError(f"completed cell lacks an artifact path: {cell_id}")
        if artifact_path in ledger_paths:
            raise AnalysisValidationError("multiple cells point to one artifact")
        ledger_paths[artifact_path] = (cell_id, artifact_sha)
    if tuple(ledger_ids) != configured_cells:
        raise AnalysisValidationError("cell ledger does not match frozen config order")

    artifact_checksums = _require_mapping(
        manifest.get("artifact_checksums"), "manifest.artifact_checksums"
    )
    required_artifacts = set(ledger_paths) | {"summary.json"}
    if not required_artifacts.issubset(artifact_checksums):
        raise AnalysisValidationError("artifact checksum inventory omits required files")
    indexed_paths: dict[str, Path] = {}
    for relative, expected_value in artifact_checksums.items():
        expected = _require_sha256(expected_value, f"artifact_checksums.{relative}")
        artifact_path = _resolve_inside(run_directory, relative, "artifact checksum path")
        if not artifact_path.is_file() or checksum_file(artifact_path) != expected:
            raise AnalysisValidationError(f"artifact checksum mismatch: {relative}")
        indexed_paths[relative] = artifact_path
    actual_files = {
        path.resolve()
        for path in run_directory.rglob("*")
        if path.is_file() and path.resolve() != manifest_file
    }
    if actual_files != set(indexed_paths.values()):
        raise AnalysisValidationError("run directory contains unindexed or missing files")

    summary = _load_canonical_json(indexed_paths["summary.json"])
    if (
        summary.get("run_id") != manifest.get("run_id")
        or summary.get("status") != "complete"
        or summary.get("configured_cells") != len(configured_cells)
        or summary.get("attempted_cells") != len(configured_cells)
        or _require_list(summary.get("failures"), "summary.failures")
    ):
        raise AnalysisValidationError("summary does not describe the complete manifest")

    cells: list[dict[str, Any]] = []
    for artifact_relative, (cell_id, ledger_digest) in ledger_paths.items():
        if artifact_checksums.get(artifact_relative) != ledger_digest:
            raise AnalysisValidationError(f"ledger/manifest digest mismatch: {cell_id}")
        cell = _load_canonical_json(indexed_paths[artifact_relative])
        if (
            cell.get("cell_id") != cell_id
            or cell.get("run_kind") != manifest.get("run_kind")
            or f"{cell.get('model')}:{cell.get('regime')}" != cell_id
        ):
            raise AnalysisValidationError(f"cell identity mismatch: {cell_id}")
        cells.append(cell)

    _validate_trajectory_checksums(manifest, cells)
    _validate_cell_schemas(config, cells)
    return ValidatedRun(
        manifest_path=manifest_file,
        manifest_sha256=checksum_file(manifest_file),
        manifest=manifest,
        config=config,
        cells=tuple(cells),
    )


def _validate_trajectory_checksums(
    manifest: dict[str, Any], cells: list[dict[str, Any]]
) -> None:
    recorded = _require_mapping(
        manifest.get("trajectory_checksums"), "manifest.trajectory_checksums"
    )
    observed: dict[str, str] = {}
    for cell in cells:
        if "pairwise_comparisons" not in cell:
            continue
        cell_id = str(cell["cell_id"])
        checksum = _require_sha256(
            cell.get("trajectory_checksum"), f"{cell_id}.trajectory_checksum"
        )
        observed[cell_id] = checksum
    if recorded != observed:
        raise AnalysisValidationError("manifest/cell trajectory checksum inventory mismatch")


def _validate_cell_schemas(config: dict[str, Any], cells: list[dict[str, Any]]) -> None:
    physical_keys = _sample_keys(config, "sample_intervals_physical_ms")
    model_keys = _sample_keys(config, "sample_intervals_model_time")
    for cell in cells:
        if cell.get("schema_version") != 2:
            raise AnalysisValidationError(f"unsupported cell schema: {cell.get('cell_id')}")
        refinement = _require_mapping(
            cell.get("reference_refinement"),
            f"{cell.get('cell_id')}.reference_refinement",
        )
        if refinement.get("accepted") is not True:
            raise AnalysisValidationError(f"unaccepted reference refinement: {cell.get('cell_id')}")
        if cell.get("control") == "shape_only_prc":
            _validate_prc_cell(cell)
        elif cell.get("model") == "synthetic_pair":
            _validate_synchrony_cell(cell)
        else:
            dense = _require_mapping(
                cell.get("pairwise_comparisons"),
                f"{cell.get('cell_id')}.pairwise_comparisons",
            )
            _validate_pair_map(dense, str(cell["cell_id"]), "dense_reference")
            strata = _require_mapping(
                cell.get("sampling_strata"), f"{cell.get('cell_id')}.sampling_strata"
            )
            stratum_keys = frozenset(strata)
            if stratum_keys not in {frozenset(physical_keys), frozenset(model_keys)}:
                raise AnalysisValidationError(
                    f"sample strata do not match either frozen interval set: {cell.get('cell_id')}"
                )
            for stratum_id, stratum_value in strata.items():
                stratum = _require_mapping(
                    stratum_value, f"{cell.get('cell_id')}.{stratum_id}"
                )
                pair_map = _require_mapping(
                    stratum.get("pairwise_comparisons"),
                    f"{cell.get('cell_id')}.{stratum_id}.pairwise_comparisons",
                )
                _validate_pair_map(pair_map, str(cell["cell_id"]), stratum_id)


def _validate_pair_map(
    comparisons: dict[str, Any], cell_id: str, stratum_id: str
) -> None:
    if set(comparisons) != set(EXPECTED_PAIR_IDS) or len(comparisons) != 28:
        raise AnalysisValidationError(
            f"{cell_id}/{stratum_id} does not contain exactly the 28 legitimate pairs"
        )
    for pair_id in EXPECTED_PAIR_IDS:
        record = _require_mapping(
            comparisons[pair_id], f"{cell_id}/{stratum_id}/{pair_id}"
        )
        left, right = pair_id.split("__vs__", maxsplit=1)
        if record.get("left_convention") != left or record.get("right_convention") != right:
            raise AnalysisValidationError(
                f"pair identity mismatch: {cell_id}/{stratum_id}/{pair_id}"
            )
        _validated_pair_values(record, f"{cell_id}/{stratum_id}/{pair_id}")


def _normalized_classification(value: Any) -> str:
    if not isinstance(value, str):
        raise AnalysisValidationError("comparison classification must be a string")
    normalized = value.replace("-", "_")
    if normalized not in {"safe", "timing_sensitive", "unsafe", "non_evaluable"}:
        raise AnalysisValidationError(f"unknown comparison classification: {value}")
    return normalized


def _matcher_sensitivity_values(
    record: dict[str, Any],
    label: str,
    *,
    left_count: int,
    right_count: int,
    reference_isi: float,
    metric_scale: float,
) -> dict[str, Any]:
    sensitivity = _require_mapping(
        record.get("matching_sensitivity_0.10_isi"),
        f"{label}.matching_sensitivity_0.10_isi",
    )
    ledger = _require_list(
        sensitivity.get("match_ledger"),
        f"{label}.matching_sensitivity_0.10_isi.match_ledger",
    )
    if any(not isinstance(row, dict) for row in ledger):
        raise AnalysisValidationError(f"{label} matcher-sensitivity ledger is malformed")
    _indexed_ledger_events(ledger, "left", left_count, f"{label}/matcher_sensitivity")
    _indexed_ledger_events(ledger, "right", right_count, f"{label}/matcher_sensitivity")

    recorded_unmatched = _finite_number(
        sensitivity.get("unmatched_fraction"),
        f"{label}.matching_sensitivity_0.10_isi.unmatched_fraction",
    )
    assert recorded_unmatched is not None
    if not 0.0 <= recorded_unmatched <= 1.0:
        raise AnalysisValidationError(
            f"{label} matcher-sensitivity unmatched fraction lies outside [0, 1]"
        )
    denominator = max(left_count + right_count, 1)
    unmatched_count = sum(
        int(row.get("left_index") is not None) + int(row.get("right_index") is not None)
        for row in ledger
        if row.get("status") != "matched"
    )
    recomputed_unmatched = unmatched_count / denominator
    if not np.isclose(
        recorded_unmatched,
        recomputed_unmatched,
        rtol=0.0,
        atol=1e-12,
    ):
        raise AnalysisValidationError(
            f"{label} matcher-sensitivity unmatched fraction disagrees with its ledger"
        )

    signed_shifts: list[float] = []
    for row in ledger:
        if row.get("status") != "matched":
            continue
        left_time = _finite_number(
            row.get("left_time"), f"{label}.matcher_sensitivity.left_time"
        )
        right_time = _finite_number(
            row.get("right_time"), f"{label}.matcher_sensitivity.right_time"
        )
        assert left_time is not None and right_time is not None
        signed_shifts.append(right_time - left_time)
    if signed_shifts:
        signed = np.asarray(signed_shifts, dtype=float)
        q95 = float(np.percentile(np.abs(signed), 95))
        median_signed = float(np.median(signed))
        classification = classify_cell(
            CellClassificationInput(
                cell_id=f"{label}/matcher_sensitivity",
                q95_absolute_shift=q95,
                median_isi=reference_isi,
                metric_scale=metric_scale,
                count_difference=left_count != right_count,
                unmatched_event=recorded_unmatched > 0.0,
            )
        ).classification.value
    else:
        q95 = None
        median_signed = None
        classification = (
            "unsafe"
            if recorded_unmatched > 0.0 or left_count != right_count
            else "non_evaluable"
        )
    return {
        "cost_scale_isi_fraction": MATCHER_SENSITIVITY_ISI_FRACTION,
        "classification": classification,
        "unmatched_fraction": recorded_unmatched,
        "q95_absolute_shift": q95,
        "q95_normalized_isi": None if q95 is None else q95 / reference_isi,
        "median_signed_shift": median_signed,
        "matched_pairs": len(signed_shifts),
    }


def _validated_pair_values(record: dict[str, Any], label: str) -> dict[str, Any]:
    timing = _require_mapping(record.get("timing"), f"{label}.timing")
    count_rate = _require_mapping(record.get("count_rate"), f"{label}.count_rate")
    tau = _require_mapping(record.get("van_rossum_tau"), f"{label}.van_rossum_tau")
    van_rossum = _require_mapping(record.get("van_rossum"), f"{label}.van_rossum")
    locking = _require_mapping(record.get("phase_locking"), f"{label}.phase_locking")
    ledger = _require_list(record.get("match_ledger"), f"{label}.match_ledger")

    q95 = _finite_number(
        timing.get("percentile95_absolute_shift"),
        f"{label}.percentile95_absolute_shift",
        nullable=True,
    )
    median_signed = _finite_number(
        timing.get("median_signed_shift"),
        f"{label}.median_signed_shift",
        nullable=True,
    )
    unmatched = _finite_number(timing.get("unmatched_fraction"), f"{label}.unmatched_fraction")
    assert unmatched is not None
    if not 0.0 <= unmatched <= 1.0:
        raise AnalysisValidationError(f"{label}.unmatched_fraction lies outside [0, 1]")

    absolute_shifts = _require_list(timing.get("absolute_shifts"), f"{label}.absolute_shifts")
    signed_shifts = _require_list(timing.get("signed_shifts"), f"{label}.signed_shifts")
    if len(absolute_shifts) != len(signed_shifts):
        raise AnalysisValidationError(f"{label} timing shift arrays have different lengths")
    if signed_shifts:
        signed = np.asarray(
            [_finite_number(value, f"{label}.signed_shifts") for value in signed_shifts],
            dtype=float,
        )
        absolute = np.asarray(
            [_finite_number(value, f"{label}.absolute_shifts") for value in absolute_shifts],
            dtype=float,
        )
        if not np.allclose(absolute, np.abs(signed), rtol=0.0, atol=1e-12):
            raise AnalysisValidationError(f"{label} absolute shifts are inconsistent")
        expected_q95 = float(np.percentile(absolute, 95))
        expected_median = float(np.median(signed))
        if q95 is None or median_signed is None:
            raise AnalysisValidationError(f"{label} omits evaluable timing statistics")
        if not np.isclose(q95, expected_q95, rtol=1e-12, atol=1e-12):
            raise AnalysisValidationError(f"{label} q95 timing statistic is inconsistent")
        if not np.isclose(median_signed, expected_median, rtol=1e-12, atol=1e-12):
            raise AnalysisValidationError(f"{label} median timing statistic is inconsistent")
    elif q95 is not None or median_signed is not None:
        raise AnalysisValidationError(f"{label} has timing statistics without matched shifts")

    left_count = _nonnegative_integer(count_rate.get("left_count"), f"{label}.left_count")
    right_count = _nonnegative_integer(count_rate.get("right_count"), f"{label}.right_count")
    count_change = count_rate.get("count_change")
    if (
        isinstance(count_change, bool)
        or not isinstance(count_change, int)
        or count_change != right_count - left_count
    ):
        raise AnalysisValidationError(f"{label}.count_change is inconsistent")

    if any(not isinstance(row, dict) for row in ledger):
        raise AnalysisValidationError(f"{label}.match_ledger contains a non-object")
    left_events = _indexed_ledger_events(ledger, "left", left_count, label)
    right_events = _indexed_ledger_events(ledger, "right", right_count, label)
    ledger_denominator = max(left_count + right_count, 1)
    ledger_unmatched = sum(
        int(row.get("left_index") is not None) + int(row.get("right_index") is not None)
        for row in ledger
        if row.get("status") != "matched"
    )
    if not np.isclose(unmatched, ledger_unmatched / ledger_denominator, rtol=0.0, atol=1e-12):
        raise AnalysisValidationError(f"{label} unmatched fraction disagrees with ledger")

    tau_values = {
        tau_label: _finite_number(tau.get(tau_label), f"{label}.tau.{tau_label}")
        for tau_label in ("0.02_isi", "0.05_isi", "0.10_isi")
    }
    if any(value is None or value <= 0.0 for value in tau_values.values()):
        raise AnalysisValidationError(f"{label} metric scales must be positive")
    primary_scale = float(tau_values["0.05_isi"])
    classification = _normalized_classification(record.get("classification"))
    if q95 is None:
        expected_classification = (
            "unsafe" if unmatched > 0.0 or count_change != 0 else "non_evaluable"
        )
    else:
        independently_classified = classify_cell(
            CellClassificationInput(
                cell_id=label,
                q95_absolute_shift=q95,
                median_isi=primary_scale / 0.05,
                metric_scale=primary_scale,
                count_difference=count_change != 0,
                unmatched_event=unmatched > 0.0,
            )
        )
        expected_classification = independently_classified.classification.value
    if classification != expected_classification:
        raise AnalysisValidationError(
            f"{label} classification mismatch: {classification} != {expected_classification}"
        )

    vr_values = {
        tau_label: _finite_number(
            van_rossum.get(tau_label), f"{label}.van_rossum.{tau_label}"
        )
        for tau_label in ("0.02_isi", "0.05_isi", "0.10_isi")
    }
    for tau_label, recorded in vr_values.items():
        recomputed = _van_rossum_distance(
            left_events,
            right_events,
            tau=float(tau_values[tau_label]),
        )
        if not np.isclose(recorded, recomputed, rtol=1e-11, atol=1e-12):
            raise AnalysisValidationError(
                f"{label} van Rossum distance is inconsistent at {tau_label}"
            )
    normalized_vr = _finite_number(
        record.get("normalized_van_rossum_primary"),
        f"{label}.normalized_van_rossum_primary",
    )
    if not np.isclose(normalized_vr, vr_values["0.05_isi"], rtol=1e-12, atol=1e-12):
        raise AnalysisValidationError(
            f"{label} normalized primary van Rossum value is inconsistent"
        )
    matched_pairs = _nonnegative_integer(
        locking.get("matched_pairs"), f"{label}.phase_locking.matched_pairs"
    )
    if matched_pairs != len(signed_shifts):
        raise AnalysisValidationError(f"{label}.phase_locking.matched_pairs is inconsistent")
    matcher_sensitivity = _matcher_sensitivity_values(
        record,
        label,
        left_count=left_count,
        right_count=right_count,
        reference_isi=primary_scale / 0.05,
        metric_scale=primary_scale,
    )

    values = {
        "classification": classification,
        "q95": q95,
        "median_signed": median_signed,
        "unmatched": unmatched,
        "left_count": left_count,
        "right_count": right_count,
        "count_change": count_change,
        "burst_change": _finite_number(
            record.get("burst_label_change_fraction"),
            f"{label}.burst_label_change_fraction",
            nullable=True,
        ),
        "vr_002": vr_values["0.02_isi"],
        "vr_005": vr_values["0.05_isi"],
        "vr_010": vr_values["0.10_isi"],
        "normalized_vr": normalized_vr,
        "tau_002": tau_values["0.02_isi"],
        "tau_005": tau_values["0.05_isi"],
        "tau_010": tau_values["0.10_isi"],
        "locking_magnitude": _finite_number(
            locking.get("magnitude"), f"{label}.phase_locking.magnitude", nullable=True
        ),
        "lag": _finite_number(
            locking.get("mean_lag_radians"),
            f"{label}.phase_locking.mean_lag_radians",
            nullable=True,
        ),
        "matched_pairs": matched_pairs,
        "matcher_sensitivity": matcher_sensitivity,
    }
    return values


def _indexed_ledger_events(
    ledger: list[Any],
    side: str,
    expected_count: int,
    label: str,
) -> np.ndarray:
    index_key = f"{side}_index"
    time_key = f"{side}_time"
    indexed: dict[int, float] = {}
    for row in ledger:
        index = row.get(index_key)
        time = row.get(time_key)
        if index is None:
            if time is not None:
                raise AnalysisValidationError(f"{label} has a time without a {side} index")
            continue
        if isinstance(index, bool) or not isinstance(index, int) or index < 0:
            raise AnalysisValidationError(f"{label} has an invalid {side} event index")
        numeric_time = _finite_number(time, f"{label}.{time_key}")
        assert numeric_time is not None
        if index in indexed:
            raise AnalysisValidationError(f"{label} repeats a {side} event index")
        indexed[index] = numeric_time
    if set(indexed) != set(range(expected_count)):
        raise AnalysisValidationError(f"{label} {side} event ledger is incomplete")
    events = np.asarray([indexed[index] for index in range(expected_count)], dtype=float)
    if len(events) > 1 and np.any(np.diff(events) <= 0.0):
        raise AnalysisValidationError(f"{label} {side} event times are not increasing")
    return events


def _van_rossum_distance(left: np.ndarray, right: np.ndarray, *, tau: float) -> float:
    def kernel_sum(first: np.ndarray, second: np.ndarray) -> float:
        if not len(first) or not len(second):
            return 0.0
        return float(np.exp(-np.abs(first[:, None] - second[None, :]) / tau).sum())

    squared = (
        0.5 * kernel_sum(left, left)
        + 0.5 * kernel_sum(right, right)
        - kernel_sum(left, right)
    )
    return float(np.sqrt(max(squared, 0.0)))


def _prc_type(values: np.ndarray, error_budget: float) -> str:
    positive = bool(np.any(values > error_budget))
    negative = bool(np.any(values < -error_budget))
    if positive and not negative:
        return "type_i"
    if positive and negative:
        return "type_ii"
    return "indeterminate"


def _validate_prc_cell(cell: dict[str, Any]) -> None:
    label = str(cell.get("cell_id"))
    phase = np.asarray(_require_list(cell.get("phase"), f"{label}.phase"), dtype=float)
    left = np.asarray(_require_list(cell.get("peak_shift"), f"{label}.peak_shift"), dtype=float)
    right = np.asarray(
        _require_list(cell.get("middle_threshold_shift"), f"{label}.middle_threshold_shift"),
        dtype=float,
    )
    if phase.ndim != 1 or phase.shape != left.shape or left.shape != right.shape or not len(phase):
        raise AnalysisValidationError(f"{label} PRC arrays must be non-empty and aligned")
    if not all(np.all(np.isfinite(array)) for array in (phase, left, right)):
        raise AnalysisValidationError(f"{label} PRC arrays must be finite")
    budget = _finite_number(cell.get("error_budget"), f"{label}.error_budget")
    assert budget is not None
    if budget < 0.0:
        raise AnalysisValidationError(f"{label}.error_budget must be non-negative")
    comparison = _require_mapping(cell.get("comparison"), f"{label}.comparison")
    difference = right - left
    left_type = _prc_type(left, budget)
    right_type = _prc_type(right, budget)
    reversal = {left_type, right_type} == {"type_i", "type_ii"}
    if (
        comparison.get("left_type") != left_type
        or comparison.get("right_type") != right_type
        or comparison.get("reversal") is not reversal
    ):
        raise AnalysisValidationError(f"{label} PRC categorical result is inconsistent")
    rms = _finite_number(comparison.get("rms_difference"), f"{label}.rms_difference")
    maximum = _finite_number(
        comparison.get("max_absolute_difference"), f"{label}.max_absolute_difference"
    )
    assert rms is not None and maximum is not None
    if not np.isclose(rms, np.sqrt(np.mean(difference**2)), rtol=1e-12, atol=1e-12):
        raise AnalysisValidationError(f"{label} PRC RMS difference is inconsistent")
    if not np.isclose(maximum, np.max(np.abs(difference)), rtol=1e-12, atol=1e-12):
        raise AnalysisValidationError(f"{label} PRC maximum difference is inconsistent")


def _synchrony_reversal(
    distances: dict[str, Any], tie_budget: float
) -> tuple[bool | None, str | None, float, float]:
    required = (
        "peak_condition_a",
        "peak_condition_b",
        "mid_condition_a",
        "mid_condition_b",
    )
    numeric = {
        key: _finite_number(distances.get(key), f"synchrony distance {key}")
        for key in required
    }
    peak_delta = float(numeric["peak_condition_a"] - numeric["peak_condition_b"])
    mid_delta = float(numeric["mid_condition_a"] - numeric["mid_condition_b"])
    if abs(peak_delta) <= tie_budget or abs(mid_delta) <= tie_budget:
        return None, "synchrony_tie_within_budget", peak_delta, mid_delta
    return peak_delta * mid_delta < 0.0, None, peak_delta, mid_delta


def _validate_synchrony_cell(cell: dict[str, Any]) -> None:
    label = str(cell.get("cell_id"))
    tie_budget = _finite_number(cell.get("tie_budget"), f"{label}.tie_budget")
    assert tie_budget is not None
    if tie_budget < 0.0:
        raise AnalysisValidationError(f"{label}.tie_budget must be non-negative")
    taus = _require_mapping(cell.get("taus"), f"{label}.taus")
    distances = _require_mapping(cell.get("distances"), f"{label}.distances")
    event_sets = _require_mapping(cell.get("event_sets"), f"{label}.event_sets")
    if set(taus) != {"0.02_isi", "0.05_isi", "0.10_isi"} or set(distances) != set(taus):
        raise AnalysisValidationError(f"{label} synchrony tau inventory is incomplete")
    if set(event_sets) != {
        "peak_condition_a",
        "peak_condition_b",
        "mid_condition_a",
        "mid_condition_b",
    }:
        raise AnalysisValidationError(f"{label} synchrony event-set inventory is incomplete")
    parsed_events: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for event_label, event_value in event_sets.items():
        event_record = _require_mapping(event_value, f"{label}.event_sets.{event_label}")
        left = np.asarray(
            _require_list(event_record.get("left"), f"{label}.{event_label}.left"),
            dtype=float,
        )
        right = np.asarray(
            _require_list(event_record.get("right"), f"{label}.{event_label}.right"),
            dtype=float,
        )
        if not np.all(np.isfinite(left)) or not np.all(np.isfinite(right)):
            raise AnalysisValidationError(f"{label}.{event_label} event times must be finite")
        if (len(left) > 1 and np.any(np.diff(left) <= 0.0)) or (
            len(right) > 1 and np.any(np.diff(right) <= 0.0)
        ):
            raise AnalysisValidationError(
                f"{label}.{event_label} event times must increase"
            )
        parsed_events[event_label] = (left, right)
    for tau_label, tau_value in taus.items():
        tau = _finite_number(tau_value, f"{label}.taus.{tau_label}")
        assert tau is not None
        if tau <= 0.0:
            raise AnalysisValidationError(f"{label}.taus.{tau_label} must be positive")
        tau_distances = _require_mapping(
            distances[tau_label], f"{label}.distances.{tau_label}"
        )
        _synchrony_reversal(tau_distances, tie_budget)
        for event_label, (left, right) in parsed_events.items():
            recorded = _finite_number(
                tau_distances.get(event_label),
                f"{label}.distances.{tau_label}.{event_label}",
            )
            recomputed = _van_rossum_distance(left, right, tau=tau)
            if not np.isclose(recorded, recomputed, rtol=1e-11, atol=1e-12):
                raise AnalysisValidationError(
                    f"{label} synchrony distance mismatch: {tau_label}/{event_label}"
                )
    primary_reversal, _, _, _ = _synchrony_reversal(
        _require_mapping(distances["0.05_isi"], f"{label}.distances.0.05_isi"),
        tie_budget,
    )
    if primary_reversal is None:
        if cell.get("ranking_reversal") not in {False, None}:
            raise AnalysisValidationError(f"{label} primary tie has an invalid recorded reversal")
    elif cell.get("ranking_reversal") is not primary_reversal:
        raise AnalysisValidationError(f"{label} synchrony ranking result is inconsistent")


def _parse_sample_stratum(stratum_id: str) -> tuple[str, float]:
    try:
        mode, interval_text = stratum_id.split(":", maxsplit=1)
        interval = float(interval_text)
    except (ValueError, TypeError) as error:
        raise AnalysisValidationError(
            f"invalid sampled stratum identifier: {stratum_id}"
        ) from error
    if not mode or not np.isfinite(interval) or interval <= 0.0:
        raise AnalysisValidationError(f"invalid sampled stratum identifier: {stratum_id}")
    return mode, interval


def _flatten_pair_map(
    run_id: str,
    cell: dict[str, Any],
    comparisons: dict[str, Any],
    *,
    stratum_id: str,
    stratum_type: str,
    sample_mode: str | None,
    sample_interval: float | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    reference_isi = _finite_number(
        cell.get("reference_median_isi"),
        f"{cell.get('cell_id')}.reference_median_isi",
    )
    assert reference_isi is not None
    if reference_isi <= 0.0:
        raise AnalysisValidationError(
            f"{cell.get('cell_id')}.reference_median_isi must be positive"
        )
    rows: list[dict[str, Any]] = []
    matcher_rows: list[dict[str, Any]] = []
    for pair_id in EXPECTED_PAIR_IDS:
        comparison = _require_mapping(
            comparisons[pair_id],
            f"{cell.get('cell_id')}/{stratum_id}/{pair_id}",
        )
        values = _validated_pair_values(
            comparison, f"{cell.get('cell_id')}/{stratum_id}/{pair_id}"
        )
        expected_taus = {
            "tau_002": 0.02 * reference_isi,
            "tau_005": 0.05 * reference_isi,
            "tau_010": 0.10 * reference_isi,
        }
        if any(
            not np.isclose(values[key], expected, rtol=1e-12, atol=1e-12)
            for key, expected in expected_taus.items()
        ):
            raise AnalysisValidationError(
                f"{cell.get('cell_id')}/{stratum_id}/{pair_id} tau/ISI mismatch"
            )
        q95 = values["q95"]
        rows.append(
            {
                "run_id": run_id,
                "cell_id": cell["cell_id"],
                "model": cell["model"],
                "regime": cell["regime"],
                "trajectory_checksum": cell["trajectory_checksum"],
                "stratum_id": stratum_id,
                "stratum_type": stratum_type,
                "sample_mode": sample_mode,
                "sample_interval": sample_interval,
                "pair_id": pair_id,
                "left_convention": comparison["left_convention"],
                "right_convention": comparison["right_convention"],
                "classification": values["classification"],
                "classification_reason": comparison.get("classification_reason"),
                "reference_median_isi": reference_isi,
                "q95_absolute_shift": q95,
                "q95_normalized_isi": None if q95 is None else q95 / reference_isi,
                "median_signed_shift": values["median_signed"],
                "unmatched_fraction": values["unmatched"],
                "left_count": values["left_count"],
                "right_count": values["right_count"],
                "count_change": values["count_change"],
                "burst_label_change_fraction": values["burst_change"],
                "van_rossum_0_02_isi": values["vr_002"],
                "van_rossum_0_05_isi": values["vr_005"],
                "van_rossum_0_10_isi": values["vr_010"],
                "normalized_van_rossum_primary": values["normalized_vr"],
                "phase_locking_magnitude": values["locking_magnitude"],
                "phase_lag_radians": values["lag"],
                "matched_pairs": values["matched_pairs"],
            }
        )
        sensitivity = values["matcher_sensitivity"]
        matcher_rows.append(
            {
                "run_id": run_id,
                "cell_id": cell["cell_id"],
                "model": cell["model"],
                "regime": cell["regime"],
                "trajectory_checksum": cell["trajectory_checksum"],
                "stratum_id": stratum_id,
                "stratum_type": stratum_type,
                "sample_mode": sample_mode,
                "sample_interval": sample_interval,
                "pair_id": pair_id,
                "left_convention": comparison["left_convention"],
                "right_convention": comparison["right_convention"],
                "cost_scale_isi_fraction": sensitivity["cost_scale_isi_fraction"],
                "primary_classification": values["classification"],
                "sensitivity_classification": sensitivity["classification"],
                "classification_changed": (
                    values["classification"] != sensitivity["classification"]
                ),
                "primary_unmatched_fraction": values["unmatched"],
                "sensitivity_unmatched_fraction": sensitivity["unmatched_fraction"],
                "unmatched_fraction_change": (
                    sensitivity["unmatched_fraction"] - values["unmatched"]
                ),
                "sensitivity_q95_absolute_shift": sensitivity[
                    "q95_absolute_shift"
                ],
                "sensitivity_q95_normalized_isi": sensitivity[
                    "q95_normalized_isi"
                ],
                "sensitivity_median_signed_shift": sensitivity[
                    "median_signed_shift"
                ],
                "sensitivity_matched_pairs": sensitivity["matched_pairs"],
            }
        )
    return rows, matcher_rows


def _flatten_standard_cells(
    run: ValidatedRun,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    matcher_rows: list[dict[str, Any]] = []
    run_id = str(run.manifest["run_id"])
    for cell in run.cells:
        if "pairwise_comparisons" not in cell:
            continue
        dense_rows, dense_matcher_rows = _flatten_pair_map(
            run_id,
            cell,
            _require_mapping(
                cell["pairwise_comparisons"],
                f"{cell.get('cell_id')}.pairwise_comparisons",
            ),
            stratum_id="dense_reference",
            stratum_type="dense",
            sample_mode=None,
            sample_interval=None,
        )
        rows.extend(dense_rows)
        matcher_rows.extend(dense_matcher_rows)
        strata = _require_mapping(
            cell.get("sampling_strata"), f"{cell.get('cell_id')}.sampling_strata"
        )
        for stratum_id in sorted(strata):
            mode, interval = _parse_sample_stratum(stratum_id)
            stratum = _require_mapping(
                strata[stratum_id], f"{cell.get('cell_id')}.{stratum_id}"
            )
            sampled_rows, sampled_matcher_rows = _flatten_pair_map(
                run_id,
                cell,
                _require_mapping(
                    stratum["pairwise_comparisons"],
                    f"{cell.get('cell_id')}.{stratum_id}.pairwise_comparisons",
                ),
                stratum_id=stratum_id,
                stratum_type="sampled",
                sample_mode=mode,
                sample_interval=interval,
            )
            rows.extend(sampled_rows)
            matcher_rows.extend(sampled_matcher_rows)

    def sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
        return (
            row["cell_id"],
            0 if row["stratum_type"] == "dense" else 1,
            row["stratum_id"],
            EXPECTED_PAIR_IDS.index(row["pair_id"]),
        )

    return (
        sorted(rows, key=sort_key),
        sorted(matcher_rows, key=sort_key),
    )


def _max_nullable(rows: list[dict[str, Any]], field: str) -> float | None:
    values = [float(row[field]) for row in rows if row.get(field) is not None]
    return max(values) if values else None


def _worst_classification(counts: Counter[str]) -> str:
    if counts["unsafe"]:
        return "unsafe"
    if counts["non_evaluable"]:
        # A safe operating claim requires evaluability of every legitimate pair.
        return "non_evaluable"
    if counts["timing_sensitive"]:
        return "timing_sensitive"
    return "safe"


def _aggregate_strata(
    run_id: str,
    pair_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in pair_rows:
        key = (str(row["cell_id"]), str(row["stratum_id"]))
        grouped.setdefault(key, []).append(row)
    output: list[dict[str, Any]] = []
    for (cell_id, stratum_id), rows in sorted(grouped.items()):
        if len(rows) != len(EXPECTED_PAIR_IDS) or {
            str(row["pair_id"]) for row in rows
        } != set(EXPECTED_PAIR_IDS):
            raise AnalysisValidationError(
                f"stratum pair coverage is incomplete: {cell_id}/{stratum_id}"
            )
        counts = Counter(str(row["classification"]) for row in rows)
        first = rows[0]
        output.append(
            {
                "run_id": run_id,
                "cell_id": cell_id,
                "model": first["model"],
                "regime": first["regime"],
                "trajectory_checksum": first["trajectory_checksum"],
                "stratum_id": stratum_id,
                "stratum_type": first["stratum_type"],
                "sample_mode": first["sample_mode"],
                "sample_interval": first["sample_interval"],
                "classification": _worst_classification(counts),
                "pair_count": len(rows),
                "safe_pair_count": counts["safe"],
                "timing_sensitive_pair_count": counts["timing_sensitive"],
                "unsafe_pair_count": counts["unsafe"],
                "non_evaluable_pair_count": counts["non_evaluable"],
                "max_q95_absolute_shift": _max_nullable(rows, "q95_absolute_shift"),
                "max_q95_normalized_isi": _max_nullable(
                    rows, "q95_normalized_isi"
                ),
                "max_unmatched_fraction": _max_nullable(
                    rows, "unmatched_fraction"
                ),
                "max_absolute_count_change": max(
                    abs(int(row["count_change"])) for row in rows
                ),
                "max_burst_label_change_fraction": _max_nullable(
                    rows, "burst_label_change_fraction"
                ),
                "max_normalized_van_rossum_primary": _max_nullable(
                    rows, "normalized_van_rossum_primary"
                ),
            }
        )
    return output


def _aggregate_cells(
    run_id: str, pair_rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in pair_rows:
        grouped.setdefault(str(row["cell_id"]), []).append(row)
    output: list[dict[str, Any]] = []
    for cell_id in sorted(grouped):
        rows = grouped[cell_id]
        counts = Counter(str(row["classification"]) for row in rows)
        classification = _worst_classification(counts)
        dense_count = sum(row["stratum_type"] == "dense" for row in rows)
        sampled_rows = [row for row in rows if row["stratum_type"] == "sampled"]
        sampled_strata = {str(row["stratum_id"]) for row in sampled_rows}
        if dense_count != 28 or len(sampled_rows) != 28 * len(sampled_strata):
            raise AnalysisValidationError(f"flattened pair coverage is incomplete: {cell_id}")
        first = rows[0]
        output.append(
            {
                "run_id": run_id,
                "cell_id": cell_id,
                "model": first["model"],
                "regime": first["regime"],
                "trajectory_checksum": first["trajectory_checksum"],
                "classification": classification,
                "pair_row_count": len(rows),
                "dense_pair_count": dense_count,
                "sampled_strata_count": len(sampled_strata),
                "sampled_pair_count": len(sampled_rows),
                "safe_pair_count": counts["safe"],
                "timing_sensitive_pair_count": counts["timing_sensitive"],
                "unsafe_pair_count": counts["unsafe"],
                "non_evaluable_pair_count": counts["non_evaluable"],
                "max_q95_absolute_shift": _max_nullable(rows, "q95_absolute_shift"),
                "max_q95_normalized_isi": _max_nullable(rows, "q95_normalized_isi"),
                "max_unmatched_fraction": _max_nullable(rows, "unmatched_fraction"),
                "max_burst_label_change_fraction": _max_nullable(
                    rows, "burst_label_change_fraction"
                ),
                "max_normalized_van_rossum_primary": _max_nullable(
                    rows, "normalized_van_rossum_primary"
                ),
            }
        )
    return output


_PAIRWISE_LABEL_FIELDS = frozenset(
    {
        "pair_id",
        "left_convention",
        "right_convention",
        "blind_pair_id",
        "left_blind_id",
        "right_blind_id",
    }
)


def pairwise_label_invariant_signature(rows: list[dict[str, Any]]) -> str:
    """Hash row multiplicity, classifications, denominators, and estimands without labels."""

    sanitized = [
        {
            key: value
            for key, value in row.items()
            if key not in _PAIRWISE_LABEL_FIELDS
        }
        for row in rows
    ]
    ordered = sorted(sanitized, key=canonical_json_bytes)
    return checksum_bytes(canonical_json_bytes(ordered))


def _blinded_pairwise_rows(
    pair_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    mapping = deterministic_blind_mapping()
    blinded: list[dict[str, Any]] = []
    for row in pair_rows:
        left = str(row["left_convention"])
        right = str(row["right_convention"])
        if left not in mapping or right not in mapping:
            raise AnalysisValidationError("pairwise row contains an unblinded convention")
        left_blind = mapping[left]
        right_blind = mapping[right]
        blinded.append(
            {
                key: value
                for key, value in row.items()
                if key not in {"pair_id", "left_convention", "right_convention"}
            }
            | {
                "blind_pair_id": f"{left_blind}__vs__{right_blind}",
                "left_blind_id": left_blind,
                "right_blind_id": right_blind,
            }
        )
    if pairwise_label_invariant_signature(pair_rows) != pairwise_label_invariant_signature(
        blinded
    ):
        raise AnalysisValidationError("blinding changed pairwise estimands or denominators")
    return blinded, mapping


def _detection_summary(
    value: Any,
    label: str,
    *,
    convention_id: str,
) -> dict[str, Any]:
    record = _require_mapping(value, label)
    if record.get("convention_id") != convention_id:
        raise AnalysisValidationError(f"{label} convention identity mismatch")
    events = _require_list(record.get("events"), f"{label}.events")
    suppressed = _require_list(record.get("suppressed"), f"{label}.suppressed")
    event_count = _nonnegative_integer(record.get("event_count"), f"{label}.event_count")
    suppressed_count = _nonnegative_integer(
        record.get("suppressed_count"), f"{label}.suppressed_count"
    )
    if event_count != len(events) or suppressed_count != len(suppressed):
        raise AnalysisValidationError(f"{label} event count disagrees with serialized events")
    event_times: list[float] = []
    for index, event in enumerate(events):
        event_record = _require_mapping(event, f"{label}.events[{index}]")
        time = _finite_number(event_record.get("time"), f"{label}.events[{index}].time")
        assert time is not None
        event_times.append(time)
    if len(event_times) > 1 and np.any(np.diff(event_times) <= 0.0):
        raise AnalysisValidationError(f"{label} retained event times are not increasing")
    for index, event in enumerate(suppressed):
        event_record = _require_mapping(event, f"{label}.suppressed[{index}]")
        _finite_number(event_record.get("time"), f"{label}.suppressed[{index}].time")

    metadata = _require_mapping(record.get("metadata"), f"{label}.metadata")
    merge_rule = _require_mapping(metadata.get("merge_rule"), f"{label}.metadata.merge_rule")
    window = _finite_number(merge_rule.get("window"), f"{label}.merge_rule.window")
    assert window is not None
    unit = merge_rule.get("unit")
    if window < 0.0 or not isinstance(unit, str) or not unit:
        raise AnalysisValidationError(f"{label} has invalid merge metadata")
    return {
        "event_count": event_count,
        "suppressed_count": suppressed_count,
        "window": window,
        "unit": unit,
    }


def _dense_merge_sensitivity_rows(run: ValidatedRun) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    run_id = str(run.manifest["run_id"])
    for cell in run.cells:
        if "pairwise_comparisons" not in cell:
            continue
        conventions = _require_mapping(
            cell.get("conventions"), f"{cell.get('cell_id')}.conventions"
        )
        if set(conventions) != set(CONVENTION_IDS):
            raise AnalysisValidationError(
                f"{cell.get('cell_id')} dense convention inventory is incomplete"
            )
        for convention_id in CONVENTION_IDS:
            primary_record = _require_mapping(
                conventions[convention_id],
                f"{cell.get('cell_id')}.conventions.{convention_id}",
            )
            sensitivity = _require_mapping(
                primary_record.get("merge_sensitivity"),
                f"{cell.get('cell_id')}.{convention_id}.merge_sensitivity",
            )
            primary_window = _finite_number(
                sensitivity.get("primary_window"),
                f"{cell.get('cell_id')}.{convention_id}.primary_window",
            )
            assert primary_window is not None
            zero = _detection_summary(
                sensitivity.get("zero_window"),
                f"{cell.get('cell_id')}.{convention_id}.zero_window",
                convention_id=convention_id,
            )
            primary = _detection_summary(
                primary_record,
                f"{cell.get('cell_id')}.{convention_id}.primary_window_record",
                convention_id=convention_id,
            )
            doubled = _detection_summary(
                sensitivity.get("double_window"),
                f"{cell.get('cell_id')}.{convention_id}.double_window",
                convention_id=convention_id,
            )
            if not (
                np.isclose(zero["window"], 0.0, rtol=0.0, atol=1e-15)
                and np.isclose(
                    primary["window"], primary_window, rtol=0.0, atol=1e-15
                )
                and np.isclose(
                    doubled["window"],
                    2.0 * primary_window,
                    rtol=0.0,
                    atol=1e-15,
                )
                and zero["unit"] == primary["unit"] == doubled["unit"]
            ):
                raise AnalysisValidationError(
                    f"{cell.get('cell_id')}/{convention_id} merge windows are inconsistent"
                )
            rows.append(
                {
                    "run_id": run_id,
                    "cell_id": cell["cell_id"],
                    "model": cell["model"],
                    "regime": cell["regime"],
                    "trajectory_checksum": cell["trajectory_checksum"],
                    "convention_id": convention_id,
                    "time_unit": primary["unit"],
                    "zero_window": zero["window"],
                    "primary_window": primary_window,
                    "double_window": doubled["window"],
                    "zero_event_count": zero["event_count"],
                    "primary_event_count": primary["event_count"],
                    "double_event_count": doubled["event_count"],
                    "zero_suppressed_count": zero["suppressed_count"],
                    "primary_suppressed_count": primary["suppressed_count"],
                    "double_suppressed_count": doubled["suppressed_count"],
                    "primary_count_change_from_zero": (
                        primary["event_count"] - zero["event_count"]
                    ),
                    "double_count_change_from_primary": (
                        doubled["event_count"] - primary["event_count"]
                    ),
                }
            )
    return rows


def _calibration_refinement_rows(run: ValidatedRun) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    run_id = str(run.manifest["run_id"])
    confirmatory = run.manifest["run_kind"] == "confirmatory"
    configured_thresholds = (
        _require_mapping(
            run.config.get("derivative_thresholds"),
            "config.derivative_thresholds",
        )
        if confirmatory
        else {}
    )
    configured_tolerances = (
        _require_mapping(
            run.config.get("detector_tolerances"),
            "config.detector_tolerances",
        )
        if confirmatory
        else {}
    )
    for cell in run.cells:
        if "pairwise_comparisons" not in cell:
            continue
        label = str(cell["cell_id"])
        threshold = _finite_number(
            cell.get("derivative_threshold"), f"{label}.derivative_threshold"
        )
        tolerance = _finite_number(
            cell.get("detector_uncertainty"), f"{label}.detector_uncertainty"
        )
        assert threshold is not None and tolerance is not None
        if threshold <= 0.0 or tolerance < 0.0:
            raise AnalysisValidationError(f"{label} has invalid detector calibration")
        calibration = cell.get("derivative_calibration")
        if not isinstance(calibration, str) or not calibration:
            raise AnalysisValidationError(f"{label} has no derivative calibration method")
        if confirmatory:
            configured_threshold = _finite_number(
                configured_thresholds.get(label),
                f"config.derivative_thresholds.{label}",
            )
            configured_tolerance = _finite_number(
                configured_tolerances.get(label),
                f"config.detector_tolerances.{label}",
            )
            if not (
                np.isclose(threshold, configured_threshold, rtol=0.0, atol=1e-15)
                and np.isclose(tolerance, configured_tolerance, rtol=0.0, atol=1e-15)
            ):
                raise AnalysisValidationError(
                    f"{label} detector calibration differs from confirmatory config"
                )

        refinement = _require_mapping(
            cell.get("reference_refinement"), f"{label}.reference_refinement"
        )
        refinements = _nonnegative_integer(
            refinement.get("refinements"), f"{label}.reference_refinement.refinements"
        )
        method = refinement.get("method")
        reason = refinement.get("reason")
        stable = refinement.get("stable_decrease")
        accepted = refinement.get("accepted")
        if (
            refinements < 2
            or not isinstance(method, str)
            or not method
            or not isinstance(reason, str)
            or not reason
            or not isinstance(stable, bool)
            or accepted is not True
        ):
            raise AnalysisValidationError(f"{label} refinement metadata is incomplete")
        coarse = _finite_number(
            refinement.get("coarse_change"), f"{label}.reference_refinement.coarse_change"
        )
        fine = _finite_number(
            refinement.get("fine_change"), f"{label}.reference_refinement.fine_change"
        )
        error_limit = _finite_number(
            refinement.get("error_limit"), f"{label}.reference_refinement.error_limit"
        )
        assert coarse is not None and fine is not None and error_limit is not None
        if min(coarse, fine, error_limit) < 0.0:
            raise AnalysisValidationError(f"{label} refinement errors must be non-negative")
        rows.append(
            {
                "run_id": run_id,
                "cell_id": label,
                "model": cell["model"],
                "regime": cell["regime"],
                "trajectory_checksum": cell["trajectory_checksum"],
                "derivative_threshold": threshold,
                "upstroke_peak_derivative_proxy": 5.0 * threshold,
                "derivative_calibration": calibration,
                "detector_tolerance": tolerance,
                "reference_method": method,
                "reference_refinements": refinements,
                "coarse_refinement_change": coarse,
                "fine_refinement_change": fine,
                "reference_error_limit": error_limit,
                "stable_decrease": stable,
                "refinement_accepted": accepted,
                "refinement_reason": reason,
            }
        )
    return rows


def _model_summaries(
    run_id: str, cell_rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    metric_fields = (
        "max_q95_absolute_shift",
        "max_q95_normalized_isi",
        "max_unmatched_fraction",
        "max_burst_label_change_fraction",
        "max_normalized_van_rossum_primary",
    )
    by_model: dict[str, list[dict[str, Any]]] = {}
    for row in cell_rows:
        by_model.setdefault(str(row["model"]), []).append(row)
    summaries: list[dict[str, Any]] = []
    for model in sorted(by_model):
        model_rows = by_model[model]
        for field in metric_fields:
            values = np.asarray(
                [float(row[field]) for row in model_rows if row.get(field) is not None],
                dtype=float,
            )
            if len(values):
                q1, median, q3 = np.quantile(values, [0.25, 0.5, 0.75], method="linear")
                record = {
                    "median": float(median),
                    "q1": float(q1),
                    "q3": float(q3),
                    "minimum": float(np.min(values)),
                    "maximum": float(np.max(values)),
                }
            else:
                record = {
                    "median": None,
                    "q1": None,
                    "q3": None,
                    "minimum": None,
                    "maximum": None,
                }
            summaries.append(
                {
                    "run_id": run_id,
                    "model": model,
                    "metric": field,
                    "n": len(values),
                    "total_cells": len(model_rows),
                    "excluded_cells": len(model_rows) - len(values),
                    **record,
                }
            )
    return summaries


def _prc_rows(
    run_id: str, cells: tuple[dict[str, Any], ...]
) -> tuple[list[dict[str, Any]], list[ReversalCell], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    reversal_cells: list[ReversalCell] = []
    exclusions: list[dict[str, Any]] = []
    for cell in cells:
        if cell.get("control") != "shape_only_prc":
            continue
        comparison = _require_mapping(
            cell.get("comparison"), f"{cell.get('cell_id')}.comparison"
        )
        left_type = str(comparison["left_type"])
        right_type = str(comparison["right_type"])
        structural = "indeterminate" in {left_type, right_type}
        reason = "indeterminate_prc_category" if structural else None
        reversal = None if structural else bool(comparison["reversal"])
        reversal_cells.append(
            ReversalCell(
                cell_id=str(cell["cell_id"]),
                reversal=reversal,
                structural_non_evaluable=structural,
                exclusion_reason=reason,
            )
        )
        if reason is not None:
            exclusions.append(
                {
                    "run_id": run_id,
                    "family": "analytic_prc",
                    "cell_id": cell["cell_id"],
                    "reason": reason,
                }
            )
        rows.append(
            {
                "run_id": run_id,
                "cell_id": cell["cell_id"],
                "model": cell["model"],
                "regime": cell["regime"],
                "left_type": left_type,
                "right_type": right_type,
                "reversal": reversal,
                "structural_non_evaluable": structural,
                "exclusion_reason": reason,
                "error_budget": cell["error_budget"],
                "rms_difference": comparison["rms_difference"],
                "max_absolute_difference": comparison["max_absolute_difference"],
            }
        )
    return rows, reversal_cells, exclusions


def _synchrony_rows(
    run_id: str, cells: tuple[dict[str, Any], ...]
) -> tuple[list[dict[str, Any]], list[ReversalCell], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    primary_cells: list[ReversalCell] = []
    exclusions: list[dict[str, Any]] = []
    for cell in cells:
        if cell.get("model") != "synthetic_pair":
            continue
        tie_budget = float(cell["tie_budget"])
        distances_by_tau = _require_mapping(
            cell["distances"], f"{cell.get('cell_id')}.distances"
        )
        taus = _require_mapping(cell["taus"], f"{cell.get('cell_id')}.taus")
        for tau_label in ("0.02_isi", "0.05_isi", "0.10_isi"):
            distances = _require_mapping(
                distances_by_tau[tau_label],
                f"{cell.get('cell_id')}.distances.{tau_label}",
            )
            reversal, reason, peak_delta, mid_delta = _synchrony_reversal(
                distances, tie_budget
            )
            primary = tau_label == "0.05_isi"
            if primary:
                primary_cells.append(
                    ReversalCell(
                        cell_id=str(cell["cell_id"]),
                        reversal=reversal,
                        structural_non_evaluable=reason is not None,
                        exclusion_reason=reason,
                    )
                )
                if reason is not None:
                    exclusions.append(
                        {
                            "run_id": run_id,
                            "family": "synthetic_synchrony_primary",
                            "cell_id": cell["cell_id"],
                            "reason": reason,
                        }
                    )
            rows.append(
                {
                    "run_id": run_id,
                    "cell_id": cell["cell_id"],
                    "model": cell["model"],
                    "regime": cell["regime"],
                    "tau_label": tau_label,
                    "tau": taus[tau_label],
                    "is_primary": primary,
                    "peak_condition_a": distances["peak_condition_a"],
                    "peak_condition_b": distances["peak_condition_b"],
                    "mid_condition_a": distances["mid_condition_a"],
                    "mid_condition_b": distances["mid_condition_b"],
                    "peak_delta": peak_delta,
                    "mid_delta": mid_delta,
                    "ranking_reversal": reversal,
                    "structural_non_evaluable": reason is not None,
                    "exclusion_reason": reason,
                    "tie_budget": tie_budget,
                }
            )
    return rows, primary_cells, exclusions


def _fraction_row(
    *,
    run_id: str,
    family: str,
    scope: str,
    outcome: str,
    numerator: int,
    denominator: int,
    total_units: int,
    structural_non_evaluable: int = 0,
    include_wilson: bool = False,
) -> dict[str, Any]:
    if numerator < 0 or denominator < 0 or numerator > denominator:
        raise AnalysisValidationError(f"invalid exact count for {family}/{scope}/{outcome}")
    interval = wilson_interval(numerator, denominator) if include_wilson and denominator else None
    return {
        "run_id": run_id,
        "family": family,
        "scope": scope,
        "outcome": outcome,
        "numerator": numerator,
        "denominator": denominator,
        "total_units": total_units,
        "structural_non_evaluable": structural_non_evaluable,
        "fraction": numerator / denominator if denominator else None,
        "wilson_95_lower": interval.lower if interval is not None else None,
        "wilson_95_upper": interval.upper if interval is not None else None,
    }


def _reversal_fraction_row(
    run_id: str,
    family: str,
    cells: list[ReversalCell],
) -> dict[str, Any]:
    if not cells:
        return _fraction_row(
            run_id=run_id,
            family=family,
            scope="all",
            outcome="reversal",
            numerator=0,
            denominator=0,
            total_units=0,
        )
    summary = summarize_reversals(cells)
    return _fraction_row(
        run_id=run_id,
        family=family,
        scope="all",
        outcome="reversal",
        numerator=summary.numerator,
        denominator=summary.denominator,
        total_units=summary.total_cells,
        structural_non_evaluable=summary.structural_non_evaluable,
        include_wilson=True,
    )


def _exact_counts(
    run_id: str,
    pair_rows: list[dict[str, Any]],
    cell_rows: list[dict[str, Any]],
    prc_reversals: list[ReversalCell],
    synchrony_reversals: list[ReversalCell],
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    groups: list[tuple[str, list[dict[str, Any]]]] = [("all", cell_rows)]
    for model in sorted({str(row["model"]) for row in cell_rows}):
        groups.append((model, [row for row in cell_rows if row["model"] == model]))
    for scope, rows in groups:
        evaluable = [
            row
            for row in rows
            if row["classification"] in {"safe", "timing_sensitive", "unsafe"}
        ]
        structural = len(rows) - len(evaluable)
        unsafe = sum(row["classification"] == "unsafe" for row in evaluable)
        output.append(
            _fraction_row(
                run_id=run_id,
                family="standard_cells",
                scope=scope,
                outcome="unsafe",
                numerator=unsafe,
                denominator=len(evaluable),
                total_units=len(rows),
                structural_non_evaluable=structural,
                include_wilson=True,
            )
        )
        for classification in ("safe", "timing_sensitive", "unsafe", "non_evaluable"):
            output.append(
                _fraction_row(
                    run_id=run_id,
                    family="standard_cells",
                    scope=scope,
                    outcome=f"classification_{classification}",
                    numerator=sum(row["classification"] == classification for row in rows),
                    denominator=len(rows),
                    total_units=len(rows),
                )
            )

    dense_rows = sum(row["stratum_type"] == "dense" for row in pair_rows)
    sampled_rows = sum(row["stratum_type"] == "sampled" for row in pair_rows)
    sampled_strata = {
        (str(row["cell_id"]), str(row["stratum_id"]))
        for row in pair_rows
        if row["stratum_type"] == "sampled"
    }
    output.extend(
        [
            _fraction_row(
                run_id=run_id,
                family="pair_coverage",
                scope="dense",
                outcome="indexed_legitimate_pairs",
                numerator=dense_rows,
                denominator=28 * len(cell_rows),
                total_units=28 * len(cell_rows),
            ),
            _fraction_row(
                run_id=run_id,
                family="pair_coverage",
                scope="sampled",
                outcome="indexed_legitimate_pairs",
                numerator=sampled_rows,
                denominator=28 * len(sampled_strata),
                total_units=28 * len(sampled_strata),
            ),
            _reversal_fraction_row(run_id, "analytic_prc", prc_reversals),
            _reversal_fraction_row(
                run_id, "synthetic_synchrony_primary", synchrony_reversals
            ),
        ]
    )
    return output


def _bootstrap_tables(
    run_id: str,
    cell_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    specifications = (
        (
            "unsafe_fraction",
            "proportion",
            lambda row: (
                None
                if row["classification"] == "non_evaluable"
                else float(row["classification"] == "unsafe")
            ),
        ),
        (
            "max_q95_normalized_isi",
            "median",
            lambda row: row["max_q95_normalized_isi"],
        ),
        (
            "max_unmatched_fraction",
            "median",
            lambda row: row["max_unmatched_fraction"],
        ),
        (
            "max_burst_label_change_fraction",
            "median",
            lambda row: row["max_burst_label_change_fraction"],
        ),
        (
            "max_normalized_van_rossum_primary",
            "median",
            lambda row: row["max_normalized_van_rossum_primary"],
        ),
    )
    intervals: list[dict[str, Any]] = []
    lomo: list[dict[str, Any]] = []
    for metric, estimand, extractor in specifications:
        units: list[UnitEstimate] = []
        for row in cell_rows:
            value = extractor(row)
            if value is None:
                continue
            units.append(
                UnitEstimate(
                    trajectory_id=str(row["trajectory_checksum"]),
                    regime_id=str(row["regime"]),
                    model_id=str(row["model"]),
                    stratum=str(row["model"]),
                    value=float(value),
                )
            )
        if not units:
            intervals.append(
                {
                    "run_id": run_id,
                    "metric": metric,
                    "estimand": estimand,
                    "unit_count": 0,
                    "excluded_units": len(cell_rows),
                    "point_estimate": None,
                    "lower": None,
                    "upper": None,
                    "draws": BOOTSTRAP_DRAWS,
                    "seed": BOOTSTRAP_SEED,
                    "resampling_unit": "trajectory_regime_unit",
                    "strata": [],
                    "units_per_stratum": {},
                }
            )
            continue
        interval = stratified_bootstrap(
            units,
            estimand,
            draws=BOOTSTRAP_DRAWS,
            seed=BOOTSTRAP_SEED,
        )
        intervals.append(
            {
                "run_id": run_id,
                "metric": metric,
                "estimand": estimand,
                "unit_count": len(units),
                "excluded_units": len(cell_rows) - len(units),
                "point_estimate": interval.point_estimate,
                "lower": interval.lower,
                "upper": interval.upper,
                "draws": interval.draws,
                "seed": interval.seed,
                "resampling_unit": interval.resampling_unit,
                "strata": list(interval.strata),
                "units_per_stratum": interval.units_per_stratum,
            }
        )
        if len({unit.model_id for unit in units}) >= 2:
            for summary in leave_one_model_out(units, estimand):
                lomo.append(
                    {
                        "run_id": run_id,
                        "metric": metric,
                        "estimand": estimand,
                        "omitted_model": summary.omitted_model,
                        "estimate": summary.estimate,
                        "units_retained": summary.units_retained,
                    }
                )
    return intervals, lomo


def build_analysis_tables(run: ValidatedRun) -> dict[str, list[dict[str, Any]]]:
    """Build all tables from a previously validated immutable run."""

    run_id = str(run.manifest["run_id"])
    pair_rows, matcher_rows = _flatten_standard_cells(run)
    stratum_rows = _aggregate_strata(run_id, pair_rows)
    cell_rows = _aggregate_cells(run_id, pair_rows)
    blinded_rows, _ = _blinded_pairwise_rows(pair_rows)
    expected_strata = sum(
        1 + len(_require_mapping(cell.get("sampling_strata"), "sampling_strata"))
        for cell in run.cells
        if "pairwise_comparisons" in cell
    )
    if len(stratum_rows) != expected_strata:
        raise AnalysisValidationError(
            f"operating-stratum coverage mismatch: {len(stratum_rows)} != {expected_strata}"
        )
    prc_rows, prc_reversals, prc_exclusions = _prc_rows(run_id, run.cells)
    synchrony_rows, synchrony_reversals, synchrony_exclusions = _synchrony_rows(
        run_id, run.cells
    )
    exact_counts = _exact_counts(
        run_id,
        pair_rows,
        cell_rows,
        prc_reversals,
        synchrony_reversals,
    )
    bootstrap, lomo = _bootstrap_tables(run_id, cell_rows)
    exclusions = [
        *prc_exclusions,
        *synchrony_exclusions,
        *[
            {
                "run_id": run_id,
                "family": "standard_cells",
                "cell_id": row["cell_id"],
                "reason": "one_or_more_legitimate_pairs_non_evaluable",
            }
            for row in cell_rows
            if row["classification"] == "non_evaluable"
        ],
    ]
    return {
        "pairwise_comparisons": pair_rows,
        "blinded_pairwise_comparisons": blinded_rows,
        "matching_sensitivity": matcher_rows,
        "stratum_classifications": stratum_rows,
        "cell_classifications": cell_rows,
        "dense_merge_sensitivity": _dense_merge_sensitivity_rows(run),
        "calibration_refinement": _calibration_refinement_rows(run),
        "model_stratified_summary": _model_summaries(run_id, cell_rows),
        "exact_counts": exact_counts,
        "bootstrap_intervals": bootstrap,
        "leave_one_model_out": lomo,
        "analytic_prc_controls": prc_rows,
        "synthetic_synchrony_controls": synchrony_rows,
        "exclusions": sorted(
            exclusions,
            key=lambda row: (row["family"], row["cell_id"], row["reason"]),
        ),
    }


TABLE_COLUMNS = {
    "pairwise_comparisons": PAIRWISE_COLUMNS,
    "blinded_pairwise_comparisons": BLINDED_PAIRWISE_COLUMNS,
    "matching_sensitivity": MATCHER_SENSITIVITY_COLUMNS,
    "stratum_classifications": STRATUM_COLUMNS,
    "cell_classifications": CELL_COLUMNS,
    "dense_merge_sensitivity": MERGE_SENSITIVITY_COLUMNS,
    "calibration_refinement": CALIBRATION_REFINEMENT_COLUMNS,
    "model_stratified_summary": MODEL_SUMMARY_COLUMNS,
    "exact_counts": EXACT_COUNT_COLUMNS,
    "bootstrap_intervals": BOOTSTRAP_COLUMNS,
    "leave_one_model_out": LOMO_COLUMNS,
    "analytic_prc_controls": PRC_COLUMNS,
    "synthetic_synchrony_controls": SYNCHRONY_COLUMNS,
    "exclusions": EXCLUSION_COLUMNS,
}


def _csv_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        if not np.isfinite(value):
            raise AnalysisValidationError("non-finite value cannot be written to a table")
        return format(value, ".17g")
    if isinstance(value, (list, dict)):
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    return str(value)


def _write_csv(path: Path, columns: tuple[str, ...], rows: list[dict[str, Any]]) -> None:
    try:
        with path.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=columns,
                extrasaction="raise",
                lineterminator="\n",
            )
            writer.writeheader()
            for row in rows:
                writer.writerow({column: _csv_value(row.get(column)) for column in columns})
            stream.flush()
            os.fsync(stream.fileno())
    except FileExistsError:
        raise AnalysisValidationError(f"derived table already exists: {path}") from None


def _write_json(path: Path, value: Any) -> None:
    payload = canonical_json_bytes(value)
    try:
        with path.open("xb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
    except FileExistsError:
        raise AnalysisValidationError(f"derived table already exists: {path}") from None


def write_analysis_tables(
    run: ValidatedRun,
    tables: dict[str, list[dict[str, Any]]],
    derived_directory: str | Path,
    *,
    analysis_provenance: dict[str, Any],
) -> Path:
    """Write immutable canonical CSV/JSON outputs and their checksum manifest."""

    destination = Path(derived_directory).resolve()
    if destination.exists() and any(destination.iterdir()):
        raise AnalysisValidationError(f"derived directory is not empty: {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    for table_name, columns in TABLE_COLUMNS.items():
        _write_csv(destination / f"{table_name}.csv", columns, tables[table_name])
    blind_mapping = deterministic_blind_mapping()
    blind_mapping_sha256 = checksum_bytes(
        json.dumps(
            blind_mapping,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
    )
    pairwise_invariant_sha256 = pairwise_label_invariant_signature(
        tables["pairwise_comparisons"]
    )
    blinded_invariant_sha256 = pairwise_label_invariant_signature(
        tables["blinded_pairwise_comparisons"]
    )
    if pairwise_invariant_sha256 != blinded_invariant_sha256:
        raise AnalysisValidationError("blinded pairwise output failed invariance validation")
    table_bundle = {
        "schema_version": ANALYSIS_SCHEMA_VERSION,
        "run_id": run.manifest["run_id"],
        "source_manifest_sha256": run.manifest_sha256,
        "definitions": {
            "classification_priority": [
                "unsafe",
                "non_evaluable",
                "timing_sensitive",
                "safe",
            ],
            "cell_grain": "trajectory_regime_unit",
            "cell_envelope": "worst_across_dense_and_sampled_legitimate_pairs",
            "stratum_grain": "trajectory_regime_operating_stratum",
            "stratum_envelope": "worst_across_28_legitimate_pairs",
            "legitimate_pairs_per_stratum": 28,
            "matcher_sensitivity_isi_fraction": MATCHER_SENSITIVITY_ISI_FRACTION,
            "merge_sensitivity_windows": ["zero", "primary", "double"],
            "upstroke_peak_derivative_proxy": "5 * frozen_derivative_threshold",
            "blinding_seed": BLINDING_SEED,
            "blinding_method": "sha256_rank_of_seed_pipe_id_then_K01_through_K08",
            "blind_mapping_sha256": blind_mapping_sha256,
            "pairwise_label_invariant_sha256": pairwise_invariant_sha256,
            "bootstrap_draws": BOOTSTRAP_DRAWS,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_stratum": "model",
        },
        "tables": tables,
    }
    _write_json(destination / "analysis_tables.json", table_bundle)
    output_checksums = {
        path.name: checksum_file(path)
        for path in sorted(destination.iterdir(), key=lambda item: item.name)
        if path.is_file()
    }
    analysis_manifest = {
        "schema_version": ANALYSIS_SCHEMA_VERSION,
        "run_id": run.manifest["run_id"],
        "source_manifest_sha256": run.manifest_sha256,
        "source_code_commit": run.manifest["code_commit"],
        "source_run_code_commit": run.manifest["code_commit"],
        "source_config_sha256": run.manifest["config_sha256"],
        "source_environment_sha256": run.manifest["environment_sha256"],
        "analysis_code_commit": analysis_provenance["analysis_code_commit"],
        "analysis_start_git_dirty": analysis_provenance[
            "analysis_start_git_dirty"
        ],
        "analysis_environment": analysis_provenance["analysis_environment"],
        "analysis_environment_sha256": analysis_provenance[
            "analysis_environment_sha256"
        ],
        "blinding_seed": BLINDING_SEED,
        "blind_mapping_sha256": blind_mapping_sha256,
        "pairwise_label_invariant_sha256": pairwise_invariant_sha256,
        "output_checksums": output_checksums,
        "table_row_counts": {
            name: len(rows) for name, rows in sorted(tables.items())
        },
        "bootstrap_draws": BOOTSTRAP_DRAWS,
        "bootstrap_seed": BOOTSTRAP_SEED,
    }
    analysis_manifest_path = destination / "analysis_manifest.json"
    _write_json(analysis_manifest_path, analysis_manifest)
    return analysis_manifest_path


def analyze_run(
    manifest_path: str | Path,
    derived_directory: str | Path,
    *,
    repository_root: str | Path,
) -> Path:
    """Validate, analyze, and write one complete run without mutating raw data."""

    analysis_provenance = capture_analysis_provenance(repository_root)
    run = validate_completed_run(manifest_path, repository_root=repository_root)
    tables = build_analysis_tables(run)
    return write_analysis_tables(
        run,
        tables,
        derived_directory,
        analysis_provenance=analysis_provenance,
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="analyze_run",
        description="Validate and derive canonical tables from one completed spikebias run.",
    )
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--derived-dir", required=True, type=Path)
    parser.add_argument("--repository-root", type=Path, default=Path.cwd())
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    try:
        output = analyze_run(
            arguments.manifest,
            arguments.derived_dir,
            repository_root=arguments.repository_root,
        )
    except (AnalysisValidationError, OSError, ValueError) as error:
        print(f"analyze_run: {type(error).__name__}: {error}", file=__import__("sys").stderr)
        return 2
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
