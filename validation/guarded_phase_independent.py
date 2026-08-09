"""Independent PA-001A/PA-002 guarded grid-phase reconstruction.

This implementation intentionally uses only the frozen dense-trajectory builders,
sampling, event detection, and matching APIs. It does not import another guarded
grid-phase implementation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import asdict
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from spikebias.controls import analytic_controls
from spikebias.events import CONVENTION_IDS, DetectedEvent, detect_events
from spikebias.matching import match_events
from spikebias.runner import _model_trajectory
from spikebias.sampling import SampledTrace, sample_trajectory

ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "confirmatory-20260729T231645.375807Z"
DEFAULT_RAW_MANIFEST = ROOT / "results" / "raw" / RUN_ID / "manifest.json"
DEFAULT_CONFIG = ROOT / "configs" / "confirmatory.yaml"
DEFAULT_MODELS = (
    ROOT / "configs" / "frozen" / "confirmatory-20260729" / "models.yaml"
)
DEFAULT_OUTPUT_DIR = ROOT / "results" / "robustness" / "grid-phase-guarded-independent"

PHASE_FRACTIONS = tuple(index / 8.0 for index in range(8))
CANONICAL_CELLS = (
    "hindmarsh_rose:bursting",
    "hodgkin_huxley:near_threshold",
    "hodgkin_huxley:tonic",
    "izhikevich:regular_spiking",
    "morris_lecar:near_threshold",
    "morris_lecar:tonic",
)
SUPPORT_POLICY = "guarded_common_evaluation_after_detection"
EDGE_POLICY = "retain_full_detection_context_then_half_open_evaluation"
EVALUATION_INCLUSION = "left_closed_right_open"
ARTIFACT_STATUS = "POST_AUDIT_ROBUSTNESS"
PHASE_REQUIRED_FIELDS = (
    "sampling_support_start",
    "sampling_support_stop",
    "filter_guard_width",
    "detection_support_start",
    "detection_support_stop",
    "evaluation_start",
    "evaluation_stop",
    "detector_context_guard",
    "merge_window",
    "support_policy",
    "edge_policy",
    "evaluation_inclusion",
    "grid_phase_fraction",
    "grid_origin_offset",
)


class GuardedPhaseError(RuntimeError):
    """Raised when an immutable input or PA-001A/PA-002 invariant fails."""


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_json_bytes(value: Any) -> bytes:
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


def _pretty_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)
        + "\n"
    ).encode("utf-8")


def _jsonl_bytes(records: Iterable[dict[str, Any]]) -> bytes:
    return b"".join(_canonical_json_bytes(record) for record in records)


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise GuardedPhaseError(f"{path} must contain a JSON object")
    return value


def _load_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise GuardedPhaseError(f"{path} must contain a YAML mapping")
    return value


def _resolve_inside(root: Path, relative: Any, label: str) -> Path:
    if not isinstance(relative, str) or not relative:
        raise GuardedPhaseError(f"{label} must be a non-empty relative path")
    relative_path = Path(relative)
    if relative_path.is_absolute():
        raise GuardedPhaseError(f"{label} must be relative")
    resolved_root = root.resolve()
    candidate = (resolved_root / relative_path).resolve()
    try:
        candidate.relative_to(resolved_root)
    except ValueError as exc:
        raise GuardedPhaseError(f"{label} escapes its declared root") from exc
    return candidate


def _write_new(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("xb") as handle:
            handle.write(payload)
            handle.flush()
    except FileExistsError:
        raise GuardedPhaseError(f"refusing to overwrite output: {path}") from None


def _record_checksum(record: dict[str, Any]) -> str:
    return _sha256_bytes(_canonical_json_bytes(record))


def _with_checksum(record: dict[str, Any], field: str) -> dict[str, Any]:
    if field in record:
        raise GuardedPhaseError(f"checksum field already present: {field}")
    return {**record, field: _record_checksum(record)}


def _validate_raw_inputs(
    raw_manifest_path: Path,
    config_path: Path,
    models_path: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, str]]:
    raw_manifest_path = raw_manifest_path.resolve(strict=True)
    config_path = config_path.resolve(strict=True)
    models_path = models_path.resolve(strict=True)
    manifest = _load_json(raw_manifest_path)
    if manifest.get("run_id") != RUN_ID or manifest.get("status") != "complete":
        raise GuardedPhaseError("raw manifest is not the frozen complete confirmatory run")
    raw_dir = raw_manifest_path.parent
    checksums = manifest.get("artifact_checksums")
    if not isinstance(checksums, dict) or not checksums:
        raise GuardedPhaseError("raw manifest lacks artifact checksums")
    for relative, expected in sorted(checksums.items()):
        artifact = _resolve_inside(raw_dir, relative, "raw artifact path")
        if not artifact.is_file() or _sha256_file(artifact) != expected:
            raise GuardedPhaseError(f"raw artifact checksum mismatch: {relative}")
    input_checksums = manifest.get("input_checksums")
    if not isinstance(input_checksums, dict):
        raise GuardedPhaseError("raw manifest lacks input checksums")
    if _sha256_file(config_path) != input_checksums.get("run_config"):
        raise GuardedPhaseError("confirmatory configuration checksum mismatch")
    if _sha256_file(models_path) != input_checksums.get("models_config"):
        raise GuardedPhaseError("models configuration checksum mismatch")
    config = _load_yaml(config_path)
    models = _load_yaml(models_path)
    if tuple(config.get("conventions", ())) != CONVENTION_IDS:
        raise GuardedPhaseError("frozen event-convention order has drifted")
    inputs = {
        raw_manifest_path.relative_to(ROOT).as_posix(): _sha256_file(raw_manifest_path),
        config_path.relative_to(ROOT).as_posix(): _sha256_file(config_path),
        models_path.relative_to(ROOT).as_posix(): _sha256_file(models_path),
        "governance/PROTOCOL_AMENDMENTS.md": _sha256_file(
            ROOT / "governance" / "PROTOCOL_AMENDMENTS.md"
        ),
    }
    return manifest, config, models, inputs


def _cell_artifact_path(raw_dir: Path, manifest: dict[str, Any], cell_id: str) -> Path:
    ledger = manifest.get("cell_ledger")
    if not isinstance(ledger, list):
        raise GuardedPhaseError("raw manifest cell ledger is missing")
    matches = [row for row in ledger if isinstance(row, dict) and row.get("cell_id") == cell_id]
    if len(matches) != 1 or matches[0].get("status") != "complete":
        raise GuardedPhaseError(f"canonical cell is not complete: {cell_id}")
    return _resolve_inside(raw_dir, matches[0].get("artifact_path"), "cell artifact path")


def _reconstruct_trajectory(
    cell_id: str,
    model_spec: dict[str, Any],
    expected_checksum: str,
) -> Any:
    model, regime = cell_id.split(":", 1)
    if model == "analytic":
        trajectory = analytic_controls()[regime].trajectory
    else:
        trajectory = _model_trajectory(model, regime, model_spec, refinement_level=0)
    if trajectory.checksum != expected_checksum:
        raise GuardedPhaseError(
            f"dense trajectory checksum mismatch for {cell_id}: "
            f"{trajectory.checksum} != {expected_checksum}"
        )
    return trajectory


def _maximum_anchor_isi(anchor_times: np.ndarray) -> float:
    if len(anchor_times) < 2:
        raise GuardedPhaseError("fewer than two merged dense voltage-peak anchors")
    differences = np.diff(np.asarray(anchor_times, dtype=float))
    positive = differences[differences > 0.0]
    if len(positive) != len(differences):
        raise GuardedPhaseError("dense voltage-peak anchor times are not strictly increasing")
    maximum = float(np.max(positive))
    if not np.isfinite(maximum) or maximum <= 0.0:
        raise GuardedPhaseError("maximum reference ISI is not finite and positive")
    return maximum


def _phase_context(
    sampled: SampledTrace,
    *,
    evaluation_start: float,
    evaluation_stop: float,
    detector_context_guard: float,
    merge_window: float,
) -> dict[str, Any]:
    support_start = float(sampled.trajectory.t[0])
    support_stop = float(sampled.trajectory.t[-1])
    context = {
        "sampling_support_start": support_start,
        "sampling_support_stop": support_stop,
        "filter_guard_width": float(sampled.guard_interval),
        "detection_support_start": support_start,
        "detection_support_stop": support_stop,
        "evaluation_start": evaluation_start,
        "evaluation_stop": evaluation_stop,
        "detector_context_guard": detector_context_guard,
        "merge_window": merge_window,
        "support_policy": SUPPORT_POLICY,
        "edge_policy": EDGE_POLICY,
        "evaluation_inclusion": EVALUATION_INCLUSION,
        "grid_phase_fraction": float(sampled.grid_phase_fraction),
        "grid_origin_offset": float(sampled.grid_phase_fraction * sampled.target_dt),
    }
    if tuple(field for field in PHASE_REQUIRED_FIELDS if field not in context):
        raise GuardedPhaseError("phase record is missing a frozen support field")
    return context


def _guarded_interval(
    sampled_phases: tuple[SampledTrace, ...],
    *,
    interval: float,
    merge_window: float,
    maximum_reference_isi: float,
) -> tuple[float, float, float, float, float]:
    if len(sampled_phases) != len(PHASE_FRACTIONS):
        raise GuardedPhaseError("exactly eight phase-specific traces are required")
    common_start = max(float(sampled.trajectory.t[0]) for sampled in sampled_phases)
    common_stop = min(float(sampled.trajectory.t[-1]) for sampled in sampled_phases)
    guard = max(2.0 * interval, merge_window, maximum_reference_isi)
    evaluation_start = common_start + guard
    evaluation_stop = common_stop - guard
    duration = evaluation_stop - evaluation_start
    if not np.isfinite(duration) or duration < maximum_reference_isi:
        raise GuardedPhaseError(
            "guarded evaluation interval is shorter than max_reference_isi: "
            f"duration={duration!r}, max_reference_isi={maximum_reference_isi!r}"
        )
    return common_start, common_stop, evaluation_start, evaluation_stop, guard


def _retain_half_open(
    events: tuple[DetectedEvent, ...],
    start: float,
    stop: float,
) -> tuple[DetectedEvent, ...]:
    return tuple(event for event in events if start <= event.time < stop)


def _event_record(
    *,
    cell_id: str,
    mode: str,
    interval: float,
    convention: str,
    phase_context: dict[str, Any],
    full_detection: Any,
    retained_events: tuple[DetectedEvent, ...],
    maximum_reference_isi: float,
) -> dict[str, Any]:
    model, regime = cell_id.split(":", 1)
    record = {
        "schema_version": 1,
        "artifact_status": ARTIFACT_STATUS,
        "post_hoc": True,
        "protocol": "PA-001A_as_clarified_by_PA-002",
        "implementation": "independent",
        "scope": "canonical",
        "cell_id": cell_id,
        "model": model,
        "regime": regime,
        "sample_mode": mode,
        "sample_interval": interval,
        "convention_id": convention,
        **phase_context,
        "maximum_reference_isi": maximum_reference_isi,
        "full_detection_event_count": len(full_detection.events),
        "full_detection_suppressed_count": len(full_detection.suppressed),
        "retained_event_count": len(retained_events),
        "retained_events": [asdict(event) for event in retained_events],
    }
    return _with_checksum(record, "event_set_sha256")


def _pair_core(
    *,
    cell_id: str,
    mode: str,
    interval: float,
    left: str,
    right: str,
    phase_context: dict[str, Any],
    left_record: dict[str, Any],
    right_record: dict[str, Any],
    reference_median_isi: float,
    maximum_reference_isi: float,
) -> dict[str, Any]:
    left_times = np.asarray(
        [event["time"] for event in left_record["retained_events"]], dtype=float
    )
    right_times = np.asarray(
        [event["time"] for event in right_record["retained_events"]], dtype=float
    )
    match = match_events(
        left_times,
        right_times,
        reference_median_isi=reference_median_isi,
        cost_scale_fraction=0.25,
    )
    shifts = np.asarray(
        [abs(float(row.right_time) - float(row.left_time)) for row in match.matched],
        dtype=float,
    )
    q95 = float(np.percentile(shifts, 95)) if len(shifts) else None
    unmatched_fraction = float(match.unmatched_fraction)
    if unmatched_fraction > 0.0:
        classification = "unsafe"
        reason = "unmatched_or_count_difference"
    elif q95 is None:
        classification = "non_evaluable"
        reason = "no_matched_events"
    elif q95 > 0.005 * reference_median_isi:
        classification = "timing_sensitive"
        reason = "frozen_materiality_rule"
    else:
        classification = "safe"
        reason = "frozen_materiality_rule"
    model, regime = cell_id.split(":", 1)
    return {
        "schema_version": 1,
        "artifact_status": ARTIFACT_STATUS,
        "post_hoc": True,
        "protocol": "PA-001A_as_clarified_by_PA-002",
        "implementation": "independent",
        "scope": "canonical",
        "cell_id": cell_id,
        "model": model,
        "regime": regime,
        "sample_mode": mode,
        "sample_interval": interval,
        "pair_id": f"{left}__vs__{right}",
        "left_convention": left,
        "right_convention": right,
        **phase_context,
        "maximum_reference_isi": maximum_reference_isi,
        "reference_median_isi": reference_median_isi,
        "evaluation_duration": float(
            phase_context["evaluation_stop"] - phase_context["evaluation_start"]
        ),
        "left_event_set_sha256": left_record["event_set_sha256"],
        "right_event_set_sha256": right_record["event_set_sha256"],
        "left_count": len(left_times),
        "right_count": len(right_times),
        "matched_pairs": len(match.matched),
        "unmatched_fraction": unmatched_fraction,
        "q95_absolute_shift": q95,
        "q95_normalized_isi": (
            None if q95 is None else float(q95 / reference_median_isi)
        ),
        "classification": classification,
        "classification_reason": reason,
    }


def _validate_record_contract(
    event_records: list[dict[str, Any]],
    pair_rows: list[dict[str, Any]],
) -> None:
    for record in (*event_records, *pair_rows):
        missing = [field for field in PHASE_REQUIRED_FIELDS if field not in record]
        if missing:
            raise GuardedPhaseError(f"record lacks required PA-001A fields: {missing}")
        if record["support_policy"] != SUPPORT_POLICY:
            raise GuardedPhaseError("support policy label drift")
        if record["edge_policy"] != EDGE_POLICY:
            raise GuardedPhaseError("edge policy label drift")
        if record["evaluation_inclusion"] != EVALUATION_INCLUSION:
            raise GuardedPhaseError("evaluation inclusion label drift")
    for record in event_records:
        checksum = record["event_set_sha256"]
        core = {key: value for key, value in record.items() if key != "event_set_sha256"}
        if checksum != _record_checksum(core):
            raise GuardedPhaseError("event-set record checksum mismatch")
    for row in pair_rows:
        checksum = row["pair_row_sha256"]
        core = {key: value for key, value in row.items() if key != "pair_row_sha256"}
        if checksum != _record_checksum(core):
            raise GuardedPhaseError("pair-row checksum mismatch")


def run_audit(
    *,
    raw_manifest_path: Path = DEFAULT_RAW_MANIFEST,
    config_path: Path = DEFAULT_CONFIG,
    models_path: Path = DEFAULT_MODELS,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], dict[str, str]]:
    manifest, config, model_spec, input_checksums = _validate_raw_inputs(
        raw_manifest_path, config_path, models_path
    )
    raw_dir = raw_manifest_path.resolve().parent
    trajectory_checksums = manifest.get("trajectory_checksums")
    if not isinstance(trajectory_checksums, dict):
        raise GuardedPhaseError("raw manifest lacks trajectory checksums")

    event_records: list[dict[str, Any]] = []
    provisional_pair_rows: list[dict[str, Any]] = []
    invalid_cells: list[dict[str, str]] = []
    invalid_strata: list[dict[str, str]] = []
    cell_maximum_reference_isi: dict[str, float] = {}

    for cell_id in CANONICAL_CELLS:
        expected_checksum = trajectory_checksums.get(cell_id)
        if not isinstance(expected_checksum, str):
            raise GuardedPhaseError(f"raw manifest omits canonical trajectory: {cell_id}")
        trajectory = _reconstruct_trajectory(cell_id, model_spec, expected_checksum)
        artifact_path = _cell_artifact_path(raw_dir, manifest, cell_id)
        artifact = _load_json(artifact_path)
        if artifact.get("trajectory_checksum") != trajectory.checksum:
            raise GuardedPhaseError(f"cell artifact trajectory mismatch: {cell_id}")
        derivative_threshold = float(artifact["derivative_threshold"])
        detector_uncertainty = float(artifact["detector_uncertainty"])
        reference_median_isi = float(artifact["reference_median_isi"])
        merge_window = 2.0 if trajectory.time_unit == "model_time" else 1.0
        dense_anchors = detect_events(
            trajectory,
            "vpeak_quadratic",
            derivative_threshold=derivative_threshold,
            merge_window=merge_window,
            uncertainty=detector_uncertainty,
        )
        try:
            maximum_reference_isi = _maximum_anchor_isi(dense_anchors.times)
        except GuardedPhaseError as exc:
            invalid_cells.append({"cell_id": cell_id, "reason": str(exc)})
            continue
        cell_maximum_reference_isi[cell_id] = maximum_reference_isi
        interval_key = (
            "sample_intervals_model_time"
            if trajectory.time_unit == "model_time"
            else "sample_intervals_physical_ms"
        )
        intervals = tuple(float(value) for value in config[interval_key])
        modes = tuple(str(value) for value in config["sample_modes"])
        for mode in modes:
            for interval in intervals:
                try:
                    sampled_phases = tuple(
                        sample_trajectory(
                            trajectory,
                            interval,
                            mode=mode,
                            grid_phase_fraction=phase,
                        )
                        for phase in PHASE_FRACTIONS
                    )
                    _, _, evaluation_start, evaluation_stop, guard = _guarded_interval(
                        sampled_phases,
                        interval=interval,
                        merge_window=merge_window,
                        maximum_reference_isi=maximum_reference_isi,
                    )
                except (GuardedPhaseError, ValueError) as exc:
                    invalid_strata.append(
                        {
                            "cell_id": cell_id,
                            "sample_mode": mode,
                            "sample_interval": format(interval, ".17g"),
                            "reason": str(exc),
                        }
                    )
                    continue
                for sampled in sampled_phases:
                    context = _phase_context(
                        sampled,
                        evaluation_start=evaluation_start,
                        evaluation_stop=evaluation_stop,
                        detector_context_guard=guard,
                        merge_window=merge_window,
                    )
                    by_convention: dict[str, dict[str, Any]] = {}
                    for convention in CONVENTION_IDS:
                        full_detection = detect_events(
                            sampled.trajectory,
                            convention,
                            derivative_threshold=derivative_threshold,
                            merge_window=merge_window,
                            uncertainty=detector_uncertainty,
                        )
                        retained = _retain_half_open(
                            full_detection.events, evaluation_start, evaluation_stop
                        )
                        record = _event_record(
                            cell_id=cell_id,
                            mode=mode,
                            interval=interval,
                            convention=convention,
                            phase_context=context,
                            full_detection=full_detection,
                            retained_events=retained,
                            maximum_reference_isi=maximum_reference_isi,
                        )
                        event_records.append(record)
                        by_convention[convention] = record
                    for left, right in combinations(CONVENTION_IDS, 2):
                        provisional_pair_rows.append(
                            _pair_core(
                                cell_id=cell_id,
                                mode=mode,
                                interval=interval,
                                left=left,
                                right=right,
                                phase_context=context,
                                left_record=by_convention[left],
                                right_record=by_convention[right],
                                reference_median_isi=reference_median_isi,
                                maximum_reference_isi=maximum_reference_isi,
                            )
                        )

    classifications_by_base: dict[tuple[str, str, float, str], set[str]] = defaultdict(set)
    for row in provisional_pair_rows:
        base = (
            row["cell_id"],
            row["sample_mode"],
            row["sample_interval"],
            row["pair_id"],
        )
        classifications_by_base[base].add(row["classification"])
    pair_rows = []
    for row in provisional_pair_rows:
        base = (
            row["cell_id"],
            row["sample_mode"],
            row["sample_interval"],
            row["pair_id"],
        )
        pair_rows.append(
            _with_checksum(
                {
                    **row,
                    "base_row_changes_across_phases": (
                        len(classifications_by_base[base]) > 1
                    ),
                },
                "pair_row_sha256",
            )
        )

    _validate_record_contract(event_records, pair_rows)
    event_sets_payload = _jsonl_bytes(event_records)
    pair_rows_payload = _jsonl_bytes(pair_rows)
    classifications = Counter(row["classification"] for row in pair_rows)
    changed_by_cell: dict[str, Counter[str]] = defaultdict(Counter)
    for base, values in classifications_by_base.items():
        changed_by_cell[base[0]]["total"] += 1
        changed_by_cell[base[0]]["changed"] += int(len(values) > 1)
    summary_core = {
        "schema_version": 1,
        "artifact_status": ARTIFACT_STATUS,
        "post_hoc": True,
        "protocol": "PA-001A_as_clarified_by_PA-002",
        "implementation": "independent",
        "input_run_id": manifest["run_id"],
        "phase_fractions": list(PHASE_FRACTIONS),
        "support_policy": SUPPORT_POLICY,
        "edge_policy": EDGE_POLICY,
        "evaluation_inclusion": EVALUATION_INCLUSION,
        "guard_definition": "max(2*sample_interval, merge_window, maximum_reference_isi)",
        "maximum_reference_isi_definition": (
            "maximum positive successive difference among merged dense "
            "vpeak_quadratic event times"
        ),
        "denominators": {
            "canonical_cells_requested": len(CANONICAL_CELLS),
            "canonical_cells_valid": len(cell_maximum_reference_isi),
            "invalid_cells": len(invalid_cells),
            "invalid_strata": len(invalid_strata),
            "event_set_records": len(event_records),
            "pair_rows": len(pair_rows),
            "base_pair_strata": len(classifications_by_base),
        },
        "accepted": not invalid_cells and not invalid_strata,
        "invalid_cells": invalid_cells,
        "invalid_strata": invalid_strata,
        "maximum_reference_isi_by_cell": dict(sorted(cell_maximum_reference_isi.items())),
        "classification_counts": {
            name: classifications[name]
            for name in ("safe", "timing_sensitive", "unsafe", "non_evaluable")
        },
        "base_rows_changing_category": sum(
            len(values) > 1 for values in classifications_by_base.values()
        ),
        "base_rows_by_cell": {
            cell_id: dict(counts) for cell_id, counts in sorted(changed_by_cell.items())
        },
        "bundle_checksums": {
            "event_sets_sha256": _sha256_bytes(event_sets_payload),
            "pair_rows_sha256": _sha256_bytes(pair_rows_payload),
        },
    }
    summary = {
        **summary_core,
        "summary_content_sha256": _record_checksum(summary_core),
    }
    return event_records, pair_rows, summary, input_checksums


def _expected_payloads(
    event_records: list[dict[str, Any]],
    pair_rows: list[dict[str, Any]],
    summary: dict[str, Any],
) -> dict[str, bytes]:
    return {
        "event_sets.jsonl": _jsonl_bytes(event_records),
        "pair_rows.jsonl": _jsonl_bytes(pair_rows),
        "summary.json": _pretty_json_bytes(summary),
    }


def write_outputs(
    output_dir: Path,
    event_records: list[dict[str, Any]],
    pair_rows: list[dict[str, Any]],
    summary: dict[str, Any],
    input_checksums: dict[str, str],
) -> Path:
    output_dir = output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise GuardedPhaseError(f"output directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    payloads = _expected_payloads(event_records, pair_rows, summary)
    for name, payload in payloads.items():
        _write_new(output_dir / name, payload)
    manifest = {
        "schema_version": 1,
        "artifact_status": ARTIFACT_STATUS,
        "protocol": "PA-001A_as_clarified_by_PA-002",
        "implementation": "independent",
        "input_run_id": summary["input_run_id"],
        "generator": {
            "path": "validation/guarded_phase_independent.py",
            "sha256": _sha256_file(Path(__file__)),
        },
        "input_checksums": input_checksums,
        "output_checksums": {
            name: _sha256_bytes(payload) for name, payload in sorted(payloads.items())
        },
        "record_checksums": summary["bundle_checksums"],
        "summary_content_sha256": summary["summary_content_sha256"],
        "reproduction_command": (
            "uv run python validation/guarded_phase_independent.py --write"
        ),
    }
    manifest_path = output_dir / "manifest.json"
    _write_new(manifest_path, _pretty_json_bytes(manifest))
    return manifest_path


def check_outputs(
    output_dir: Path,
    event_records: list[dict[str, Any]],
    pair_rows: list[dict[str, Any]],
    summary: dict[str, Any],
    input_checksums: dict[str, str],
) -> None:
    output_dir = output_dir.resolve(strict=True)
    payloads = _expected_payloads(event_records, pair_rows, summary)
    manifest = _load_json(output_dir / "manifest.json")
    if manifest.get("input_checksums") != input_checksums:
        raise GuardedPhaseError("independent guarded input checksum map has drifted")
    if manifest.get("generator", {}).get("sha256") != _sha256_file(Path(__file__)):
        raise GuardedPhaseError("independent guarded generator checksum has drifted")
    for name, expected in payloads.items():
        path = output_dir / name
        if not path.is_file() or path.read_bytes() != expected:
            raise GuardedPhaseError(f"independent guarded output differs: {name}")
        if manifest.get("output_checksums", {}).get(name) != _sha256_bytes(expected):
            raise GuardedPhaseError(f"independent guarded output checksum differs: {name}")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--write", action="store_true")
    action.add_argument("--check", action="store_true")
    parser.add_argument("--raw-manifest", type=Path, default=DEFAULT_RAW_MANIFEST)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--models", type=Path, default=DEFAULT_MODELS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        event_records, pair_rows, summary, inputs = run_audit(
            raw_manifest_path=args.raw_manifest,
            config_path=args.config,
            models_path=args.models,
        )
        if args.write:
            print(write_outputs(args.output_dir, event_records, pair_rows, summary, inputs))
        elif args.check:
            check_outputs(args.output_dir, event_records, pair_rows, summary, inputs)
            print(args.output_dir.resolve() / "manifest.json")
        else:
            print(json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False))
        return 0 if summary["accepted"] else 3
    except (GuardedPhaseError, KeyError, OSError, TypeError, ValueError) as exc:
        print(
            f"guarded_phase_independent: {type(exc).__name__}: {exc}",
            file=__import__("sys").stderr,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
