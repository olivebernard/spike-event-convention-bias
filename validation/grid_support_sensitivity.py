"""Post-audit grid-phase support-policy robustness analysis.

This module implements the policy frozen in ``PA-001A`` and clarified in
``PA-002``.  The guarded result has no numerical target.  The original native
window and the independent-audit crop-first policy are retained as diagnostic
sensitivities with their previously observed counts used only for replay.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

from spikebias.events import CONVENTION_IDS, DetectionResult, detect_events
from spikebias.path_safety import prepare_empty_output_directory, resolve_inside, write_new_bytes
from spikebias.runner import _comparison_record, _load_yaml, _model_trajectory
from spikebias.sampling import SampledTrace, sample_trajectory
from spikebias.trajectory import Trajectory

ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "confirmatory-20260729T231645.375807Z"
DEFAULT_RAW_MANIFEST = ROOT / "results" / "raw" / RUN_ID / "manifest.json"
DEFAULT_CONFIG = ROOT / "configs" / "confirmatory.yaml"
DEFAULT_MODELS = (
    ROOT / "configs" / "frozen" / "confirmatory-20260729" / "models.yaml"
)
DEFAULT_OUTPUT_DIR = ROOT / "results" / "robustness" / "grid-phase-support"
AMENDMENT_FREEZE_COMMITS = (
    "f9de82998a771b361f53ec6d94219099c7aa365a",
    "f1c09bd22be68668fc1bd6d3105719dd777e7973",
)

PHASE_FRACTIONS = tuple(index / 8.0 for index in range(8))
CANONICAL_CELLS = {
    "hindmarsh_rose:bursting",
    "hodgkin_huxley:near_threshold",
    "hodgkin_huxley:tonic",
    "izhikevich:regular_spiking",
    "morris_lecar:near_threshold",
    "morris_lecar:tonic",
}
GUARDED_POLICY = "guarded_common_evaluation_after_detection"
NATIVE_POLICY = "native_phase_dependent_recorded_window"
CROP_POLICY = "intersect_and_crop_before_detection"
POLICIES = (GUARDED_POLICY, NATIVE_POLICY, CROP_POLICY)
POLICY_METADATA = {
    GUARDED_POLICY: {
        "edge_policy": "retain_full_detection_context_then_half_open_evaluation",
        "evaluation_inclusion": "left_closed_right_open",
    },
    NATIVE_POLICY: {
        "edge_policy": "detect_and_evaluate_on_native_valid_support",
        "evaluation_inclusion": "closed",
    },
    CROP_POLICY: {
        "edge_policy": "crop_to_closed_common_support_then_detect",
        "evaluation_inclusion": "closed",
    },
}
CLASSIFICATIONS = ("safe", "timing_sensitive", "unsafe", "non_evaluable")
DISPLAY_CLASSIFICATION = {
    "safe": "within_tolerance",
    "timing_sensitive": "timing_discordant",
    "unsafe": "event_set_discordant",
    "non_evaluable": "non_evaluable",
}

SUPPORT_COLUMNS = (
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
EVENT_COLUMNS = (
    "artifact_status",
    "post_hoc",
    "scope",
    "cell_id",
    "model",
    "regime",
    "sample_mode",
    "sample_interval",
    *SUPPORT_COLUMNS,
    "evaluation_duration",
    "max_reference_isi",
    "convention_id",
    "full_detection_count",
    "event_count",
    "event_times_json",
    "event_set_sha256",
)
PAIRWISE_COLUMNS = (
    "artifact_status",
    "post_hoc",
    "scope",
    "cell_id",
    "model",
    "regime",
    "sample_mode",
    "sample_interval",
    *SUPPORT_COLUMNS,
    "evaluation_duration",
    "max_reference_isi",
    "pair_id",
    "left_convention",
    "right_convention",
    "classification",
    "display_classification",
    "phase_zero_classification",
    "classification_differs_from_phase_zero",
    "base_row_changes_across_phases",
    "reference_median_isi",
    "q95_absolute_shift",
    "q95_normalized_isi",
    "unmatched_fraction",
    "left_count",
    "right_count",
    "matched_pairs",
    "left_event_set_sha256",
    "right_event_set_sha256",
    "pair_record_sha256",
)


class GridSupportError(RuntimeError):
    """Raised when frozen inputs or support-policy invariants fail."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _stable_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        + "\n"
    ).encode("utf-8")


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


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise GridSupportError(f"{path} must contain a JSON object")
    return value


def _csv_bytes(rows: list[dict[str, Any]], columns: tuple[str, ...]) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def _format_float(value: float) -> str:
    return format(float(value), ".17g")


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    number = float(value)
    return number if np.isfinite(number) else None


def _same_optional_float(left: Any, right: Any) -> bool:
    left_value = _optional_float(left)
    right_value = _optional_float(right)
    if left_value is None or right_value is None:
        return left_value is None and right_value is None
    return bool(np.isclose(left_value, right_value, rtol=1e-12, atol=1e-12))


def _event_payload(times: np.ndarray) -> bytes:
    return _canonical_json_bytes([float(value) for value in times])


def _event_checksum(times: np.ndarray) -> str:
    return hashlib.sha256(_event_payload(times)).hexdigest()


def _validate_raw_payload(manifest_path: Path, manifest: dict[str, Any]) -> None:
    raw_dir = manifest_path.parent
    checksums = manifest.get("artifact_checksums")
    if not isinstance(checksums, dict) or not checksums:
        raise GridSupportError("raw manifest lacks artifact_checksums")
    for relative, expected in sorted(checksums.items()):
        artifact = resolve_inside(raw_dir, relative, "raw artifact")
        if not artifact.is_file() or _sha256(artifact) != expected:
            raise GridSupportError(f"raw artifact checksum mismatch: {relative}")


def _canonical_inventory(
    raw_dir: Path,
    raw_manifest: dict[str, Any],
    model_spec: dict[str, Any],
) -> list[tuple[str, Trajectory, dict[str, Any]]]:
    observed = {
        cell_id
        for cell_id in raw_manifest.get("trajectory_checksums", {})
        if cell_id in CANONICAL_CELLS
    }
    if observed != CANONICAL_CELLS:
        raise GridSupportError(
            f"canonical cell inventory drift: {sorted(observed ^ CANONICAL_CELLS)}"
        )
    inventory: list[tuple[str, Trajectory, dict[str, Any]]] = []
    for cell_id in sorted(CANONICAL_CELLS):
        model, regime = cell_id.split(":", 1)
        trajectory = _model_trajectory(model, regime, model_spec)
        expected = raw_manifest["trajectory_checksums"][cell_id]
        if trajectory.checksum != expected:
            raise GridSupportError(
                f"reconstructed trajectory checksum mismatch for {cell_id}: "
                f"{trajectory.checksum} != {expected}"
            )
        artifact = _load_json(raw_dir / f"{model}__{regime}.json")
        if artifact.get("trajectory_checksum") != trajectory.checksum:
            raise GridSupportError(f"raw artifact trajectory mismatch for {cell_id}")
        inventory.append((cell_id, trajectory, artifact))
    return inventory


def _crop_trace(trace: Trajectory, start: float, stop: float) -> Trajectory:
    mask = (trace.t >= start) & (trace.t <= stop)
    if int(np.count_nonzero(mask)) < 3:
        raise GridSupportError("too few samples for crop-first detection support")
    return Trajectory(
        trace.t[mask],
        trace.v[mask],
        model=trace.model,
        regime=trace.regime,
        time_unit=trace.time_unit,
        voltage_unit=trace.voltage_unit,
        state={key: values[mask] for key, values in trace.state.items()},
        annotations=trace.annotations,
    )


def _retained_times(
    result: DetectionResult,
    *,
    start: float,
    stop: float,
    half_open: bool,
) -> np.ndarray:
    times = np.asarray(result.times, dtype=float)
    if half_open:
        return times[(times >= start) & (times < stop)]
    return times[(times >= start) & (times <= stop)]


def _guarded_interval(
    sampled: Iterable[SampledTrace],
    *,
    interval: float,
    merge_window: float,
    max_reference_isi: float,
) -> tuple[float, float, float, float, float]:
    traces = tuple(sampled)
    common_start = max(float(item.trajectory.t[0]) for item in traces)
    common_stop = min(float(item.trajectory.t[-1]) for item in traces)
    detector_guard = max(2.0 * interval, merge_window, max_reference_isi)
    evaluation_start = common_start + detector_guard
    evaluation_stop = common_stop - detector_guard
    duration = evaluation_stop - evaluation_start
    if not np.isfinite(duration) or duration <= 0.0:
        raise GridSupportError("guarded evaluation interval is empty")
    if duration < max_reference_isi:
        raise GridSupportError(
            "guarded evaluation interval is shorter than one maximum reference ISI"
        )
    return common_start, common_stop, detector_guard, evaluation_start, evaluation_stop


def _support_fields(
    *,
    sampled: SampledTrace,
    detection_trace: Trajectory,
    evaluation_start: float,
    evaluation_stop: float,
    detector_guard: float,
    merge_window: float,
    policy: str,
    phase: float,
    interval: float,
) -> dict[str, Any]:
    metadata = POLICY_METADATA[policy]
    return {
        "sampling_support_start": _format_float(sampled.trajectory.t[0]),
        "sampling_support_stop": _format_float(sampled.trajectory.t[-1]),
        "filter_guard_width": _format_float(sampled.guard_interval),
        "detection_support_start": _format_float(detection_trace.t[0]),
        "detection_support_stop": _format_float(detection_trace.t[-1]),
        "evaluation_start": _format_float(evaluation_start),
        "evaluation_stop": _format_float(evaluation_stop),
        "detector_context_guard": _format_float(detector_guard),
        "merge_window": _format_float(merge_window),
        "support_policy": policy,
        "edge_policy": metadata["edge_policy"],
        "evaluation_inclusion": metadata["evaluation_inclusion"],
        "grid_phase_fraction": _format_float(phase),
        "grid_origin_offset": _format_float(phase * interval),
    }


def _detect_all(
    trajectory: Trajectory,
    *,
    derivative_threshold: float,
    merge_window: float,
    uncertainty: float,
) -> dict[str, DetectionResult]:
    return {
        convention: detect_events(
            trajectory,
            convention,
            derivative_threshold=derivative_threshold,
            merge_window=merge_window,
            uncertainty=uncertainty,
        )
        for convention in CONVENTION_IDS
    }


def _dense_max_reference_isi(
    trajectory: Trajectory,
    artifact: dict[str, Any],
    *,
    derivative_threshold: float,
    merge_window: float,
    uncertainty: float,
) -> float:
    result = detect_events(
        trajectory,
        "vpeak_quadratic",
        derivative_threshold=derivative_threshold,
        merge_window=merge_window,
        uncertainty=uncertainty,
    )
    times = np.asarray(result.times, dtype=float)
    archived = np.asarray(
        [row["time"] for row in artifact["conventions"]["vpeak_quadratic"]["events"]],
        dtype=float,
    )
    if len(times) != len(archived) or not np.allclose(times, archived, rtol=0.0, atol=1e-12):
        raise GridSupportError("dense voltage-peak anchors do not replay the raw artifact")
    if len(times) < 2:
        raise GridSupportError("fewer than two dense voltage-peak cycle anchors")
    intervals = np.diff(times)
    maximum = float(np.max(intervals))
    if not np.isfinite(maximum) or maximum <= 0.0:
        raise GridSupportError("maximum reference ISI is not finite and positive")
    return maximum


def _phase_zero_pair_check(
    *,
    observed: dict[str, Any],
    archived: dict[str, Any],
    context: str,
) -> None:
    observed_class = str(observed["classification"]).replace("-", "_")
    archived_class = str(archived["classification"]).replace("-", "_")
    observed_q95 = observed["timing"]["percentile95_absolute_shift"]
    archived_q95 = archived["timing"]["percentile95_absolute_shift"]
    observed_matched = sum(row["status"] == "matched" for row in observed["match_ledger"])
    archived_matched = sum(row["status"] == "matched" for row in archived["match_ledger"])
    if observed_class != archived_class:
        raise GridSupportError(f"phase-zero classification mismatch: {context}")
    if not _same_optional_float(observed_q95, archived_q95):
        raise GridSupportError(f"phase-zero q95 mismatch: {context}")
    if not np.isclose(
        float(observed["timing"]["unmatched_fraction"]),
        float(archived["timing"]["unmatched_fraction"]),
        rtol=0.0,
        atol=1e-12,
    ):
        raise GridSupportError(f"phase-zero unmatched fraction mismatch: {context}")
    if observed_matched != archived_matched:
        raise GridSupportError(f"phase-zero matched-pair count mismatch: {context}")


def _pair_checksum(row: dict[str, Any]) -> str:
    keys = (
        "support_policy",
        "cell_id",
        "sample_mode",
        "sample_interval",
        "grid_phase_fraction",
        "pair_id",
        "classification",
        "q95_absolute_shift",
        "unmatched_fraction",
        "left_count",
        "right_count",
        "matched_pairs",
        "left_event_set_sha256",
        "right_event_set_sha256",
    )
    return hashlib.sha256(_canonical_json_bytes({key: row[key] for key in keys})).hexdigest()


def _add_phase_annotations(pair_rows: list[dict[str, Any]]) -> None:
    classifications: dict[tuple[str, ...], set[str]] = defaultdict(set)
    phase_zero: dict[tuple[str, ...], str] = {}
    for row in pair_rows:
        key = (
            str(row["support_policy"]),
            str(row["cell_id"]),
            str(row["sample_mode"]),
            str(row["sample_interval"]),
            str(row["pair_id"]),
        )
        classifications[key].add(str(row["classification"]))
        if float(row["grid_phase_fraction"]) == 0.0:
            phase_zero[key] = str(row["classification"])
    if len(phase_zero) != len(classifications):
        raise GridSupportError("one or more policy rows lack a phase-zero classification")
    for row in pair_rows:
        key = (
            str(row["support_policy"]),
            str(row["cell_id"]),
            str(row["sample_mode"]),
            str(row["sample_interval"]),
            str(row["pair_id"]),
        )
        zero = phase_zero[key]
        row["phase_zero_classification"] = zero
        row["classification_differs_from_phase_zero"] = row["classification"] != zero
        row["base_row_changes_across_phases"] = len(classifications[key]) > 1


def _build_summary(
    pair_rows: list[dict[str, Any]],
    event_rows: list[dict[str, Any]],
    *,
    input_run_id: str,
    replay_counts: Counter[str],
) -> dict[str, Any]:
    policy_summaries: dict[str, Any] = {}
    for policy in POLICIES:
        rows = [row for row in pair_rows if row["support_policy"] == policy]
        grouped: dict[tuple[str, ...], set[str]] = defaultdict(set)
        by_phase: dict[str, Counter[str]] = defaultdict(Counter)
        cells_by_phase: dict[str, set[str]] = defaultdict(set)
        changed_by_cell: Counter[str] = Counter()
        for row in rows:
            key = (
                str(row["cell_id"]),
                str(row["sample_mode"]),
                str(row["sample_interval"]),
                str(row["pair_id"]),
            )
            grouped[key].add(str(row["classification"]))
            phase = str(row["grid_phase_fraction"])
            classification = str(row["classification"])
            by_phase[phase][classification] += 1
            if classification == "unsafe":
                cells_by_phase[phase].add(str(row["cell_id"]))
        changed = {key for key, values in grouped.items() if len(values) > 1}
        for key in changed:
            changed_by_cell[key[0]] += 1
        policy_summaries[policy] = {
            "edge_policy": POLICY_METADATA[policy]["edge_policy"],
            "evaluation_inclusion": POLICY_METADATA[policy]["evaluation_inclusion"],
            "base_pair_strata": len(grouped),
            "phase_pair_records": len(rows),
            "base_rows_changing_category": len(changed),
            "changed_rows_by_cell": dict(sorted(changed_by_cell.items())),
            "classification_counts_by_phase": {
                phase: {name: counts[name] for name in CLASSIFICATIONS}
                for phase, counts in sorted(by_phase.items(), key=lambda item: float(item[0]))
            },
            "canonical_cells_with_event_set_discordance_by_phase": {
                phase: {"count": len(cells), "cells": sorted(cells)}
                for phase, cells in sorted(
                    cells_by_phase.items(), key=lambda item: float(item[0])
                )
            },
        }
    diagnostic_replay = {
        NATIVE_POLICY: {
            "observed": policy_summaries[NATIVE_POLICY]["base_rows_changing_category"],
            "diagnostic_reference": 84,
        },
        CROP_POLICY: {
            "observed": policy_summaries[CROP_POLICY]["base_rows_changing_category"],
            "diagnostic_reference": 53,
        },
    }
    for record in diagnostic_replay.values():
        record["reconciled"] = record["observed"] == record["diagnostic_reference"]
    phase_zero = {
        "sampled_trajectory_checksum": {
            "checked": replay_counts["sampled_trajectory_checksum"],
            "expected": 84,
        },
        "event_count_each_convention": {
            "checked": replay_counts["event_count_each_convention"],
            "expected": 672,
        },
        "matched_pair_count": {"checked": replay_counts["matched_pair_count"], "expected": 2352},
        "pair_classification": {"checked": replay_counts["pair_classification"], "expected": 2352},
        "q95_absolute_shift": {"checked": replay_counts["q95_absolute_shift"], "expected": 2352},
        "unmatched_fraction": {"checked": replay_counts["unmatched_fraction"], "expected": 2352},
    }
    phase_zero["passed"] = all(
        record["checked"] == record["expected"]
        for record in phase_zero.values()
        if isinstance(record, dict)
    )
    summary = {
        "schema_version": 1,
        "artifact_status": "POST_AUDIT_ROBUSTNESS",
        "post_hoc": True,
        "input_run_id": input_run_id,
        "amendment_freeze_commits": list(AMENDMENT_FREEZE_COMMITS),
        "primary_support_policy": GUARDED_POLICY,
        "guarded_result_had_no_numerical_target": True,
        "phase_fractions": list(PHASE_FRACTIONS),
        "classification_display_map": DISPLAY_CLASSIFICATION,
        "denominators": {
            "canonical_cells": 6,
            "sample_modes": 2,
            "sample_intervals": 7,
            "conventions": len(CONVENTION_IDS),
            "convention_pairs": 28,
            "phases": 8,
            "policies": len(POLICIES),
            "event_set_records": len(event_rows),
            "pair_records": len(pair_rows),
        },
        "phase_zero_native_replay": phase_zero,
        "diagnostic_policy_replay": diagnostic_replay,
        "policies": policy_summaries,
        "interpretation_boundary": (
            "This finite, deterministic, post-audit analysis compares prespecified "
            "support and edge policies. It is not a population estimate, and the "
            "guarded count was not specified before execution."
        ),
    }
    if not phase_zero["passed"]:
        raise GridSupportError("native phase-zero replay denominator mismatch")
    if not all(record["reconciled"] for record in diagnostic_replay.values()):
        raise GridSupportError("native or crop-first diagnostic replay did not reconcile")
    return summary


def run_analysis(
    *,
    raw_manifest_path: Path,
    config_path: Path,
    models_path: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], dict[str, str]]:
    raw_manifest_path = raw_manifest_path.resolve(strict=True)
    raw_dir = raw_manifest_path.parent
    raw_manifest = _load_json(raw_manifest_path)
    input_run_id = raw_manifest.get("run_id")
    if (
        not isinstance(input_run_id, str)
        or not input_run_id
        or raw_manifest.get("status") != "complete"
    ):
        raise GridSupportError("unexpected raw run identity or status")
    _validate_raw_payload(raw_manifest_path, raw_manifest)
    config_path = config_path.resolve(strict=True)
    models_path = models_path.resolve(strict=True)
    config = _load_yaml(config_path)
    model_spec = _load_yaml(models_path)
    if tuple(config.get("conventions", ())) != CONVENTION_IDS:
        raise GridSupportError("confirmatory convention order has drifted")

    input_paths = (
        raw_manifest_path,
        config_path,
        models_path,
        ROOT / "governance" / "PROTOCOL_AMENDMENTS.md",
        ROOT / "src" / "spikebias" / "events.py",
        ROOT / "src" / "spikebias" / "sampling.py",
        ROOT / "src" / "spikebias" / "runner.py",
    )
    inputs = {
        path.relative_to(ROOT).as_posix(): _sha256(path) for path in input_paths
    }

    event_rows: list[dict[str, Any]] = []
    pair_rows: list[dict[str, Any]] = []
    replay_counts: Counter[str] = Counter()
    inventory = _canonical_inventory(raw_dir, raw_manifest, model_spec)
    for cell_id, trajectory, artifact in inventory:
        model, regime = cell_id.split(":", 1)
        derivative_threshold = float(artifact["derivative_threshold"])
        uncertainty = float(artifact["detector_uncertainty"])
        reference_isi = float(artifact["reference_median_isi"])
        burst_cutoff = float(artifact["burst_rule"]["max_within_burst_isi"])
        merge_window = 2.0 if trajectory.time_unit == "model_time" else 1.0
        max_reference_isi = _dense_max_reference_isi(
            trajectory,
            artifact,
            derivative_threshold=derivative_threshold,
            merge_window=merge_window,
            uncertainty=uncertainty,
        )
        interval_key = (
            "sample_intervals_model_time"
            if trajectory.time_unit == "model_time"
            else "sample_intervals_physical_ms"
        )
        for interval in (float(value) for value in config[interval_key]):
            for mode in (str(value) for value in config["sample_modes"]):
                sampled = {
                    phase: sample_trajectory(
                        trajectory,
                        interval,
                        mode=mode,
                        grid_phase_fraction=phase,
                    )
                    for phase in PHASE_FRACTIONS
                }
                (
                    common_start,
                    common_stop,
                    detector_guard,
                    guarded_start,
                    guarded_stop,
                ) = _guarded_interval(
                    sampled.values(),
                    interval=interval,
                    merge_window=merge_window,
                    max_reference_isi=max_reference_isi,
                )
                full_detection = {
                    phase: _detect_all(
                        item.trajectory,
                        derivative_threshold=derivative_threshold,
                        merge_window=merge_window,
                        uncertainty=uncertainty,
                    )
                    for phase, item in sampled.items()
                }
                cropped = {
                    phase: _crop_trace(item.trajectory, common_start, common_stop)
                    for phase, item in sampled.items()
                }
                cropped_detection = {
                    phase: _detect_all(
                        trace,
                        derivative_threshold=derivative_threshold,
                        merge_window=merge_window,
                        uncertainty=uncertainty,
                    )
                    for phase, trace in cropped.items()
                }
                archived_stratum = artifact["sampling_strata"][f"{mode}:{interval:g}"]

                for policy in POLICIES:
                    for phase in PHASE_FRACTIONS:
                        sample = sampled[phase]
                        if policy == GUARDED_POLICY:
                            detection_trace = sample.trajectory
                            detection = full_detection[phase]
                            evaluation_start = guarded_start
                            evaluation_stop = guarded_stop
                            half_open = True
                        elif policy == NATIVE_POLICY:
                            detection_trace = sample.trajectory
                            detection = full_detection[phase]
                            evaluation_start = float(detection_trace.t[0])
                            evaluation_stop = float(detection_trace.t[-1])
                            half_open = False
                        else:
                            detection_trace = cropped[phase]
                            detection = cropped_detection[phase]
                            evaluation_start = common_start
                            evaluation_stop = common_stop
                            half_open = False
                        support = _support_fields(
                            sampled=sample,
                            detection_trace=detection_trace,
                            evaluation_start=evaluation_start,
                            evaluation_stop=evaluation_stop,
                            detector_guard=detector_guard,
                            merge_window=merge_window,
                            policy=policy,
                            phase=phase,
                            interval=interval,
                        )
                        retained: dict[str, np.ndarray] = {}
                        event_hashes: dict[str, str] = {}
                        for convention in CONVENTION_IDS:
                            times = _retained_times(
                                detection[convention],
                                start=evaluation_start,
                                stop=evaluation_stop,
                                half_open=half_open,
                            )
                            retained[convention] = times
                            event_hash = _event_checksum(times)
                            event_hashes[convention] = event_hash
                            event_rows.append(
                                {
                                    "artifact_status": "POST_AUDIT_ROBUSTNESS",
                                    "post_hoc": True,
                                    "scope": "canonical",
                                    "cell_id": cell_id,
                                    "model": model,
                                    "regime": regime,
                                    "sample_mode": mode,
                                    "sample_interval": _format_float(interval),
                                    **support,
                                    "evaluation_duration": _format_float(
                                        evaluation_stop - evaluation_start
                                    ),
                                    "max_reference_isi": _format_float(max_reference_isi),
                                    "convention_id": convention,
                                    "full_detection_count": len(detection[convention].events),
                                    "event_count": len(times),
                                    "event_times_json": (
                                        _event_payload(times).decode("utf-8").strip()
                                    ),
                                    "event_set_sha256": event_hash,
                                }
                            )

                        if policy == NATIVE_POLICY and phase == 0.0:
                            if sample.trajectory.checksum != archived_stratum["sampled_checksum"]:
                                raise GridSupportError(
                                    f"phase-zero sampled checksum mismatch for {cell_id} "
                                    f"{mode}:{interval:g}"
                                )
                            replay_counts["sampled_trajectory_checksum"] += 1
                            for convention in CONVENTION_IDS:
                                if len(detection[convention].events) != int(
                                    archived_stratum["conventions"][convention]["event_count"]
                                ):
                                    raise GridSupportError(
                                        f"phase-zero event-count mismatch for {cell_id} "
                                        f"{mode}:{interval:g} {convention}"
                                    )
                                replay_counts["event_count_each_convention"] += 1

                        duration = evaluation_stop - evaluation_start
                        for left_index, left in enumerate(CONVENTION_IDS[:-1]):
                            for right in CONVENTION_IDS[left_index + 1 :]:
                                pair_id = f"{left}__vs__{right}"
                                comparison = _comparison_record(
                                    retained[left],
                                    retained[right],
                                    reference_isi=reference_isi,
                                    observation_duration=duration,
                                    burst_cutoff=burst_cutoff,
                                )
                                classification = str(comparison["classification"]).replace(
                                    "-", "_"
                                )
                                q95 = _optional_float(
                                    comparison["timing"]["percentile95_absolute_shift"]
                                )
                                unmatched = float(comparison["timing"]["unmatched_fraction"])
                                counts = comparison["count_rate"]
                                matched_pairs = sum(
                                    record["status"] == "matched"
                                    for record in comparison["match_ledger"]
                                )
                                row = {
                                    "artifact_status": "POST_AUDIT_ROBUSTNESS",
                                    "post_hoc": True,
                                    "scope": "canonical",
                                    "cell_id": cell_id,
                                    "model": model,
                                    "regime": regime,
                                    "sample_mode": mode,
                                    "sample_interval": _format_float(interval),
                                    **support,
                                    "evaluation_duration": _format_float(duration),
                                    "max_reference_isi": _format_float(max_reference_isi),
                                    "pair_id": pair_id,
                                    "left_convention": left,
                                    "right_convention": right,
                                    "classification": classification,
                                    "display_classification": DISPLAY_CLASSIFICATION[
                                        classification
                                    ],
                                    "phase_zero_classification": "",
                                    "classification_differs_from_phase_zero": False,
                                    "base_row_changes_across_phases": False,
                                    "reference_median_isi": _format_float(reference_isi),
                                    "q95_absolute_shift": (
                                        "" if q95 is None else _format_float(q95)
                                    ),
                                    "q95_normalized_isi": (
                                        "" if q95 is None else _format_float(q95 / reference_isi)
                                    ),
                                    "unmatched_fraction": _format_float(unmatched),
                                    "left_count": int(counts["left_count"]),
                                    "right_count": int(counts["right_count"]),
                                    "matched_pairs": matched_pairs,
                                    "left_event_set_sha256": event_hashes[left],
                                    "right_event_set_sha256": event_hashes[right],
                                    "pair_record_sha256": "",
                                }
                                row["pair_record_sha256"] = _pair_checksum(row)
                                pair_rows.append(row)
                                if policy == NATIVE_POLICY and phase == 0.0:
                                    archived_pair = archived_stratum[
                                        "pairwise_comparisons"
                                    ][pair_id]
                                    _phase_zero_pair_check(
                                        observed=comparison,
                                        archived=archived_pair,
                                        context=f"{cell_id} {mode}:{interval:g} {pair_id}",
                                    )
                                    replay_counts["matched_pair_count"] += 1
                                    replay_counts["pair_classification"] += 1
                                    replay_counts["q95_absolute_shift"] += 1
                                    replay_counts["unmatched_fraction"] += 1

    _add_phase_annotations(pair_rows)
    summary = _build_summary(
        pair_rows,
        event_rows,
        input_run_id=input_run_id,
        replay_counts=replay_counts,
    )
    return event_rows, pair_rows, summary, inputs


def write_outputs(
    output_dir: Path,
    event_rows: list[dict[str, Any]],
    pair_rows: list[dict[str, Any]],
    summary: dict[str, Any],
    inputs: dict[str, str],
) -> None:
    output_dir = prepare_empty_output_directory(output_dir)
    payloads = {
        "grid_phase_event_sets.csv": _csv_bytes(event_rows, EVENT_COLUMNS),
        "grid_phase_pairwise.csv": _csv_bytes(pair_rows, PAIRWISE_COLUMNS),
        "summary.json": _stable_json_bytes(summary),
    }
    outputs = {name: hashlib.sha256(payload).hexdigest() for name, payload in payloads.items()}
    for name, payload in payloads.items():
        write_new_bytes(output_dir / name, payload)
    manifest = {
        "schema_version": 1,
        "artifact_status": "POST_AUDIT_ROBUSTNESS",
        "input_run_id": summary["input_run_id"],
        "amendment_freeze_commits": list(AMENDMENT_FREEZE_COMMITS),
        "generator": {
            "path": "validation/grid_support_sensitivity.py",
            "sha256": _sha256(Path(__file__)),
        },
        "input_checksums": inputs,
        "output_checksums": outputs,
        "reproduction_command": (
            "uv run python validation/grid_support_sensitivity.py --write"
        ),
    }
    write_new_bytes(output_dir / "manifest.json", _stable_json_bytes(manifest))


def check_outputs(
    output_dir: Path,
    event_rows: list[dict[str, Any]],
    pair_rows: list[dict[str, Any]],
    summary: dict[str, Any],
    inputs: dict[str, str],
) -> None:
    output_dir = output_dir.resolve(strict=True)
    expected = {
        "grid_phase_event_sets.csv": _csv_bytes(event_rows, EVENT_COLUMNS),
        "grid_phase_pairwise.csv": _csv_bytes(pair_rows, PAIRWISE_COLUMNS),
        "summary.json": _stable_json_bytes(summary),
    }
    manifest = _load_json(output_dir / "manifest.json")
    if manifest.get("input_checksums") != inputs:
        raise GridSupportError("archived input checksum map has drifted")
    if manifest.get("generator", {}).get("sha256") != _sha256(Path(__file__)):
        raise GridSupportError("archived generator checksum has drifted")
    for name, payload in expected.items():
        if (output_dir / name).read_bytes() != payload:
            raise GridSupportError(f"archived grid-support output differs: {name}")
        if manifest.get("output_checksums", {}).get(name) != hashlib.sha256(
            payload
        ).hexdigest():
            raise GridSupportError(f"archived grid-support checksum differs: {name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--raw-manifest", type=Path, default=DEFAULT_RAW_MANIFEST)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--models", type=Path, default=DEFAULT_MODELS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    if args.write and args.check:
        parser.error("--write and --check are mutually exclusive")
    event_rows, pair_rows, summary, inputs = run_analysis(
        raw_manifest_path=args.raw_manifest,
        config_path=args.config,
        models_path=args.models,
    )
    if args.write:
        write_outputs(args.output_dir, event_rows, pair_rows, summary, inputs)
    if args.check:
        check_outputs(args.output_dir, event_rows, pair_rows, summary, inputs)
    print(json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False))


if __name__ == "__main__":
    main()
