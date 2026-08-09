"""Post-confirmatory sensitivity to sampling-grid phase.

The frozen confirmatory run sampled every dense trajectory on a grid beginning
at the trajectory origin.  This audit holds each dense reference, event rule,
matcher, tolerance, filter, and output interval fixed while shifting the grid
through eight equally spaced phases in ``[0, 1)``.  Phase zero is required to
reproduce the archived pair classifications and sampled-trajectory checksums.

The audit is descriptive and post-confirmatory.  It does not modify the frozen
confirmatory artifacts or recast the phase sweep as a preregistered endpoint.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from spikebias.controls import analytic_controls
from spikebias.events import CONVENTION_IDS, detect_events
from spikebias.path_safety import prepare_empty_output_directory, resolve_inside, write_new_bytes
from spikebias.runner import _comparison_record, _load_yaml, _model_trajectory
from spikebias.sampling import sample_trajectory

ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "confirmatory-20260729T231645.375807Z"
DEFAULT_RAW_MANIFEST = ROOT / "results" / "raw" / RUN_ID / "manifest.json"
DEFAULT_CONFIG = ROOT / "configs" / "confirmatory.yaml"
DEFAULT_MODELS = (
    ROOT / "configs" / "frozen" / "confirmatory-20260729" / "models.yaml"
)
DEFAULT_OUTPUT_DIR = ROOT / "results" / "exploratory" / "grid-phase-confirmatory"

PHASE_FRACTIONS = tuple(index / 8.0 for index in range(8))
CLASSIFICATIONS = ("safe", "timing_sensitive", "unsafe", "non_evaluable")
DISPLAY_CLASSIFICATION = {
    "safe": "within_tolerance",
    "timing_sensitive": "timing_discordant",
    "unsafe": "event_set_discordant",
    "non_evaluable": "non_evaluable",
}

PAIRWISE_COLUMNS = (
    "artifact_status",
    "post_hoc",
    "scope",
    "cell_id",
    "model",
    "regime",
    "sample_mode",
    "sample_interval",
    "pair_id",
    "left_convention",
    "right_convention",
    "grid_phase_fraction",
    "grid_origin_offset",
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
)


class GridPhaseAuditError(RuntimeError):
    """Raised when archived inputs or phase-audit invariants fail."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise GridPhaseAuditError(f"{path} must contain a JSON object")
    return value


def _stable_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        + "\n"
    ).encode("utf-8")


def _csv_bytes(rows: list[dict[str, Any]]) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=PAIRWISE_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def _validate_raw_payload(manifest_path: Path, manifest: dict[str, Any]) -> None:
    raw_dir = manifest_path.parent
    checksums = manifest.get("artifact_checksums")
    if not isinstance(checksums, dict) or not checksums:
        raise GridPhaseAuditError("raw manifest lacks artifact_checksums")
    for relative, expected in sorted(checksums.items()):
        artifact = resolve_inside(raw_dir, relative, "raw artifact")
        if not artifact.is_file() or _sha256(artifact) != expected:
            raise GridPhaseAuditError(f"raw artifact checksum mismatch: {relative}")


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    return float(value)


def _same_optional_float(left: Any, right: Any) -> bool:
    if left is None or right is None:
        return left is None and right is None
    return bool(np.isclose(float(left), float(right), rtol=1e-12, atol=1e-12))


def _trajectory_inventory(
    raw_dir: Path,
    raw_manifest: dict[str, Any],
    model_spec: dict[str, Any],
) -> list[tuple[str, Any, dict[str, Any]]]:
    controls = analytic_controls()
    inventory: list[tuple[str, Any, dict[str, Any]]] = []
    for cell_id, expected_checksum in sorted(raw_manifest["trajectory_checksums"].items()):
        model, regime = cell_id.split(":", 1)
        if model == "analytic":
            if regime not in controls:
                continue
            trajectory = controls[regime].trajectory
        else:
            trajectory = _model_trajectory(model, regime, model_spec)
        if trajectory.checksum != expected_checksum:
            raise GridPhaseAuditError(
                f"reconstructed trajectory checksum mismatch for {cell_id}: "
                f"{trajectory.checksum} != {expected_checksum}"
            )
        artifact_path = raw_dir / f"{model}__{regime}.json"
        artifact = _load_json(artifact_path)
        if artifact.get("trajectory_checksum") != trajectory.checksum:
            raise GridPhaseAuditError(f"raw artifact trajectory mismatch for {cell_id}")
        inventory.append((cell_id, trajectory, artifact))
    expected_cells = {
        "analytic:transverse",
        "analytic:asymmetric",
        "analytic:grazing",
        "analytic:close_doublet",
        "hodgkin_huxley:near_threshold",
        "hodgkin_huxley:tonic",
        "morris_lecar:near_threshold",
        "morris_lecar:tonic",
        "izhikevich:regular_spiking",
        "hindmarsh_rose:bursting",
    }
    observed = {cell_id for cell_id, _, _ in inventory}
    if observed != expected_cells:
        raise GridPhaseAuditError(
            f"phase-audit cell inventory drift: {sorted(observed ^ expected_cells)}"
        )
    return inventory


def run_audit(
    *,
    raw_manifest_path: Path,
    config_path: Path,
    models_path: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, str]]:
    raw_manifest_path = raw_manifest_path.resolve(strict=True)
    raw_dir = raw_manifest_path.parent
    raw_manifest = _load_json(raw_manifest_path)
    input_run_id = raw_manifest.get("run_id")
    if (
        not isinstance(input_run_id, str)
        or not input_run_id
        or raw_manifest.get("status") != "complete"
    ):
        raise GridPhaseAuditError("unexpected raw run identity or status")
    _validate_raw_payload(raw_manifest_path, raw_manifest)

    config = _load_yaml(config_path.resolve(strict=True))
    model_spec = _load_yaml(models_path.resolve(strict=True))
    if tuple(config.get("conventions", ())) != CONVENTION_IDS:
        raise GridPhaseAuditError("confirmatory convention order has drifted")
    inputs = {
        raw_manifest_path.relative_to(ROOT).as_posix(): _sha256(raw_manifest_path),
        config_path.resolve().relative_to(ROOT).as_posix(): _sha256(config_path),
        models_path.resolve().relative_to(ROOT).as_posix(): _sha256(models_path),
    }

    rows: list[dict[str, Any]] = []
    zero_phase_checks = 0
    zero_phase_checksum_checks = 0
    phase_zero_by_key: dict[tuple[str, str, float, str], str] = {}
    inventory = _trajectory_inventory(raw_dir, raw_manifest, model_spec)
    for cell_id, trajectory, artifact in inventory:
        model, regime = cell_id.split(":", 1)
        scope = "analytic_control" if model == "analytic" else "canonical"
        derivative_threshold = float(artifact["derivative_threshold"])
        detector_uncertainty = float(artifact["detector_uncertainty"])
        reference_isi = float(artifact["reference_median_isi"])
        burst_cutoff = float(artifact["burst_rule"]["max_within_burst_isi"])
        merge_window = 2.0 if trajectory.time_unit == "model_time" else 1.0
        intervals_key = (
            "sample_intervals_model_time"
            if trajectory.time_unit == "model_time"
            else "sample_intervals_physical_ms"
        )
        for interval in [float(value) for value in config[intervals_key]]:
            for mode in [str(value) for value in config["sample_modes"]]:
                archived_stratum = artifact["sampling_strata"][f"{mode}:{interval:g}"]
                for phase in PHASE_FRACTIONS:
                    sampled = sample_trajectory(
                        trajectory,
                        interval,
                        mode=mode,
                        grid_phase_fraction=phase,
                    )
                    detected = {
                        convention: detect_events(
                            sampled.trajectory,
                            convention,
                            derivative_threshold=derivative_threshold,
                            merge_window=merge_window,
                            uncertainty=detector_uncertainty,
                        )
                        for convention in CONVENTION_IDS
                    }
                    if phase == 0.0:
                        if sampled.trajectory.checksum != archived_stratum["sampled_checksum"]:
                            raise GridPhaseAuditError(
                                f"phase-zero sampled checksum mismatch for "
                                f"{cell_id} {mode}:{interval:g}"
                            )
                        zero_phase_checksum_checks += 1
                    for left_index, left in enumerate(CONVENTION_IDS[:-1]):
                        for right in CONVENTION_IDS[left_index + 1 :]:
                            pair_id = f"{left}__vs__{right}"
                            comparison = _comparison_record(
                                detected[left].times,
                                detected[right].times,
                                reference_isi=reference_isi,
                                observation_duration=float(
                                    sampled.trajectory.t[-1] - sampled.trajectory.t[0]
                                ),
                                burst_cutoff=burst_cutoff,
                            )
                            classification = str(comparison["classification"]).replace("-", "_")
                            timing = comparison["timing"]
                            unmatched = float(timing["unmatched_fraction"])
                            q95 = _optional_float(timing["percentile95_absolute_shift"])
                            counts = comparison["count_rate"]
                            ledger = comparison["match_ledger"]
                            key = (cell_id, mode, interval, pair_id)
                            if phase == 0.0:
                                archived = archived_stratum["pairwise_comparisons"][pair_id]
                                archived_timing = archived["timing"]
                                if (
                                    classification
                                    != str(archived["classification"]).replace("-", "_")
                                    or not _same_optional_float(
                                        q95,
                                        archived_timing["percentile95_absolute_shift"],
                                    )
                                    or not np.isclose(
                                        unmatched,
                                        float(archived_timing["unmatched_fraction"]),
                                        rtol=0.0,
                                        atol=1e-12,
                                    )
                                ):
                                    raise GridPhaseAuditError(
                                        f"phase-zero pair replay mismatch for {cell_id} "
                                        f"{mode}:{interval:g} {pair_id}"
                                    )
                                phase_zero_by_key[key] = classification
                                zero_phase_checks += 1
                            rows.append(
                                {
                                    "artifact_status": "POST_CONFIRMATORY_SENSITIVITY",
                                    "post_hoc": True,
                                    "scope": scope,
                                    "cell_id": cell_id,
                                    "model": model,
                                    "regime": regime,
                                    "sample_mode": mode,
                                    "sample_interval": format(interval, ".17g"),
                                    "pair_id": pair_id,
                                    "left_convention": left,
                                    "right_convention": right,
                                    "grid_phase_fraction": format(phase, ".17g"),
                                    "grid_origin_offset": format(phase * interval, ".17g"),
                                    "classification": classification,
                                    "display_classification": DISPLAY_CLASSIFICATION[
                                        classification
                                    ],
                                    "phase_zero_classification": "",
                                    "classification_differs_from_phase_zero": False,
                                    "base_row_changes_across_phases": False,
                                    "reference_median_isi": format(reference_isi, ".17g"),
                                    "q95_absolute_shift": (
                                        "" if q95 is None else format(q95, ".17g")
                                    ),
                                    "q95_normalized_isi": (
                                        "" if q95 is None else format(q95 / reference_isi, ".17g")
                                    ),
                                    "unmatched_fraction": format(unmatched, ".17g"),
                                    "left_count": int(counts["left_count"]),
                                    "right_count": int(counts["right_count"]),
                                    "matched_pairs": sum(
                                        record["status"] == "matched" for record in ledger
                                    ),
                                }
                            )

    classifications_by_key: dict[tuple[str, str, float, str], set[str]] = defaultdict(set)
    for row in rows:
        key = (
            str(row["cell_id"]),
            str(row["sample_mode"]),
            float(row["sample_interval"]),
            str(row["pair_id"]),
        )
        classifications_by_key[key].add(str(row["classification"]))
    for row in rows:
        key = (
            str(row["cell_id"]),
            str(row["sample_mode"]),
            float(row["sample_interval"]),
            str(row["pair_id"]),
        )
        zero = phase_zero_by_key[key]
        row["phase_zero_classification"] = zero
        row["classification_differs_from_phase_zero"] = row["classification"] != zero
        row["base_row_changes_across_phases"] = len(classifications_by_key[key]) > 1

    base_scope_counts: dict[str, Counter[str]] = defaultdict(Counter)
    base_cell_counts: dict[str, Counter[str]] = defaultdict(Counter)
    for key, values in classifications_by_key.items():
        cell_id = key[0]
        scope = "analytic_control" if cell_id.startswith("analytic:") else "canonical"
        changed = len(values) > 1
        base_scope_counts[scope]["total"] += 1
        base_scope_counts[scope]["changed"] += int(changed)
        base_cell_counts[cell_id]["total"] += 1
        base_cell_counts[cell_id]["changed"] += int(changed)

    by_phase_scope: dict[str, dict[str, Counter[str]]] = defaultdict(
        lambda: defaultdict(Counter)
    )
    transitions: dict[str, Counter[str]] = defaultdict(Counter)
    canonical_cells_by_phase: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        phase_key = str(row["grid_phase_fraction"])
        scope = str(row["scope"])
        classification = str(row["classification"])
        by_phase_scope[phase_key][scope][classification] += 1
        transitions[scope][
            f"{row['phase_zero_classification']}->{classification}"
        ] += int(bool(row["classification_differs_from_phase_zero"]))
        if scope == "canonical" and classification == "unsafe":
            canonical_cells_by_phase[phase_key].add(str(row["cell_id"]))

    summary = {
        "schema_version": 1,
        "artifact_status": "POST_CONFIRMATORY_SENSITIVITY",
        "post_hoc": True,
        "input_run_id": input_run_id,
        "question": (
            "How do pair classifications change when the sampling grid is shifted "
            "through eight equally spaced phases while all other operations remain fixed?"
        ),
        "phase_fractions": list(PHASE_FRACTIONS),
        "classification_display_map": DISPLAY_CLASSIFICATION,
        "denominators": {
            "cells": len(inventory),
            "canonical_cells": 6,
            "analytic_controls": 4,
            "base_pair_strata": len(classifications_by_key),
            "phase_evaluations": len(rows),
        },
        "zero_phase_reproduction": {
            "sampled_trajectory_checksums_matched": zero_phase_checksum_checks,
            "pair_classifications_and_metrics_matched": zero_phase_checks,
            "passed": zero_phase_checksum_checks == 140 and zero_phase_checks == 3920,
        },
        "base_rows_changing_category": {
            scope: dict(counts) for scope, counts in sorted(base_scope_counts.items())
        },
        "cells": {
            cell_id: dict(counts) for cell_id, counts in sorted(base_cell_counts.items())
        },
        "classification_counts_by_phase_and_scope": {
            phase: {
                scope: {name: counts[name] for name in CLASSIFICATIONS}
                for scope, counts in sorted(scopes.items())
            }
            for phase, scopes in sorted(by_phase_scope.items(), key=lambda item: float(item[0]))
        },
        "nonzero_transitions_from_phase_zero": {
            scope: dict(sorted(counts.items()))
            for scope, counts in sorted(transitions.items())
        },
        "canonical_cells_with_event_set_discordance_by_phase": {
            phase: {
                "count": len(cells),
                "cells": sorted(cells),
            }
            for phase, cells in sorted(
                canonical_cells_by_phase.items(), key=lambda item: float(item[0])
            )
        },
        "interpretation_boundary": (
            "This post-confirmatory sweep measures sensitivity to grid alignment in the "
            "finite benchmark. It is not a population estimate or a replacement for the "
            "frozen phase-zero analysis."
        ),
    }
    if not summary["zero_phase_reproduction"]["passed"]:
        raise GridPhaseAuditError("phase-zero reproduction denominator mismatch")
    return rows, summary, inputs


def write_outputs(
    output_dir: Path,
    rows: list[dict[str, Any]],
    summary: dict[str, Any],
    inputs: dict[str, str],
) -> None:
    output_dir = prepare_empty_output_directory(output_dir)
    pairwise_bytes = _csv_bytes(rows)
    summary_bytes = _stable_json_bytes(summary)
    outputs = {
        "grid_phase_pairwise.csv": hashlib.sha256(pairwise_bytes).hexdigest(),
        "summary.json": hashlib.sha256(summary_bytes).hexdigest(),
    }
    write_new_bytes(output_dir / "grid_phase_pairwise.csv", pairwise_bytes)
    write_new_bytes(output_dir / "summary.json", summary_bytes)
    manifest = {
        "schema_version": 1,
        "artifact_status": "POST_CONFIRMATORY_SENSITIVITY",
        "input_run_id": summary["input_run_id"],
        "generator": {
            "path": "validation/grid_phase_sensitivity.py",
            "sha256": _sha256(Path(__file__)),
        },
        "input_checksums": inputs,
        "output_checksums": outputs,
        "reproduction_command": (
            "uv run python validation/grid_phase_sensitivity.py --write"
        ),
    }
    write_new_bytes(output_dir / "manifest.json", _stable_json_bytes(manifest))


def check_outputs(
    output_dir: Path,
    rows: list[dict[str, Any]],
    summary: dict[str, Any],
    inputs: dict[str, str],
) -> None:
    output_dir = output_dir.resolve(strict=True)
    expected_payloads = {
        "grid_phase_pairwise.csv": _csv_bytes(rows),
        "summary.json": _stable_json_bytes(summary),
    }
    manifest = _load_json(output_dir / "manifest.json")
    if manifest.get("input_checksums") != inputs:
        raise GridPhaseAuditError("archived grid-phase input checksum map has drifted")
    generator = manifest.get("generator", {})
    if generator.get("sha256") != _sha256(Path(__file__)):
        raise GridPhaseAuditError("archived grid-phase generator checksum has drifted")
    for name, expected in expected_payloads.items():
        path = output_dir / name
        if path.read_bytes() != expected:
            raise GridPhaseAuditError(f"archived grid-phase output differs: {name}")
        if manifest.get("output_checksums", {}).get(name) != hashlib.sha256(
            expected
        ).hexdigest():
            raise GridPhaseAuditError(f"archived grid-phase checksum differs: {name}")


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
    rows, summary, inputs = run_audit(
        raw_manifest_path=args.raw_manifest,
        config_path=args.config,
        models_path=args.models,
    )
    if args.write:
        write_outputs(args.output_dir, rows, summary, inputs)
    if args.check:
        check_outputs(args.output_dir, rows, summary, inputs)
    print(json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False))


if __name__ == "__main__":
    main()
