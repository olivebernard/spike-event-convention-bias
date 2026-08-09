from __future__ import annotations

import json
import subprocess
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
import yaml

from spikebias.manifests import canonical_json_bytes, checksum_file
from validation.analysis_pipeline import (
    BLINDING_SEED,
    CONVENTION_IDS,
    EXPECTED_PAIR_IDS,
    AnalysisValidationError,
    _aggregate_strata,
    analyze_run,
    deterministic_blind_mapping,
    pairwise_label_invariant_signature,
    validate_completed_run,
)


def _write_canonical(path: Path, value: object) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = canonical_json_bytes(value)
    path.write_bytes(payload)
    return sha256(payload).hexdigest()


def _van_rossum(left: list[float], right: list[float], tau: float) -> float:
    first = np.asarray(left, dtype=float)
    second = np.asarray(right, dtype=float)

    def kernel(a: np.ndarray, b: np.ndarray) -> float:
        if not len(a) or not len(b):
            return 0.0
        return float(np.exp(-np.abs(a[:, None] - b[None, :]) / tau).sum())

    squared = 0.5 * kernel(first, first) + 0.5 * kernel(second, second) - kernel(
        first, second
    )
    return float(np.sqrt(max(squared, 0.0)))


def _pair_record(shift: float = 0.05, *, unsafe: bool = False) -> dict[str, object]:
    if unsafe:
        ledger = [
            {
                "left_index": 0,
                "right_index": 0,
                "left_time": 1.0,
                "right_time": 1.0,
                "cost": 0.0,
                "status": "matched",
                "reason": "fixture_match",
            },
            {
                "left_index": 1,
                "right_index": None,
                "left_time": 21.0,
                "right_time": None,
                "cost": 1.0,
                "status": "unmatched",
                "reason": "fixture_left_only",
            },
        ]
        signed = [0.0]
        unmatched = 1.0 / 3.0
        left_count, right_count = 2, 1
        classification = "unsafe"
        left_events, right_events = [1.0, 21.0], [1.0]
    else:
        ledger = [
            {
                "left_index": index,
                "right_index": index,
                "left_time": 1.0 + 20.0 * index,
                "right_time": 1.0 + 20.0 * index + shift,
                "cost": abs(shift) / 5.0,
                "status": "matched",
                "reason": "fixture_match",
            }
            for index in range(2)
        ]
        signed = [shift, shift]
        unmatched = 0.0
        left_count = right_count = 2
        classification = "safe" if abs(shift) <= 0.1 else "timing-sensitive"
        left_events = [1.0, 21.0]
        right_events = [1.0 + shift, 21.0 + shift]
    absolute = [abs(value) for value in signed]
    distances = {
        "0.02_isi": _van_rossum(left_events, right_events, 0.4),
        "0.05_isi": _van_rossum(left_events, right_events, 1.0),
        "0.10_isi": _van_rossum(left_events, right_events, 2.0),
    }
    return {
        "timing": {
            "signed_shifts": signed,
            "absolute_shifts": absolute,
            "normalized_shifts": [value / 20.0 for value in signed],
            "median_signed_shift": sum(signed) / len(signed),
            "percentile95_absolute_shift": max(absolute),
            "unmatched_fraction": unmatched,
        },
        "count_rate": {
            "left_count": left_count,
            "right_count": right_count,
            "count_change": right_count - left_count,
            "left_rate": left_count / 40.0,
            "right_rate": right_count / 40.0,
            "rate_change": (right_count - left_count) / 40.0,
            "median_isi_change": 0.0,
        },
        "burst_label_change_fraction": 0.0,
        "burst_cutoff": 10.0,
        "van_rossum": distances,
        "van_rossum_tau": {
            "0.02_isi": 0.4,
            "0.05_isi": 1.0,
            "0.10_isi": 2.0,
        },
        "normalized_van_rossum_primary": distances["0.05_isi"],
        "phase_locking": {
            "magnitude": 1.0,
            "mean_lag_radians": shift / 20.0,
            "matched_pairs": len(signed),
        },
        "classification": classification,
        "classification_reason": "fixture_frozen_rule",
        "match_ledger": ledger,
        "matching_sensitivity_0.10_isi": {
            "unmatched_fraction": unmatched,
            "match_ledger": ledger,
        },
    }


def _pair_map(*, one_unsafe: bool = False, incomplete: bool = False) -> dict[str, object]:
    result: dict[str, object] = {}
    for index, pair_id in enumerate(EXPECTED_PAIR_IDS):
        if incomplete and index == len(EXPECTED_PAIR_IDS) - 1:
            continue
        left, right = pair_id.split("__vs__")
        result[pair_id] = {
            "left_convention": left,
            "right_convention": right,
            **_pair_record(unsafe=one_unsafe and index == 0),
        }
    return result


def _detection_record(
    convention_id: str,
    *,
    window: float,
    event_count: int = 2,
    suppressed_count: int = 0,
) -> dict[str, object]:
    events = [
        {
            "time": 1.0 + 20.0 * index,
            "sample_index": index,
            "interpolation": "fixture",
            "uncertainty": 0.003,
            "flags": [],
        }
        for index in range(event_count)
    ]
    suppressed = [
        {
            "time": 2.0 + 20.0 * index,
            "sample_index": index,
            "interpolation": "fixture",
            "uncertainty": 0.003,
            "flags": [],
            "reason": "merge_window",
        }
        for index in range(suppressed_count)
    ]
    return {
        "convention_id": convention_id,
        "event_count": event_count,
        "events": events,
        "suppressed_count": suppressed_count,
        "suppressed": suppressed,
        "metadata": {
            "merge_rule": {
                "window": window,
                "unit": "ms",
                "representative": "first",
            }
        },
    }


def _make_fixture(tmp_path: Path, *, incomplete_pair_map: bool = False) -> tuple[Path, Path]:
    repository = tmp_path / "repository"
    config_directory = repository / "configs"
    config_directory.mkdir(parents=True)
    config = {
        "run_kind": "confirmatory",
        "master_seed": 13014,
        "conventions": [
            "vth_low_root",
            "vth_mid_root",
            "vth_high_root",
            "vth_mid_grid",
            "vth_mid_linear",
            "vpeak_quadratic",
            "dvdt_peak_quadratic",
            "dvdt_threshold_linear",
        ],
        "sample_modes": ["point"],
        "sample_intervals_physical_ms": [0.1],
        "sample_intervals_model_time": [0.1],
        "models": {
            "analytic": ["transverse", "shape_only_prc"],
            "synthetic_pair": ["ranking_reversal_control"],
        },
        "derivative_thresholds": {"analytic:transverse": 4.0},
        "detector_tolerances": {"analytic:transverse": 0.003},
    }
    config_path = config_directory / "confirmatory.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    auxiliary = {
        "models_config": config_directory / "models.yaml",
        "conventions_config": config_directory / "conventions.yaml",
        "analytic_controls_config": config_directory / "analytic_controls.yaml",
        "event_metadata_schema": config_directory / "event_metadata.schema.json",
        "environment_lock": repository / "uv.lock",
    }
    for name, path in auxiliary.items():
        path.write_text(f"{name}\n", encoding="utf-8")

    trajectory_checksum = "1" * 64
    standard = {
        "schema_version": 2,
        "model": "analytic",
        "regime": "transverse",
        "cell_id": "analytic:transverse",
        "run_kind": "confirmatory",
        "trajectory_checksum": trajectory_checksum,
        "reference_median_isi": 20.0,
        "derivative_threshold": 4.0,
        "derivative_calibration": "frozen_numeric_config",
        "detector_uncertainty": 0.003,
        "reference_refinement": {
            "accepted": True,
            "refinements": 2,
            "method": "analytic_output_spacing_halving",
            "coarse_change": 0.002,
            "fine_change": 0.0002,
            "error_limit": 0.001,
            "stable_decrease": True,
            "reason": "accepted",
        },
        "conventions": {
            convention_id: {
                **_detection_record(convention_id, window=1.0),
                "against_reference": _pair_record(),
                "merge_sensitivity": {
                    "zero_window": _detection_record(convention_id, window=0.0),
                    "primary_window": 1.0,
                    "double_window": _detection_record(
                        convention_id,
                        window=2.0,
                        event_count=1,
                        suppressed_count=1,
                    ),
                },
            }
            for convention_id in CONVENTION_IDS
        },
        "pairwise_comparisons": _pair_map(incomplete=incomplete_pair_map),
        "sampling_strata": {
            "point:0.1": {
                "pairwise_comparisons": _pair_map(one_unsafe=True),
            }
        },
    }
    left = [1.0, 1.0, 1.0]
    right = [-1.0, 1.0, -1.0]
    difference = [b - a for a, b in zip(left, right, strict=True)]
    prc = {
        "schema_version": 2,
        "model": "analytic",
        "regime": "shape_only_prc",
        "cell_id": "analytic:shape_only_prc",
        "run_kind": "confirmatory",
        "control": "shape_only_prc",
        "phase": [0.0, 0.5, 1.0],
        "peak_shift": left,
        "middle_threshold_shift": right,
        "error_budget": 1e-6,
        "comparison": {
            "left_type": "type_i",
            "right_type": "type_ii",
            "reversal": True,
            "rms_difference": (sum(value**2 for value in difference) / 3.0) ** 0.5,
            "max_absolute_difference": max(abs(value) for value in difference),
        },
        "reference_refinement": {"accepted": True, "refinements": 2},
    }
    event_sets = {
        "peak_condition_a": {"left": [0.0], "right": [2.0]},
        "peak_condition_b": {"left": [0.0], "right": [1.0]},
        "mid_condition_a": {"left": [0.0], "right": [1.0]},
        "mid_condition_b": {"left": [0.0], "right": [2.0]},
    }
    taus = {"0.02_isi": 0.4, "0.05_isi": 1.0, "0.10_isi": 2.0}
    synchrony = {
        "schema_version": 2,
        "model": "synthetic_pair",
        "regime": "ranking_reversal_control",
        "cell_id": "synthetic_pair:ranking_reversal_control",
        "run_kind": "confirmatory",
        "taus": taus,
        "event_sets": event_sets,
        "distances": {
            tau_label: {
                event_label: _van_rossum(events["left"], events["right"], tau)
                for event_label, events in event_sets.items()
            }
            for tau_label, tau in taus.items()
        },
        "tie_budget": 1e-12,
        "ranking_reversal": True,
        "reference_refinement": {"accepted": True, "refinements": 2},
    }

    run_directory = repository / "results" / "raw" / "confirmatory-fixture"
    artifacts = {
        "analytic__transverse.json": standard,
        "analytic__shape_only_prc.json": prc,
        "synthetic_pair__ranking_reversal_control.json": synchrony,
    }
    artifact_checksums = {
        name: _write_canonical(run_directory / name, value)
        for name, value in artifacts.items()
    }
    summary = {
        "run_id": "confirmatory-fixture",
        "status": "complete",
        "elapsed_seconds": 1.0,
        "attempted_cells": 3,
        "configured_cells": 3,
        "failures": [],
    }
    artifact_checksums["summary.json"] = _write_canonical(
        run_directory / "summary.json", summary
    )
    input_paths = {
        "run_config": config_path,
        **auxiliary,
    }
    environment = {"python": "3.12.10", "platform": "fixture"}
    cell_order = [
        "analytic:transverse",
        "analytic:shape_only_prc",
        "synthetic_pair:ranking_reversal_control",
    ]
    artifact_order = list(artifacts)
    ledger = [
        {
            "cell_id": cell_id,
            "attempt_id": f"fixture:{index + 1:03d}",
            "status": "complete",
            "started_utc": "2026-01-01T00:00:00+00:00",
            "ended_utc": "2026-01-01T00:00:01+00:00",
            "artifact_path": artifact_path,
            "artifact_sha256": artifact_checksums[artifact_path],
            "failure_class": None,
            "reason_code": None,
            "retry_of": None,
        }
        for index, (cell_id, artifact_path) in enumerate(
            zip(cell_order, artifact_order, strict=True)
        )
    ]
    manifest = {
        "schema_version": 1,
        "run_id": "confirmatory-fixture",
        "run_kind": "confirmatory",
        "status": "complete",
        "created_utc": "2026-01-01T00:00:01+00:00",
        "code_commit": "2" * 40,
        "config_path": "configs/confirmatory.yaml",
        "config_sha256": checksum_file(config_path),
        "input_checksums": {
            name: checksum_file(path) for name, path in input_paths.items()
        },
        "seed": 13014,
        "environment": environment,
        "environment_sha256": sha256(canonical_json_bytes(environment)).hexdigest(),
        "git_dirty": False,
        "trajectory_checksums": {"analytic:transverse": trajectory_checksum},
        "artifact_checksums": artifact_checksums,
        "cell_ledger": ledger,
        "failures": [],
    }
    manifest_path = run_directory / "manifest.json"
    _write_canonical(manifest_path, manifest)
    return repository, manifest_path


def _read_csv(path: Path) -> list[dict[str, str]]:
    import csv

    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def test_analysis_derives_all_grains_and_is_bitwise_deterministic(tmp_path: Path) -> None:
    repository, manifest = _make_fixture(tmp_path)
    first = tmp_path / "derived-a"
    second = tmp_path / "derived-b"
    analyze_run(manifest, first, repository_root=repository)
    analyze_run(manifest, second, repository_root=repository)

    assert (first / "analysis_manifest.json").read_bytes() == (
        second / "analysis_manifest.json"
    ).read_bytes()
    pairs = _read_csv(first / "pairwise_comparisons.csv")
    assert len(pairs) == 56
    assert sum(row["stratum_type"] == "dense" for row in pairs) == 28
    blinded = _read_csv(first / "blinded_pairwise_comparisons.csv")
    assert len(blinded) == 56
    assert all("vth_" not in row["blind_pair_id"] for row in blinded)
    assert pairwise_label_invariant_signature(pairs) == pairwise_label_invariant_signature(
        blinded
    )
    matcher = _read_csv(first / "matching_sensitivity.csv")
    assert len(matcher) == 56
    assert {row["cost_scale_isi_fraction"] for row in matcher} == {"0.10000000000000001"}
    strata = _read_csv(first / "stratum_classifications.csv")
    assert len(strata) == 2
    assert next(row for row in strata if row["stratum_type"] == "dense")[
        "classification"
    ] == "safe"
    assert next(row for row in strata if row["stratum_type"] == "sampled")[
        "classification"
    ] == "unsafe"
    cells = _read_csv(first / "cell_classifications.csv")
    assert cells[0]["classification"] == "unsafe"
    assert cells[0]["pair_row_count"] == "56"
    merge = _read_csv(first / "dense_merge_sensitivity.csv")
    assert len(merge) == 8
    assert {row["double_count_change_from_primary"] for row in merge} == {"-1"}
    calibration = _read_csv(first / "calibration_refinement.csv")
    assert len(calibration) == 1
    assert calibration[0]["upstroke_peak_derivative_proxy"] == "20"
    assert calibration[0]["detector_tolerance"] == "0.0030000000000000001"

    counts = _read_csv(first / "exact_counts.csv")
    unsafe = next(
        row
        for row in counts
        if row["family"] == "standard_cells"
        and row["scope"] == "all"
        and row["outcome"] == "unsafe"
    )
    assert (unsafe["numerator"], unsafe["denominator"]) == ("1", "1")
    assert unsafe["wilson_95_lower"] and unsafe["wilson_95_upper"]
    assert len(_read_csv(first / "analytic_prc_controls.csv")) == 1
    assert len(_read_csv(first / "synthetic_synchrony_controls.csv")) == 3

    bootstrap = _read_csv(first / "bootstrap_intervals.csv")
    unsafe_bootstrap = next(row for row in bootstrap if row["metric"] == "unsafe_fraction")
    assert unsafe_bootstrap["point_estimate"] == "1"
    assert unsafe_bootstrap["draws"] == "5000"
    assert unsafe_bootstrap["seed"] == "13014"
    assert b"p_value" not in (first / "analysis_tables.json").read_bytes()
    analysis_manifest = __import__("json").loads(
        (first / "analysis_manifest.json").read_text(encoding="utf-8")
    )
    assert analysis_manifest["schema_version"] == 2
    assert analysis_manifest["source_run_code_commit"] == "2" * 40
    assert analysis_manifest["source_config_sha256"] == checksum_file(
        repository / "configs" / "confirmatory.yaml"
    )
    assert len(analysis_manifest["analysis_environment_sha256"]) == 64
    assert analysis_manifest["analysis_start_git_dirty"] is None
    assert analysis_manifest["blinding_seed"] == BLINDING_SEED
    assert len(analysis_manifest["blind_mapping_sha256"]) == 64


def test_operating_stratum_grain_is_10_by_15_and_uses_worst_pair_priority() -> None:
    rows: list[dict[str, object]] = []
    for cell_index in range(10):
        for stratum_index in range(15):
            stratum_id = (
                "dense_reference"
                if stratum_index == 0
                else f"point:{stratum_index / 100:g}"
            )
            for pair_index, pair_id in enumerate(EXPECTED_PAIR_IDS):
                unsafe = cell_index == 3 and stratum_index == 7 and pair_index == 5
                rows.append(
                    {
                        "cell_id": f"model_{cell_index}:regime",
                        "model": f"model_{cell_index}",
                        "regime": "regime",
                        "trajectory_checksum": f"{cell_index:x}" * 64,
                        "stratum_id": stratum_id,
                        "stratum_type": "dense" if stratum_index == 0 else "sampled",
                        "sample_mode": None if stratum_index == 0 else "point",
                        "sample_interval": (
                            None if stratum_index == 0 else stratum_index / 100
                        ),
                        "pair_id": pair_id,
                        "classification": "unsafe" if unsafe else "safe",
                        "q95_absolute_shift": 0.1,
                        "q95_normalized_isi": 0.005,
                        "unmatched_fraction": 0.2 if unsafe else 0.0,
                        "count_change": 1 if unsafe else 0,
                        "burst_label_change_fraction": 0.0,
                        "normalized_van_rossum_primary": 0.01,
                    }
                )
    strata = _aggregate_strata("fixture", rows)
    assert len(strata) == 150
    assert all(row["pair_count"] == 28 for row in strata)
    unsafe = [
        row
        for row in strata
        if row["cell_id"] == "model_3:regime" and row["classification"] == "unsafe"
    ]
    assert len(unsafe) == 1
    assert unsafe[0]["unsafe_pair_count"] == 1
    assert unsafe[0]["max_absolute_count_change"] == 1


def test_arbitrary_convention_label_permutation_preserves_pairwise_estimands() -> None:
    rows: list[dict[str, object]] = []
    for index, pair_id in enumerate(EXPECTED_PAIR_IDS):
        left, right = pair_id.split("__vs__", maxsplit=1)
        rows.append(
            {
                "cell_id": "fixture:cell",
                "stratum_id": "dense_reference",
                "pair_id": pair_id,
                "left_convention": left,
                "right_convention": right,
                "classification": "unsafe" if index == 2 else "safe",
                "unmatched_fraction": 0.25 if index == 2 else 0.0,
                "q95_absolute_shift": 0.01 * index,
                "left_count": 3,
                "right_count": 2 if index == 2 else 3,
            }
        )
    permutation = dict(zip(CONVENTION_IDS, reversed(CONVENTION_IDS), strict=True))
    permuted = [
        {
            **row,
            "pair_id": (
                f"{permutation[str(row['left_convention'])]}__vs__"
                f"{permutation[str(row['right_convention'])]}"
            ),
            "left_convention": permutation[str(row["left_convention"])],
            "right_convention": permutation[str(row["right_convention"])],
        }
        for row in rows
    ]
    assert pairwise_label_invariant_signature(rows) == pairwise_label_invariant_signature(
        permuted
    )
    changed = [dict(row) for row in permuted]
    changed[0]["q95_absolute_shift"] = 99.0
    assert pairwise_label_invariant_signature(rows) != pairwise_label_invariant_signature(
        changed
    )


def test_blind_mapping_is_seeded_sha256_rank_and_stable() -> None:
    mapping = deterministic_blind_mapping()
    expected_order = sorted(
        CONVENTION_IDS,
        key=lambda value: sha256(f"{BLINDING_SEED}|{value}".encode()).hexdigest(),
    )
    assert mapping == {
        convention_id: f"K{index:02d}"
        for index, convention_id in enumerate(expected_order, start=1)
    }
    assert set(mapping.values()) == {f"K{index:02d}" for index in range(1, 9)}
    assert (
        sha256(
            json.dumps(mapping, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        == "210148c96aec6fc02111d2da2b4c9c296c76e4dcd4ee933fb1f6fee97a5e5a84"
    )


def test_analysis_provenance_captures_clean_state_before_creating_outputs(
    tmp_path: Path,
) -> None:
    repository, manifest = _make_fixture(tmp_path)
    commands = (
        ["git", "init"],
        ["git", "config", "user.email", "analysis-fixture@invalid.example"],
        ["git", "config", "user.name", "Analysis Fixture"],
        ["git", "add", "."],
        ["git", "commit", "-m", "fixture"],
    )
    for command in commands:
        subprocess.run(
            command,
            cwd=repository,
            capture_output=True,
            text=True,
            check=True,
        )
    expected_commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repository,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    destination = repository / "results" / "derived" / "confirmatory-fixture"
    output = analyze_run(manifest, destination, repository_root=repository)
    analysis_manifest = __import__("json").loads(output.read_text(encoding="utf-8"))
    assert analysis_manifest["analysis_code_commit"] == expected_commit
    assert analysis_manifest["analysis_start_git_dirty"] is False
    assert subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=repository,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def test_validation_rejects_checksum_corruption(tmp_path: Path) -> None:
    repository, manifest = _make_fixture(tmp_path)
    corrupted = manifest.parent / "analytic__transverse.json"
    corrupted.write_bytes(corrupted.read_bytes() + b" ")
    with pytest.raises(AnalysisValidationError, match="checksum mismatch"):
        validate_completed_run(manifest, repository_root=repository)


def test_validation_rejects_incomplete_pair_inventory(tmp_path: Path) -> None:
    repository, manifest = _make_fixture(tmp_path, incomplete_pair_map=True)
    with pytest.raises(AnalysisValidationError, match="exactly the 28 legitimate pairs"):
        validate_completed_run(manifest, repository_root=repository)
