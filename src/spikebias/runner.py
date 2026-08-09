"""Bounded pilot execution over frozen configs."""

from __future__ import annotations

import json
import re
from dataclasses import asdict
from datetime import UTC, datetime
from itertools import combinations
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import yaml

from .controls import (
    analytic_controls,
    shape_only_prc_control,
    synthetic_pair_event_times,
)
from .events import CONVENTION_IDS, calibrate_derivative_threshold, detect_events
from .manifests import (
    build_manifest,
    checksum_file,
    write_immutable_json,
)
from .matching import match_events
from .metrics import (
    burst_label_change,
    classify_cell,
    count_metrics,
    normalized_downstream_sensitivity,
    phase_locking,
    phase_resolved_prc_difference,
    synchrony_ranking_reversal,
    timing_metrics,
    van_rossum_distance,
)
from .models import (
    SolverSettings,
    simulate_hindmarsh_rose,
    simulate_hodgkin_huxley,
    simulate_izhikevich,
    simulate_morris_lecar,
)
from .sampling import ANTIALIAS_SETTLING_TOLERANCE, sample_trajectory
from .trajectory import Trajectory
from .validation import assess_reference_refinement

_CELL_IDENTIFIER_PATTERN = re.compile(
    r"[A-Za-z0-9](?:[A-Za-z0-9_-]{0,62}[A-Za-z0-9])?"
)
_MODEL_OUTPUT_DT = {
    "hodgkin_huxley": 0.002,
    "morris_lecar": 0.002,
    "izhikevich": 0.002,
    "hindmarsh_rose": 0.005,
}


def _validate_cell_identifier_component(value: Any, *, label: str) -> str:
    """Return a filesystem-safe model or regime identifier."""

    if not isinstance(value, str) or _CELL_IDENTIFIER_PATTERN.fullmatch(value) is None:
        raise ValueError(
            f"{label} must be a 1-64 character ASCII identifier containing only "
            "letters, digits, underscores, or hyphens, with an alphanumeric first "
            "and last character"
        )
    return value


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"configuration must contain a mapping: {path}")
    return value


def _trim(trajectory: Trajectory, discard: float) -> Trajectory:
    selected = trajectory.t >= discard
    t = trajectory.t[selected]
    t = t - t[0]
    return Trajectory(
        t,
        trajectory.v[selected],
        model=trajectory.model,
        regime=trajectory.regime,
        time_unit=trajectory.time_unit,
        voltage_unit=trajectory.voltage_unit,
        state={key: values[selected] for key, values in trajectory.state.items()},
        annotations={**trajectory.annotations, "transient_discard": discard},
    )


def _json_safe(value: Any) -> Any:
    """Convert NumPy values and non-finite estimands to strict JSON values."""

    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _preflight_reference_allocations(
    cells: list[tuple[str, str]],
    model_spec: dict[str, Any],
    *,
    max_reference_points: int,
    prc_phases: int,
) -> None:
    """Reject oversized configured arrays before allocating them."""

    if prc_phases > max_reference_points:
        raise MemoryError(
            "PRC phase grid exceeds max_reference_points "
            f"({prc_phases} > {max_reference_points})"
        )
    for model, regime in cells:
        if model in {"analytic", "synthetic_pair"}:
            continue
        if model not in _MODEL_OUTPUT_DT:
            raise ValueError(f"unsupported model {model!r}")
        try:
            parameters = model_spec[model]["regimes"][regime]
            duration = float(parameters["duration"])
            discard = float(parameters["discard"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid model specification for {model}:{regime}") from exc
        if not np.isfinite(duration) or duration <= 0.0:
            raise ValueError(f"duration must be finite and positive for {model}:{regime}")
        if not np.isfinite(discard) or not 0.0 <= discard < duration:
            raise ValueError(f"discard must lie in [0, duration) for {model}:{regime}")
        finest_dt = _MODEL_OUTPUT_DT[model] / 4.0
        point_count = int(np.floor(duration / finest_dt + 1e-10)) + 1
        if point_count > max_reference_points:
            raise MemoryError(
                "reference refinement exceeds max_reference_points before allocation "
                f"for {model}:{regime} ({point_count} > {max_reference_points})"
            )


def _within_window(times: np.ndarray, start: float, stop: float) -> np.ndarray:
    return times[(times >= start) & (times <= stop)]


def _detection_record(result: Any) -> dict[str, Any]:
    return {
        "convention_id": result.convention_id,
        "event_count": len(result.events),
        "events": [asdict(event) for event in result.events],
        "suppressed_count": len(result.suppressed),
        "suppressed": [asdict(event) for event in result.suppressed],
        "metadata": result.metadata,
    }


def _comparison_record(
    left_times: np.ndarray,
    right_times: np.ndarray,
    *,
    reference_isi: float,
    observation_duration: float,
    burst_cutoff: float,
) -> dict[str, Any]:
    primary_match = match_events(
        left_times,
        right_times,
        reference_median_isi=reference_isi,
        cost_scale_fraction=0.25,
    )
    sensitive_match = match_events(
        left_times,
        right_times,
        reference_median_isi=reference_isi,
        cost_scale_fraction=0.10,
    )
    timing = timing_metrics(primary_match)
    counts = count_metrics(
        left_times,
        right_times,
        observation_duration=observation_duration,
    )
    tau_values = {
        label: fraction * reference_isi
        for label, fraction in (("0.02_isi", 0.02), ("0.05_isi", 0.05), ("0.10_isi", 0.10))
    }
    distances = {
        label: van_rossum_distance(left_times, right_times, tau=tau)
        for label, tau in tau_values.items()
    }
    locking = phase_locking(left_times, right_times, reference_isi=reference_isi)
    burst_change = burst_label_change(
        left_times,
        right_times,
        max_within_burst_isi=burst_cutoff,
        reference_median_isi=reference_isi,
    )
    if primary_match.unmatched_fraction > 0.0:
        cell_class = "unsafe"
        classification_reason = "unmatched_or_count_difference"
    elif np.isfinite(timing.percentile95_absolute_shift):
        cell_class = classify_cell(
            unmatched_fraction=primary_match.unmatched_fraction,
            categorical_reversal=False,
            percentile95_absolute_shift=timing.percentile95_absolute_shift,
            median_reference_isi=reference_isi,
            metric_time_scale=tau_values["0.05_isi"],
        )
        classification_reason = "frozen_materiality_rule"
    else:
        cell_class = "non_evaluable"
        classification_reason = "no_matched_events"
    return _json_safe(
        {
            "timing": asdict(timing),
            "count_rate": asdict(counts),
            "burst_label_change_fraction": burst_change,
            "burst_cutoff": burst_cutoff,
            "van_rossum": distances,
            "van_rossum_tau": tau_values,
            "normalized_van_rossum_primary": normalized_downstream_sensitivity(
                distances["0.05_isi"], fixed_scale=1.0
            ),
            "phase_locking": asdict(locking),
            "classification": cell_class,
            "classification_reason": classification_reason,
            "match_ledger": [asdict(row) for row in primary_match.ledger],
            "matching_sensitivity_0.10_isi": {
                "unmatched_fraction": sensitive_match.unmatched_fraction,
                "match_ledger": [asdict(row) for row in sensitive_match.ledger],
            },
        }
    )


def _model_trajectory(
    name: str,
    regime: str,
    spec: dict[str, Any],
    *,
    refinement_level: int = 0,
) -> Trajectory:
    if refinement_level not in {0, 1, 2}:
        raise ValueError("refinement_level must be 0, 1, or 2")
    parameters = dict(spec[name]["regimes"][regime])
    duration = float(parameters.pop("duration"))
    discard = float(parameters.pop("discard"))
    current = float(parameters.pop("input_current"))
    factor = 2**refinement_level
    rtol = 1e-10 / (10**refinement_level)
    if name == "hodgkin_huxley":
        trajectory = simulate_hodgkin_huxley(
            current,
            duration,
            SolverSettings(0.002 / factor, rtol=rtol, max_step=0.02 / factor),
            regime=regime,
        )
    elif name == "morris_lecar":
        legacy_parameter_source = spec[name].get("parameter_source")
        trajectory = simulate_morris_lecar(
            current,
            duration,
            SolverSettings(0.002 / factor, rtol=rtol, max_step=0.02 / factor),
            regime=regime,
            legacy_parameter_source_doi=(
                None
                if legacy_parameter_source is None
                else str(legacy_parameter_source)
            ),
            **dict(spec[name]["parameters"]),
        )
    elif name == "izhikevich":
        trajectory = simulate_izhikevich(
            current,
            duration,
            SolverSettings(0.002 / factor, rtol=rtol, max_step=0.02 / factor),
            regime=regime,
            **parameters,
        )
    elif name == "hindmarsh_rose":
        trajectory = simulate_hindmarsh_rose(
            current,
            duration,
            SolverSettings(0.005 / factor, rtol=rtol, max_step=0.05 / factor),
            regime=regime,
            **parameters,
        )
    else:
        raise ValueError(f"unsupported model {name!r}")
    trimmed = _trim(trajectory, discard)
    return Trajectory(
        trimmed.t,
        trimmed.v,
        model=trimmed.model,
        regime=trimmed.regime,
        time_unit=trimmed.time_unit,
        voltage_unit=trimmed.voltage_unit,
        state=trimmed.state,
        annotations={
            **trimmed.annotations,
            "refinement_level": refinement_level,
            "solver_rtol": rtol,
        },
    )


def _analyze(
    trajectory: Trajectory,
    conventions: list[str],
    *,
    sample_intervals: list[float],
    sample_modes: list[str],
    reference_refinement: dict[str, Any] | None = None,
    frozen_derivative_threshold: float | None = None,
    detector_uncertainty: float = 0.0,
    burst_cutoff_isi_fraction: float = 0.5,
) -> dict[str, Any]:
    checksum_before = trajectory.checksum
    levels = None
    if frozen_derivative_threshold is not None:
        derivative_threshold = float(frozen_derivative_threshold)
        if not np.isfinite(derivative_threshold) or derivative_threshold <= 0.0:
            raise ValueError("frozen derivative threshold must be finite and positive")
        derivative_calibration = "frozen_numeric_config"
    else:
        try:
            derivative_threshold = calibrate_derivative_threshold(trajectory)
            derivative_calibration = "0.2_median_pre_peak_rising_derivative"
        except ValueError:
            if trajectory.model != "analytic":
                raise
            derivative = np.gradient(trajectory.v, trajectory.t, edge_order=2)
            derivative_threshold = 0.2 * float(np.max(derivative))
            derivative_calibration = "0.2_exact_control_rising_derivative_peak"
    merge_window = 2.0 if trajectory.time_unit == "model_time" else 1.0
    detected = {
        convention: detect_events(
            trajectory,
            convention,
            thresholds=levels,
            derivative_threshold=derivative_threshold,
            merge_window=merge_window,
            uncertainty=detector_uncertainty,
        )
        for convention in conventions
    }
    unmerged = {
        convention: detect_events(
            trajectory,
            convention,
            thresholds=levels,
            derivative_threshold=derivative_threshold,
            merge_window=0.0,
            uncertainty=detector_uncertainty,
        )
        for convention in conventions
    }
    doubled_merge = {
        convention: detect_events(
            trajectory,
            convention,
            thresholds=levels,
            derivative_threshold=derivative_threshold,
            merge_window=2.0 * merge_window,
            uncertainty=detector_uncertainty,
        )
        for convention in conventions
    }
    reference = unmerged["vth_mid_root"].times
    reference_convention = "vth_mid_root"
    if len(reference) < 2:
        peak_reference = unmerged["vpeak_quadratic"].times
        if trajectory.model != "analytic" or len(peak_reference) == 0:
            raise ValueError("fewer than two reference events after transient")
        reference = peak_reference
        reference_convention = "vpeak_quadratic"
        reference_isi = float(trajectory.annotations.get("reference_isi", 20.0))
    else:
        reference_isi = float(np.median(np.diff(reference)))
    if not np.isfinite(burst_cutoff_isi_fraction) or not (
        0.0 < burst_cutoff_isi_fraction < 1.0
    ):
        raise ValueError("burst cutoff ISI fraction must lie between zero and one")
    burst_cutoff = burst_cutoff_isi_fraction * reference_isi
    if reference_refinement is None:
        if trajectory.model == "analytic" and trajectory.regime in {
            "transverse",
            "asymmetric",
        }:
            first = analytic_controls(dt=trajectory.dt / 2.0)[trajectory.regime].trajectory
            second = analytic_controls(dt=trajectory.dt / 4.0)[trajectory.regime].trajectory
            assessment = assess_reference_refinement(
                trajectory,
                first,
                second,
                primary_metric_scale=1.0,
            )
            reference_refinement = {
                **asdict(assessment),
                "refinements": 2,
                "method": "analytic_output_spacing_halving",
            }
        elif trajectory.model == "analytic":
            reference_refinement = {
                "accepted": True,
                "refinements": 2,
                "method": "closed_form_analytic_truth",
                "coarse_change": 0.0,
                "fine_change": 0.0,
                "error_limit": 0.0,
                "stable_decrease": True,
                "reason": "analytic_truth",
            }
        else:
            raise ValueError("model analysis requires a reference-refinement assessment")
    if not reference_refinement.get("accepted", False):
        raise ValueError("NUMERICAL_NONCONVERGENCE: reference refinement was not accepted")

    comparisons: dict[str, Any] = {}
    for convention, result in detected.items():
        comparison = _comparison_record(
            reference,
            result.times,
            reference_isi=reference_isi,
            observation_duration=float(trajectory.t[-1] - trajectory.t[0]),
            burst_cutoff=burst_cutoff,
        )
        comparisons[convention] = {
            **_detection_record(result),
            "against_reference": comparison,
            "merge_sensitivity": {
                "zero_window": _detection_record(unmerged[convention]),
                "primary_window": merge_window,
                "double_window": _detection_record(doubled_merge[convention]),
            },
        }

    pairwise = {
        f"{left}__vs__{right}": {
            "left_convention": left,
            "right_convention": right,
            **_comparison_record(
                detected[left].times,
                detected[right].times,
                reference_isi=reference_isi,
                observation_duration=float(trajectory.t[-1] - trajectory.t[0]),
                burst_cutoff=burst_cutoff,
            ),
        }
        for left, right in combinations(conventions, 2)
    }

    sampling_strata: dict[str, Any] = {}
    for interval in sample_intervals:
        for mode in sample_modes:
            sampled = sample_trajectory(trajectory, float(interval), mode=mode)
            stratum_key = f"{mode}:{interval:g}"
            sampled_detected = {
                convention: detect_events(
                    sampled.trajectory,
                    convention,
                    derivative_threshold=derivative_threshold,
                    merge_window=merge_window,
                    uncertainty=detector_uncertainty,
                )
                for convention in conventions
            }
            stratum_results: dict[str, Any] = {}
            window_start = float(sampled.trajectory.t[0])
            window_stop = float(sampled.trajectory.t[-1])
            for convention in conventions:
                sampled_events = sampled_detected[convention]
                sampling_effect = _comparison_record(
                    _within_window(
                        detected[convention].times,
                        window_start,
                        window_stop,
                    ),
                    sampled_events.times,
                    reference_isi=reference_isi,
                    observation_duration=float(
                        sampled.trajectory.t[-1] - sampled.trajectory.t[0]
                    ),
                    burst_cutoff=burst_cutoff,
                )
                stratum_results[convention] = {
                    **_detection_record(sampled_events),
                    "sampling_effect_against_dense_same_convention": sampling_effect,
                }
            sampled_pairwise = {
                f"{left}__vs__{right}": {
                    "left_convention": left,
                    "right_convention": right,
                    **_comparison_record(
                        sampled_detected[left].times,
                        sampled_detected[right].times,
                        reference_isi=reference_isi,
                        observation_duration=float(
                            sampled.trajectory.t[-1] - sampled.trajectory.t[0]
                        ),
                        burst_cutoff=burst_cutoff,
                    ),
                }
                for left, right in combinations(conventions, 2)
            }
            sampling_strata[stratum_key] = {
                "parent_checksum": sampled.parent_checksum,
                "sampled_checksum": sampled.trajectory.checksum,
                "guard_interval": sampled.guard_interval,
                "analysis_window": [window_start, window_stop],
                "conventions": stratum_results,
                "pairwise_comparisons": sampled_pairwise,
            }
    if trajectory.checksum != checksum_before:
        raise RuntimeError("trajectory checksum changed during detector analysis")
    return _json_safe({
        "schema_version": 2,
        "model": trajectory.model,
        "regime": trajectory.regime,
        "trajectory_checksum": trajectory.checksum,
        "reference_convention": reference_convention,
        "derivative_threshold": derivative_threshold,
        "derivative_calibration": derivative_calibration,
        "detector_uncertainty": detector_uncertainty,
        "reference_median_isi": reference_isi,
        "reference_refinement": reference_refinement,
        "burst_rule": {
            "max_within_burst_isi": burst_cutoff,
            "max_within_burst_isi_fraction": burst_cutoff_isi_fraction,
            "min_spikes": 3,
            "boundary": "inclusive",
            "non_burst_label": -1,
        },
        "conventions": comparisons,
        "pairwise_comparisons": pairwise,
        "sampling_strata": sampling_strata,
    })


def run_bounded(
    config_path: str | Path,
    *,
    output_root: str | Path = "results/raw",
    max_cells: int | None = None,
    max_reference_points: int = 5_000_000,
) -> Path:
    """Execute a frozen matrix, with an explicit optional development bound."""

    if (max_cells is not None and max_cells <= 0) or max_reference_points <= 0:
        raise ValueError("resource bounds must be positive")
    config_path = Path(config_path).resolve()
    config = _load_yaml(config_path)
    run_kind = str(config.get("run_kind"))
    if run_kind not in {"pilot", "confirmatory"}:
        raise ValueError("run_kind must be pilot or confirmatory")
    requested = config.get("conventions", [])
    if tuple(requested) != CONVENTION_IDS:
        raise ValueError("pilot must request all eight frozen conventions in frozen order")
    models_path = config_path.parent / "models.yaml"
    model_spec = _load_yaml(models_path)
    derivative_thresholds = config.get("derivative_thresholds", {})
    if not isinstance(derivative_thresholds, dict):
        raise ValueError("derivative_thresholds must be a mapping when provided")
    detector_tolerances = config.get("detector_tolerances", {})
    if not isinstance(detector_tolerances, dict):
        raise ValueError("detector_tolerances must be a mapping when provided")
    burst_cutoff_isi_fraction = float(config.get("burst_cutoff_isi_fraction", 0.5))
    burst_min_spikes = int(config.get("burst_min_spikes", 3))
    prc_phases = int(config.get("prc_phases", 0))
    prc_error_budget = float(config.get("prc_error_budget", float("nan")))
    antialias_settling_tolerance = float(
        config.get(
            "antialias_settling_l1_fraction",
            ANTIALIAS_SETTLING_TOLERANCE,
        )
    )
    if not 0.0 < burst_cutoff_isi_fraction < 1.0:
        raise ValueError("burst_cutoff_isi_fraction must lie between zero and one")
    if burst_min_spikes != 3:
        raise ValueError("the frozen burst rule requires exactly three spikes")
    if prc_phases < 4:
        raise ValueError("prc_phases must be at least four")
    if not np.isfinite(prc_error_budget) or prc_error_budget <= 0.0:
        raise ValueError("prc_error_budget must be finite and positive")
    if antialias_settling_tolerance != ANTIALIAS_SETTLING_TOLERANCE:
        raise ValueError(
            "configured anti-alias settling tolerance differs from the frozen implementation"
        )
    configured_models = config.get("models")
    if not isinstance(configured_models, dict) or not configured_models:
        raise ValueError("models must be a non-empty mapping")
    controls = analytic_controls()
    cells: list[tuple[str, str]] = []
    artifact_names: set[str] = set()
    for raw_model, regimes in configured_models.items():
        model = _validate_cell_identifier_component(raw_model, label="model name")
        if not isinstance(regimes, list) or not regimes:
            raise ValueError(f"regimes for model {model!r} must be a non-empty list")
        seen_regimes: set[str] = set()
        for regime in regimes:
            regime = _validate_cell_identifier_component(regime, label=f"regime for {model!r}")
            if regime in seen_regimes:
                raise ValueError(f"duplicate configured cell: {model}:{regime}")
            seen_regimes.add(regime)
            artifact_name = f"{model}__{regime}.json"
            if artifact_name in artifact_names:
                raise ValueError(f"configured cells collide on artifact path: {artifact_name}")
            artifact_names.add(artifact_name)
            cells.append((model, regime))
    analyzed_cells = [
        f"{model}:{regime}"
        for model, regime in cells
        if not (
            (model == "analytic" and regime == "shape_only_prc")
            or model == "synthetic_pair"
        )
    ]
    _preflight_reference_allocations(
        cells,
        model_spec,
        max_reference_points=max_reference_points,
        prc_phases=prc_phases,
    )
    if run_kind == "confirmatory":
        missing_thresholds = sorted(set(analyzed_cells) - derivative_thresholds.keys())
        missing_tolerances = sorted(set(analyzed_cells) - detector_tolerances.keys())
        if missing_thresholds or missing_tolerances:
            raise ValueError(
                "confirmatory configuration is missing frozen calibration values: "
                f"derivative_thresholds={missing_thresholds}, "
                f"detector_tolerances={missing_tolerances}"
            )
        if "burst_cutoff_isi_fraction" not in config or "burst_min_spikes" not in config:
            raise ValueError("confirmatory configuration is missing the frozen burst rule")
        if "prc_phases" not in config or "prc_error_budget" not in config:
            raise ValueError("confirmatory configuration is missing the frozen PRC calibration")
        if "antialias_settling_l1_fraction" not in config:
            raise ValueError(
                "confirmatory configuration is missing the anti-alias settling tolerance"
            )
    for key, value in derivative_thresholds.items():
        numeric = float(value)
        if not np.isfinite(numeric) or numeric <= 0.0:
            raise ValueError(f"invalid derivative threshold for {key}: {value}")
    for key, value in detector_tolerances.items():
        numeric = float(value)
        if not np.isfinite(numeric) or numeric < 0.0:
            raise ValueError(f"invalid detector tolerance for {key}: {value}")
    selected_count = len(cells) if max_cells is None else min(max_cells, len(cells))
    run_stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
    run_id = f"{run_kind}-{run_stamp}"
    run_directory = Path(output_root).resolve() / run_id
    run_directory.mkdir(parents=True, exist_ok=False)
    run_directory = run_directory.resolve(strict=True)
    started = perf_counter()
    trajectory_checksums: dict[str, str] = {}
    artifact_checksums: dict[str, str] = {}
    failures: list[dict[str, str]] = []
    cell_ledger: list[dict[str, Any]] = []

    def record_artifact(destination: Path, value: Any) -> str:
        resolved_destination = destination.resolve(strict=False)
        if resolved_destination.parent != run_directory:
            raise ValueError(
                f"artifact destination must be an immediate child of the run directory: "
                f"{resolved_destination}"
            )
        relative = resolved_destination.relative_to(run_directory).as_posix()
        digest = write_immutable_json(resolved_destination, _json_safe(value))
        artifact_checksums[relative] = digest
        return digest

    for ordinal, (model, regime) in enumerate(cells):
        key = f"{model}:{regime}"
        attempt_id = f"{run_id}:{ordinal + 1:03d}"
        cell_started = datetime.now(UTC).isoformat()
        if ordinal >= selected_count:
            reason = "explicit max_cells development bound"
            failure = {
                "cell": key,
                "failure_class": "RESOURCE_STOP",
                "reason_code": "EXPLICIT_CELL_BOUND",
                "reason": reason,
            }
            failures.append(failure)
            cell_ledger.append(
                {
                    "cell_id": key,
                    "attempt_id": attempt_id,
                    "status": "not_attempted",
                    "started_utc": cell_started,
                    "ended_utc": cell_started,
                    "artifact_path": None,
                    "artifact_sha256": None,
                    "failure_class": failure["failure_class"],
                    "reason_code": failure["reason_code"],
                    "retry_of": None,
                }
            )
            continue
        try:
            if model == "analytic" and regime == "shape_only_prc":
                control = shape_only_prc_control(prc_phases)
                comparison = asdict(
                    phase_resolved_prc_difference(
                        control["phase"],
                        control["peak_shift"],
                        control["middle_threshold_shift"],
                        error_budget=prc_error_budget,
                    )
                )
                result = {
                    "schema_version": 2,
                    "model": model,
                    "regime": regime,
                    "control": "shape_only_prc",
                    "reference_phase_definition": control["phase_reference"],
                    "phase_construction": control["construction"],
                    "phase_count": prc_phases,
                    "error_budget": prc_error_budget,
                    "phase": control["phase"],
                    "peak_shift": control["peak_shift"],
                    "middle_threshold_shift": control["middle_threshold_shift"],
                    "comparison": comparison,
                    "reference_refinement": {
                        "accepted": True,
                        "refinements": 2,
                        "method": "closed_form_analytic_truth",
                    },
                }
                destination = run_directory / f"{model}__{regime}.json"
            elif model == "synthetic_pair":
                trains = synthetic_pair_event_times()
                reference_isi = 20.0
                taus = {
                    label: fraction * reference_isi
                    for label, fraction in (
                        ("0.02_isi", 0.02),
                        ("0.05_isi", 0.05),
                        ("0.10_isi", 0.10),
                    )
                }
                distances = {
                    tau_label: {
                        train_label: van_rossum_distance(*value, tau=tau)
                        for train_label, value in trains.items()
                    }
                    for tau_label, tau in taus.items()
                }
                primary = distances["0.05_isi"]
                tie_budget = 1e-12
                result = {
                    "schema_version": 2,
                    "model": model,
                    "regime": regime,
                    "reference_median_isi": reference_isi,
                    "taus": taus,
                    "event_sets": {
                        label: {"left": pair[0], "right": pair[1]}
                        for label, pair in trains.items()
                    },
                    "distances": distances,
                    "tie_budget": tie_budget,
                    "ranking_reversal": synchrony_ranking_reversal(
                        (
                            primary["peak_condition_a"],
                            primary["peak_condition_b"],
                        ),
                        (
                            primary["mid_condition_a"],
                            primary["mid_condition_b"],
                        ),
                        tie_budget=tie_budget,
                    ),
                    "reference_refinement": {
                        "accepted": True,
                        "refinements": 2,
                        "method": "closed_form_event_times",
                    },
                }
                destination = run_directory / f"{model}__{regime}.json"
            else:
                if model == "analytic":
                    trajectory = controls[regime].trajectory
                    refinement_record = None
                    trajectory_bundle = (trajectory,)
                else:
                    trajectory_bundle = tuple(
                        _model_trajectory(
                            model,
                            regime,
                            model_spec,
                            refinement_level=level,
                        )
                        for level in range(3)
                    )
                    trajectory = trajectory_bundle[0]
                    assessment = assess_reference_refinement(
                        trajectory_bundle[0],
                        trajectory_bundle[1],
                        trajectory_bundle[2],
                        primary_metric_scale=(
                            2.0 if trajectory.time_unit == "model_time" else 1.0
                        ),
                    )
                    refinement_record = {
                        **asdict(assessment),
                        "refinements": 2,
                        "method": "solver_tolerance_max_step_and_output_spacing",
                        "trajectory_checksums": [
                            item.checksum for item in trajectory_bundle
                        ],
                    }
                if max(len(item.t) for item in trajectory_bundle) > max_reference_points:
                    raise MemoryError(
                        "reference refinement exceeds max_reference_points "
                        f"({max(len(item.t) for item in trajectory_bundle)})"
                    )
                intervals = (
                    config["sample_intervals_model_time"]
                    if trajectory.time_unit == "model_time"
                    else config["sample_intervals_physical_ms"]
                )
                result = _analyze(
                    trajectory,
                    list(requested),
                    sample_intervals=[float(value) for value in intervals],
                    sample_modes=[str(value) for value in config["sample_modes"]],
                    reference_refinement=refinement_record,
                    frozen_derivative_threshold=derivative_thresholds.get(key),
                    detector_uncertainty=float(detector_tolerances.get(key, 0.0)),
                    burst_cutoff_isi_fraction=burst_cutoff_isi_fraction,
                )
                destination = run_directory / f"{model}__{regime}.json"
                trajectory_checksums[key] = trajectory.checksum
            result = {
                **result,
                "cell_id": key,
                "run_kind": run_kind,
            }
            artifact_digest = record_artifact(destination, result)
            cell_ledger.append(
                {
                    "cell_id": key,
                    "attempt_id": attempt_id,
                    "status": "complete",
                    "started_utc": cell_started,
                    "ended_utc": datetime.now(UTC).isoformat(),
                    "artifact_path": destination.name,
                    "artifact_sha256": artifact_digest,
                    "failure_class": None,
                    "reason_code": None,
                    "retry_of": None,
                }
            )
        except Exception as error:  # every attempted cell remains visible in the manifest
            text = f"{type(error).__name__}: {error}"
            if isinstance(error, MemoryError):
                failure_class = "RESOURCE_STOP"
            elif isinstance(error, OSError):
                failure_class = "ENVIRONMENT_FAILURE"
            elif "NUMERICAL_NONCONVERGENCE" in text:
                failure_class = "NUMERICAL_NONCONVERGENCE"
            else:
                failure_class = "IMPLEMENTATION_FAILURE"
            failure = {
                "cell": key,
                "failure_class": failure_class,
                "reason_code": type(error).__name__.upper(),
                "reason": text,
            }
            failures.append(failure)
            cell_ledger.append(
                {
                    "cell_id": key,
                    "attempt_id": attempt_id,
                    "status": "failed",
                    "started_utc": cell_started,
                    "ended_utc": datetime.now(UTC).isoformat(),
                    "artifact_path": None,
                    "artifact_sha256": None,
                    "failure_class": failure_class,
                    "reason_code": failure["reason_code"],
                    "retry_of": None,
                }
            )

    status = "complete" if not failures else "partial"
    summary = {
        "run_id": run_id,
        "status": status,
        "elapsed_seconds": perf_counter() - started,
        "attempted_cells": selected_count,
        "configured_cells": len(cells),
        "failures": failures,
    }
    summary_path = run_directory / "summary.json"
    record_artifact(summary_path, summary)
    repository = config_path.parent.parent
    named_inputs = {
        "run_config": config_path,
        "models_config": models_path,
        "conventions_config": config_path.parent / "conventions.yaml",
        "analytic_controls_config": config_path.parent / "analytic_controls.yaml",
        "event_metadata_schema": config_path.parent / "event_metadata.schema.json",
        "environment_lock": repository / "uv.lock",
    }
    manifest = build_manifest(
        run_id=run_id,
        run_kind=run_kind,
        status=status,
        config_path=config_path,
        seed=int(config["master_seed"]),
        trajectory_checksums=trajectory_checksums,
        artifact_checksums=artifact_checksums,
        cell_ledger=tuple(cell_ledger),
        input_paths=named_inputs,
        failures=tuple(failures),
        repository=repository,
    )
    manifest_path = run_directory / "manifest.json"
    write_immutable_json(manifest_path, manifest.as_dict())
    # A final integrity pass catches accidental post-write mutation.
    for relative_path, expected in artifact_checksums.items():
        artifact_path = run_directory / relative_path
        if checksum_file(artifact_path) != expected:
            raise RuntimeError(f"artifact checksum changed during run: {relative_path}")
    return manifest_path


def read_manifest(path: str | Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError("manifest root must be an object")
    return value
