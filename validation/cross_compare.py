"""Independent cross-implementation comparisons for the Phase-2 gate.

This module is deliberately an adapter, not a third scientific
implementation.  It calls the production :mod:`spikebias` package and the
clean-room modules in :mod:`validation` on identical inputs, normalizes their
different result containers, and exposes discrepancies without repairing
either side.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from math import asin, pi
from typing import Any

import numpy as np

from spikebias.controls import analytic_controls, exact_upcrossing, pulse_waveform
from spikebias.events import detect_events
from spikebias.matching import match_events
from spikebias.metrics import (
    burst_labels as production_burst_labels,
)
from spikebias.metrics import (
    classify_prc as production_classify_prc,
)
from spikebias.metrics import (
    phase_locking as production_phase_locking,
)
from spikebias.metrics import (
    van_rossum_distance as production_van_rossum,
)
from spikebias.models import (
    SolverSettings,
)
from spikebias.models import (
    simulate_hindmarsh_rose as production_hindmarsh_rose,
)
from spikebias.models import (
    simulate_hodgkin_huxley as production_hodgkin_huxley,
)
from spikebias.models import (
    simulate_izhikevich as production_izhikevich,
)
from spikebias.models import (
    simulate_morris_lecar as production_morris_lecar,
)
from spikebias.trajectory import Trajectory
from validation.independent_impl import (
    burst_labels as independent_burst_labels,
)
from validation.independent_impl import (
    classify_prc as independent_classify_prc,
)
from validation.independent_impl import (
    derivative_peaks_before_events,
    derivative_peaks_before_local_maxima,
    detect_derivative_threshold,
    detect_local_maxima,
    detect_upward_crossings,
    finite_difference_derivative,
    match_events_dp,
    merge_events,
    phase_locking,
)
from validation.independent_impl import (
    van_rossum_distance as independent_van_rossum,
)
from validation.reference_models import (
    hindmarsh_rose_rhs,
    hodgkin_huxley_rhs,
    izhikevich_rhs,
    morris_lecar_rhs,
)
from validation.reference_models import (
    simulate_hindmarsh_rose as reference_hindmarsh_rose,
)
from validation.reference_models import (
    simulate_hodgkin_huxley as reference_hodgkin_huxley,
)
from validation.reference_models import (
    simulate_izhikevich as reference_izhikevich,
)
from validation.reference_models import (
    simulate_morris_lecar as reference_morris_lecar,
)

CONVENTIONS = (
    "vth_low_root",
    "vth_mid_root",
    "vth_high_root",
    "vth_mid_grid",
    "vth_mid_linear",
    "vpeak_quadratic",
    "dvdt_peak_quadratic",
    "dvdt_threshold_linear",
)


@dataclass(frozen=True)
class ToleranceBudget:
    """The three measured terms in the frozen A/B tolerance rule."""

    analytic_error: float
    refinement_change: float
    implementation_discrepancy: float
    multiplier: float = 3.0

    @property
    def tolerance(self) -> float:
        return self.multiplier * max(
            self.analytic_error,
            self.refinement_change,
            self.implementation_discrepancy,
        )


@dataclass(frozen=True)
class Comparison:
    name: str
    production_count: int
    independent_count: int
    maximum_time_difference: float
    tolerance: float

    @property
    def passed(self) -> bool:
        return (
            self.production_count == self.independent_count
            and self.maximum_time_difference <= self.tolerance
        )


@dataclass(frozen=True)
class RhsComparison:
    model: str
    observed: tuple[float, ...]
    independent: tuple[float, ...]
    maximum_error: float
    refinement_change: float

    @property
    def tolerance(self) -> float:
        return 3.0 * self.refinement_change

    @property
    def passed(self) -> bool:
        return self.maximum_error <= self.tolerance


@dataclass(frozen=True)
class TrajectoryComparison:
    model: str
    maximum_final_state_error: float
    rk4_refinement_change: float
    production_event_count: int
    independent_event_count: int
    reset_time_error: float | None = None
    reset_refinement_change: float | None = None

    @property
    def tolerance(self) -> float:
        return 3.0 * self.rk4_refinement_change

    @property
    def passed(self) -> bool:
        state_ok = self.maximum_final_state_error <= self.tolerance
        count_ok = self.production_event_count == self.independent_event_count
        if self.reset_time_error is None:
            reset_ok = True
        else:
            assert self.reset_refinement_change is not None
            reset_ok = self.reset_time_error <= 3.0 * self.reset_refinement_change
        return state_ok and count_ok and reset_ok


@dataclass(frozen=True)
class DerivativeCycleComparison:
    model: str
    voltage_peak_count: int
    production_count: int
    independent_count: int
    maximum_time_difference: float
    tolerance: float
    production_cycle_ordered: bool
    independent_cycle_ordered: bool
    production_suppressed_after_merge: int
    independent_removed_after_merge: int
    legacy_middle_threshold_cycle_ordered: bool

    @property
    def passed(self) -> bool:
        return (
            self.production_count == self.independent_count == self.voltage_peak_count
            and self.maximum_time_difference <= self.tolerance
            and self.production_cycle_ordered
            and self.independent_cycle_ordered
            and self.production_suppressed_after_merge == 0
            and self.independent_removed_after_merge == 0
        )


def _pulse_train_signal(
    pulses: list[tuple[float, float, float]],
    *,
    baseline: float = -60.0,
    amplitude: float = 100.0,
):
    def signal(time: float) -> float:
        value = baseline
        for onset, rise, fall in pulses:
            value += float(
                pulse_waveform(
                    np.asarray([time]),
                    onset,
                    amplitude=amplitude,
                    baseline=0.0,
                    rise=rise,
                    fall=fall,
                )[0]
            )
        return value

    return signal


def _independent_derivative_threshold(
    trajectory: Trajectory,
    _signal,
    *,
    level: float = 0.0,  # retained for the stable comparator call boundary
) -> float:
    derivative = finite_difference_derivative(trajectory.t, trajectory.v)
    peaks = derivative_peaks_before_local_maxima(
        trajectory.t,
        trajectory.v,
        minimum_voltage=-20.0,
    )
    if not len(peaks.times):
        raise ValueError("no positive derivative peak available for calibration")
    peak_values = derivative[peaks.sample_indices]
    return 0.2 * float(np.median(peak_values))


def _independent_events(
    trajectory: Trajectory,
    convention: str,
    *,
    signal,
    derivative_threshold: float,
    merge_window: float = 0.0,
) -> np.ndarray:
    levels = {"low": -20.0, "mid": 0.0, "high": 20.0}
    if convention.startswith("vth_"):
        level_name = "mid"
        if "_low_" in convention:
            level_name = "low"
        elif "_high_" in convention:
            level_name = "high"
        localization = "bisection"
        if convention.endswith("_grid"):
            localization = "grid"
        elif convention.endswith("_linear"):
            localization = "linear"
        result = detect_upward_crossings(
            trajectory.t,
            trajectory.v,
            levels[level_name],
            localization=localization,
            signal=signal if localization == "bisection" else None,
        )
    elif convention == "vpeak_quadratic":
        result = detect_local_maxima(
            trajectory.t,
            trajectory.v,
            quadratic=True,
            minimum_value=levels["low"],
        )
    elif convention == "dvdt_peak_quadratic":
        result = derivative_peaks_before_local_maxima(
            trajectory.t,
            trajectory.v,
            minimum_voltage=levels["low"],
        )
    elif convention == "dvdt_threshold_linear":
        result = detect_derivative_threshold(
            trajectory.t,
            trajectory.v,
            derivative_threshold,
        )
    else:
        raise ValueError(f"unsupported convention {convention}")
    return merge_events(result.times, merge_window).times


def _maximum_paired_difference(left: np.ndarray, right: np.ndarray) -> float:
    if len(left) != len(right):
        return float("inf")
    if not len(left):
        return 0.0
    return float(np.max(np.abs(left - right)))


def _control_specs() -> dict[str, tuple[list[tuple[float, float, float]], float, float]]:
    return {
        "transverse": (
            [(8.0, 2.0, 2.0), (28.0, 2.0, 2.0), (48.0, 2.0, 2.0)],
            -60.0,
            100.0,
        ),
        "asymmetric": (
            [(8.5, 1.5, 5.0), (28.5, 1.5, 5.0), (48.5, 1.5, 5.0)],
            -60.0,
            100.0,
        ),
        "grazing": ([(28.0, 2.0, 2.0)], -60.0, 60.0),
        "close_doublet": (
            [(28.0, 0.2, 0.2), (28.75, 0.2, 0.2)],
            -60.0,
            100.0,
        ),
    }


def _exact_times(
    convention: str,
    pulses: list[tuple[float, float, float]],
    *,
    baseline: float,
    amplitude: float,
    derivative_threshold: float,
) -> np.ndarray:
    if convention.startswith("vth_"):
        threshold = 0.0
        if "_low_" in convention:
            threshold = -20.0
        elif "_high_" in convention:
            threshold = 20.0
        if not baseline < threshold < baseline + amplitude:
            return np.asarray([], dtype=float)
        return np.asarray(
            [
                exact_upcrossing(
                    onset,
                    rise,
                    threshold,
                    baseline=baseline,
                    amplitude=amplitude,
                )
                for onset, rise, _ in pulses
            ]
        )
    if convention == "vpeak_quadratic":
        return np.asarray([onset + rise for onset, rise, _ in pulses])
    if convention == "dvdt_peak_quadratic":
        return np.asarray([onset + rise / 2.0 for onset, rise, _ in pulses])
    if convention == "dvdt_threshold_linear":
        roots = []
        for onset, rise, _ in pulses:
            peak_derivative = amplitude * pi / (2.0 * rise)
            if derivative_threshold < peak_derivative:
                roots.append(onset + rise / pi * asin(derivative_threshold / peak_derivative))
        return np.asarray(roots)
    raise ValueError(convention)


def derive_analytic_tolerance() -> ToleranceBudget:
    """Measure, then apply, every term of the protocol's tolerance formula."""

    analytic_error = 0.0
    refinement_change = 0.0
    implementation_discrepancy = 0.0
    base_controls = analytic_controls(dt=0.002)
    fine_controls = analytic_controls(dt=0.001)
    for name, (pulses, baseline, amplitude) in _control_specs().items():
        base = base_controls[name].trajectory
        fine = fine_controls[name].trajectory
        signal = _pulse_train_signal(pulses, baseline=baseline, amplitude=amplitude)
        base_level = _independent_derivative_threshold(base, signal)
        fine_level = _independent_derivative_threshold(fine, signal)
        for convention in CONVENTIONS:
            production = detect_events(
                base,
                convention,
                derivative_threshold=base_level,
                merge_window=0.0,
            ).times
            independent = _independent_events(
                base,
                convention,
                signal=signal,
                derivative_threshold=base_level,
            )
            production_fine = detect_events(
                fine,
                convention,
                derivative_threshold=fine_level,
                merge_window=0.0,
            ).times
            independent_fine = _independent_events(
                fine,
                convention,
                signal=signal,
                derivative_threshold=fine_level,
            )
            if len(production) == len(independent):
                implementation_discrepancy = max(
                    implementation_discrepancy,
                    _maximum_paired_difference(production, independent),
                )
            refinement_change = max(
                refinement_change,
                _maximum_paired_difference(production, production_fine),
                _maximum_paired_difference(independent, independent_fine),
            )
            if convention != "vth_mid_grid":
                truth = _exact_times(
                    convention,
                    pulses,
                    baseline=baseline,
                    amplitude=amplitude,
                    derivative_threshold=base_level,
                )
                if len(production) == len(truth):
                    analytic_error = max(
                        analytic_error,
                        _maximum_paired_difference(production, truth),
                    )
                if len(independent) == len(truth):
                    analytic_error = max(
                        analytic_error,
                        _maximum_paired_difference(independent, truth),
                    )
    if not all(
        np.isfinite(value)
        for value in (analytic_error, refinement_change, implementation_discrepancy)
    ):
        raise RuntimeError("a numeric tolerance term is non-finite")
    return ToleranceBudget(
        analytic_error,
        refinement_change,
        implementation_discrepancy,
    )


def compare_analytic_controls(
    budget: ToleranceBudget | None = None,
) -> tuple[Comparison, ...]:
    """Compare all eight conventions and the primary merge on canonical controls."""

    budget = budget or derive_analytic_tolerance()
    controls = analytic_controls(dt=0.002)
    comparisons: list[Comparison] = []
    for name, (pulses, baseline, amplitude) in _control_specs().items():
        trajectory = controls[name].trajectory
        signal = _pulse_train_signal(pulses, baseline=baseline, amplitude=amplitude)
        derivative_threshold = _independent_derivative_threshold(trajectory, signal)
        for convention in CONVENTIONS:
            production = detect_events(
                trajectory,
                convention,
                derivative_threshold=derivative_threshold,
                merge_window=0.0,
            ).times
            independent = _independent_events(
                trajectory,
                convention,
                signal=signal,
                derivative_threshold=derivative_threshold,
            )
            comparisons.append(
                Comparison(
                    f"{name}:{convention}",
                    len(production),
                    len(independent),
                    _maximum_paired_difference(production, independent),
                    budget.tolerance,
                )
            )
        if name == "close_doublet":
            production = detect_events(
                trajectory,
                "vpeak_quadratic",
                derivative_threshold=derivative_threshold,
                merge_window=1.0,
            ).times
            independent = _independent_events(
                trajectory,
                "vpeak_quadratic",
                signal=signal,
                derivative_threshold=derivative_threshold,
                merge_window=1.0,
            )
            comparisons.append(
                Comparison(
                    "close_doublet:primary_merge",
                    len(production),
                    len(independent),
                    _maximum_paired_difference(production, independent),
                    budget.tolerance,
                )
            )
    return tuple(comparisons)


def randomized_waveform_comparisons(
    budget: ToleranceBudget | None = None,
    *,
    seed: int = 13013,
    cases: int = 3,
) -> tuple[Comparison, ...]:
    """Deterministic random pulse controls on the clean-room/production boundary."""

    budget = budget or derive_analytic_tolerance()
    generator = np.random.default_rng(seed)
    comparisons: list[Comparison] = []
    for case in range(cases):
        pulses = [
            (
                4.0 + 10.0 * index + float(generator.uniform(-0.4, 0.4)),
                float(generator.uniform(0.35, 2.4)),
                float(generator.uniform(0.4, 3.0)),
            )
            for index in range(4)
        ]
        duration = 48.0
        times = np.arange(0.0, duration + 0.001, 0.002)
        signal = _pulse_train_signal(pulses)
        values = np.asarray([signal(float(time)) for time in times])
        trajectory = Trajectory(times, values, "analytic_random", f"seed_{seed}_case_{case}")
        derivative_threshold = _independent_derivative_threshold(trajectory, signal)
        for convention in CONVENTIONS:
            production = detect_events(
                trajectory,
                convention,
                derivative_threshold=derivative_threshold,
            ).times
            independent = _independent_events(
                trajectory,
                convention,
                signal=signal,
                derivative_threshold=derivative_threshold,
            )
            comparisons.append(
                Comparison(
                    f"random_{case}:{convention}",
                    len(production),
                    len(independent),
                    _maximum_paired_difference(production, independent),
                    budget.tolerance,
                )
            )
    return tuple(comparisons)


def normalized_production_ledger(
    left: list[float],
    right: list[float],
    *,
    scale: float,
) -> tuple[tuple[Any, ...], ...]:
    result = match_events(
        left,
        right,
        reference_median_isi=scale / 0.25,
        cost_scale_fraction=0.25,
    )
    rows = tuple(
        (
            row.left_index,
            row.right_index,
            row.status,
            round(row.cost, 14),
        )
        for row in result.ledger
    )
    return _canonical_ledger_order(rows)


def normalized_independent_ledger(
    left: list[float],
    right: list[float],
    *,
    scale: float,
) -> tuple[tuple[Any, ...], ...]:
    result = match_events_dp(left, right, cost_scale=scale)
    matches = {
        (left_index, right_index): round(cost, 14)
        for left_index, right_index, _, cost in result.matches
    }
    ledger: list[tuple[Any, ...]] = []
    matched_left = {left_index for left_index, _ in matches}
    matched_right = {right_index for _, right_index in matches}
    left_index = right_index = 0
    while left_index < len(left) or right_index < len(right):
        if (left_index, right_index) in matches:
            ledger.append(
                (
                    left_index,
                    right_index,
                    "matched",
                    matches[(left_index, right_index)],
                )
            )
            left_index += 1
            right_index += 1
        elif left_index < len(left) and left_index not in matched_left:
            ledger.append((left_index, None, "unmatched", 1.0))
            left_index += 1
        elif right_index < len(right) and right_index not in matched_right:
            ledger.append((None, right_index, "unmatched", 1.0))
            right_index += 1
        else:
            raise RuntimeError("could not normalize independent DP ledger")
    return _canonical_ledger_order(tuple(ledger))


def _canonical_ledger_order(
    rows: tuple[tuple[Any, ...], ...],
) -> tuple[tuple[Any, ...], ...]:
    """Compare ledger content independently of equivalent gap traceback order."""

    def key(row: tuple[Any, ...]) -> tuple[int, int]:
        left, right = row[:2]
        chronological_index = min(value for value in (left, right) if value is not None)
        # When a delete/insert pair occupies the same DP coordinate, the two
        # implementations backtrace it in opposite but cost-equivalent order.
        return chronological_index, int(left is None)

    return tuple(sorted(rows, key=key))


def dp_case_comparisons() -> dict[str, bool]:
    """Exercise matches, gaps, exact boundary rejection, and deterministic ties."""

    cases = {
        "ordinary": ([0.0, 10.0, 20.0], [0.2, 9.8, 20.1], 2.5),
        "gaps": ([0.0, 10.0, 20.0], [0.3, 10.2, 25.0], 2.5),
        "gap_boundary": ([0.0, 10.0, 20.0], [2.5, 10.0, 20.0], 2.5),
        "tie": ([0.0, 2.0], [0.5, 1.5], 1.0),
        "empty_left": ([], [1.0, 2.0], 1.0),
        "empty_right": ([1.0, 2.0], [], 1.0),
    }
    return {
        name: normalized_production_ledger(left, right, scale=scale)
        == normalized_independent_ledger(left, right, scale=scale)
        for name, (left, right, scale) in cases.items()
    }


def metric_comparisons() -> dict[str, float | str | bool]:
    left = np.asarray([0.0, 10.0, 20.0, 30.0])
    right = np.asarray([0.4, 10.6, 19.7, 30.2])
    production_distance = production_van_rossum(left, right, tau=2.0)
    independent_distance = independent_van_rossum(left, right, 2.0)
    production_lock = production_phase_locking(left, right, reference_isi=10.0)
    independent_match = match_events_dp(left, right, cost_scale=2.5)
    phases = [2.0 * pi * match[2] / 10.0 for match in independent_match.matches]
    independent_lock = phase_locking(phases)
    shifts = np.asarray([-0.2, 0.0, 0.3])
    return {
        "van_rossum_error": abs(production_distance - independent_distance),
        "phase_magnitude_error": abs(production_lock.magnitude - independent_lock.magnitude),
        "phase_lag_error": abs(production_lock.mean_lag_radians - independent_lock.mean_phase),
        "prc_production": production_classify_prc(shifts, error_budget=0.1),
        "prc_independent": independent_classify_prc(shifts, error_budget=0.1),
        "van_rossum_translation_invariant": bool(
            abs(production_van_rossum(left + 1000.0, right + 1000.0, tau=2.0) - production_distance)
            <= 32.0 * np.finfo(float).eps * max(production_distance, 1.0)
        ),
    }


def burst_label_comparison() -> tuple[np.ndarray, np.ndarray]:
    """Return the incompatible raw label vectors without relabelling either side."""

    events = np.asarray([0.0, 0.5, 1.0, 4.0, 4.2, 4.4, 8.0, 8.1])
    return (
        production_burst_labels(events, max_within_burst_isi=0.5),
        independent_burst_labels(events, max_isi=0.5),
    )


def _production_state(trajectory: Trajectory, names: tuple[str, ...]) -> np.ndarray:
    return np.column_stack([trajectory.v, *(trajectory.state[name] for name in names)])


def _estimate_initial_rhs(
    simulator,
    kwargs: dict[str, float],
    state_names: tuple[str, ...],
    *,
    step: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    derivatives: list[np.ndarray] = []
    initial = None
    for current_step in (step, step / 2.0):
        trajectory = simulator(
            duration=2.0 * current_step,
            settings=SolverSettings(
                output_dt=current_step,
                max_step=current_step / 4.0,
            ),
            **kwargs,
        )
        state = _production_state(trajectory, state_names)
        initial = state[0]
        derivatives.append((state[1] - state[0]) / current_step)
    assert initial is not None
    extrapolated = 2.0 * derivatives[1] - derivatives[0]
    refinement = float(np.max(np.abs(derivatives[1] - derivatives[0])))
    return initial, extrapolated, refinement


def model_rhs_comparisons() -> tuple[RhsComparison, ...]:
    """Compare inferred production RHS values to clean-room equation functions."""

    cases = (
        (
            "hodgkin_huxley",
            production_hodgkin_huxley,
            {"input_current": 10.0},
            ("m", "h", "n"),
            hodgkin_huxley_rhs(10.0),
        ),
        (
            "morris_lecar",
            production_morris_lecar,
            {"input_current": 90.0},
            ("w",),
            morris_lecar_rhs(90.0),
        ),
        (
            "izhikevich",
            production_izhikevich,
            {"input_current": 10.0},
            ("u",),
            izhikevich_rhs(input_current=10.0),
        ),
        (
            "hindmarsh_rose",
            production_hindmarsh_rose,
            {"input_current": 3.25},
            ("y", "z"),
            hindmarsh_rose_rhs(input_current=3.25),
        ),
    )
    comparisons = []
    for model, simulator, kwargs, state_names, rhs in cases:
        initial, observed, refinement = _estimate_initial_rhs(
            simulator,
            kwargs,
            state_names,
            step=1e-5,
        )
        independent = np.asarray(rhs(0.0, initial), dtype=float)
        comparisons.append(
            RhsComparison(
                model,
                tuple(float(value) for value in observed),
                tuple(float(value) for value in independent),
                float(np.max(np.abs(observed - independent))),
                refinement,
            )
        )
    return tuple(comparisons)


def model_initial_states() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return production and clean-room defaults on a minimal valid grid."""

    production = {
        "hodgkin_huxley": _production_state(
            production_hodgkin_huxley(
                10.0,
                0.02,
                SolverSettings(0.01, max_step=0.01),
            ),
            ("m", "h", "n"),
        )[0],
        "morris_lecar": _production_state(
            production_morris_lecar(
                90.0,
                0.02,
                SolverSettings(0.01, max_step=0.01),
            ),
            ("w",),
        )[0],
        "izhikevich": _production_state(
            production_izhikevich(
                10.0,
                0.02,
                SolverSettings(0.01, max_step=0.01),
            ),
            ("u",),
        )[0],
        "hindmarsh_rose": _production_state(
            production_hindmarsh_rose(
                3.25,
                0.02,
                SolverSettings(0.01, max_step=0.01),
            ),
            ("y", "z"),
        )[0],
    }
    independent = {
        "hodgkin_huxley": reference_hodgkin_huxley(0.02, 0.01, 10.0).state[0],
        "morris_lecar": reference_morris_lecar(0.02, 0.01, 90.0).state[0],
        "izhikevich": reference_izhikevich(
            0.02,
            0.01,
            input_current=10.0,
        ).state[0],
        "hindmarsh_rose": reference_hindmarsh_rose(0.02, 0.01, input_current=3.25).state[0],
    }
    return {name: (production[name], independent[name]) for name in production}


def model_trajectory_comparisons() -> tuple[TrajectoryComparison, ...]:
    """Compare short DOP853 traces to successively refined fixed-step RK4."""

    cases = (
        (
            "hodgkin_huxley",
            production_hodgkin_huxley,
            reference_hodgkin_huxley,
            {"input_current": 10.0},
            ("m", "h", "n"),
            20.0,
            0.02,
            0.0,
        ),
        (
            "morris_lecar",
            production_morris_lecar,
            reference_morris_lecar,
            {"input_current": 90.0},
            ("w",),
            50.0,
            0.02,
            0.0,
        ),
        (
            "hindmarsh_rose",
            production_hindmarsh_rose,
            reference_hindmarsh_rose,
            {"input_current": 3.25},
            ("y", "z"),
            100.0,
            0.05,
            0.5,
        ),
    )
    comparisons: list[TrajectoryComparison] = []
    for (
        model,
        production_simulator,
        reference_simulator,
        kwargs,
        state_names,
        duration,
        step,
        event_level,
    ) in cases:
        production = production_simulator(
            duration=duration,
            settings=SolverSettings(step, max_step=2.0 * step),
            **kwargs,
        )
        coarse = reference_simulator(duration=duration, step=step, **kwargs)
        fine = reference_simulator(duration=duration, step=step / 2.0, **kwargs)
        fine_on_grid = fine.state[::2]
        final_refinement = float(np.max(np.abs(coarse.state[-1] - fine_on_grid[-1])))
        final_error = float(
            np.max(np.abs(_production_state(production, state_names)[-1] - fine_on_grid[-1]))
        )
        production_events = detect_events(
            production,
            "vth_mid_linear",
            thresholds={
                "low": event_level,
                "mid": event_level,
                "high": event_level,
            },
        ).times
        independent_events = detect_upward_crossings(
            fine.time,
            fine.voltage,
            event_level,
            localization="linear",
        ).times
        comparisons.append(
            TrajectoryComparison(
                model,
                final_error,
                final_refinement,
                len(production_events),
                len(independent_events),
            )
        )

    production_izh = production_izhikevich(
        10.0,
        100.0,
        SolverSettings(0.02, max_step=0.04),
    )
    coarse_izh = reference_izhikevich(
        100.0,
        0.02,
        input_current=10.0,
    )
    fine_izh = reference_izhikevich(
        100.0,
        0.01,
        input_current=10.0,
    )
    production_resets = np.asarray(production_izh.annotations["reset_times"])
    reset_error = _maximum_paired_difference(production_resets, fine_izh.reset_times)
    reset_refinement = _maximum_paired_difference(
        coarse_izh.reset_times,
        fine_izh.reset_times,
    )
    production_events = detect_events(
        production_izh,
        "vth_mid_linear",
    ).times
    independent_events = detect_upward_crossings(
        fine_izh.time,
        fine_izh.voltage,
        0.0,
        localization="linear",
    ).times
    comparisons.append(
        TrajectoryComparison(
            "izhikevich",
            float(
                np.max(np.abs(_production_state(production_izh, ("u",))[-1] - fine_izh.state[-1]))
            ),
            float(np.max(np.abs(coarse_izh.state[-1] - fine_izh.state[-1]))),
            len(production_events),
            len(independent_events),
            reset_error,
            reset_refinement,
        )
    )
    return tuple(comparisons)


def _cycle_ordered(
    derivative_times: np.ndarray,
    voltage_peak_times: np.ndarray,
) -> bool:
    if len(derivative_times) != len(voltage_peak_times):
        return False
    if not len(derivative_times):
        return True
    before_own_peak = bool(np.all(derivative_times < voltage_peak_times))
    after_previous_peak = bool(
        len(derivative_times) == 1 or np.all(derivative_times[1:] > voltage_peak_times[:-1])
    )
    return before_own_peak and after_previous_peak


def derivative_cycle_comparisons(
    budget: ToleranceBudget | None = None,
) -> tuple[DerivativeCycleComparison, ...]:
    """Expose the one-cycle-lag mutation on real HH and Izhikevich traces."""

    budget = budget or derive_analytic_tolerance()
    trajectories = {
        "hodgkin_huxley": production_hodgkin_huxley(
            10.0,
            80.0,
            SolverSettings(0.02, max_step=0.02),
        ),
        "izhikevich": production_izhikevich(
            10.0,
            220.0,
            SolverSettings(0.02, max_step=0.02),
        ),
    }
    comparisons: list[DerivativeCycleComparison] = []
    for model, trajectory in trajectories.items():
        production_voltage_peaks = detect_events(
            trajectory,
            "vpeak_quadratic",
            merge_window=0.0,
        )
        production_derivative_peaks = detect_events(
            trajectory,
            "dvdt_peak_quadratic",
            merge_window=0.0,
        )
        production_merged = detect_events(
            trajectory,
            "dvdt_peak_quadratic",
            merge_window=1.0,
        )
        independent_voltage_peaks = detect_local_maxima(
            trajectory.t,
            trajectory.v,
            quadratic=True,
            minimum_value=-20.0,
        )
        independent_derivative_peaks = derivative_peaks_before_local_maxima(
            trajectory.t,
            trajectory.v,
            minimum_voltage=-20.0,
        )
        independent_merged = merge_events(independent_derivative_peaks.times, 1.0)

        # Mutation oracle: the superseded middle-threshold segmentation should
        # fail at least one cycle-order condition on these held-out traces.
        middle_threshold_events = detect_upward_crossings(
            trajectory.t,
            trajectory.v,
            0.0,
            localization="linear",
        )
        legacy_derivative_peaks = derivative_peaks_before_events(
            trajectory.t,
            trajectory.v,
            middle_threshold_events.times,
        )
        comparisons.append(
            DerivativeCycleComparison(
                model=model,
                voltage_peak_count=len(independent_voltage_peaks.times),
                production_count=len(production_derivative_peaks.times),
                independent_count=len(independent_derivative_peaks.times),
                maximum_time_difference=_maximum_paired_difference(
                    production_derivative_peaks.times,
                    independent_derivative_peaks.times,
                ),
                tolerance=budget.tolerance,
                production_cycle_ordered=_cycle_ordered(
                    production_derivative_peaks.times,
                    production_voltage_peaks.times,
                ),
                independent_cycle_ordered=_cycle_ordered(
                    independent_derivative_peaks.times,
                    independent_voltage_peaks.times,
                ),
                production_suppressed_after_merge=len(production_merged.suppressed),
                independent_removed_after_merge=independent_merged.removed_count,
                legacy_middle_threshold_cycle_ordered=_cycle_ordered(
                    legacy_derivative_peaks.times,
                    independent_voltage_peaks.times,
                ),
            )
        )
    return tuple(comparisons)


def comparison_summary() -> dict[str, Any]:
    budget = derive_analytic_tolerance()
    analytic = compare_analytic_controls(budget)
    randomized = randomized_waveform_comparisons(budget)
    production_bursts, independent_bursts = burst_label_comparison()
    return {
        "tolerance_budget": {
            **asdict(budget),
            "tolerance": budget.tolerance,
        },
        "analytic": {
            "cases": len(analytic),
            "failed": [item.name for item in analytic if not item.passed],
        },
        "randomized": {
            "cases": len(randomized),
            "failed": [item.name for item in randomized if not item.passed],
        },
        "dp": dp_case_comparisons(),
        "metrics": metric_comparisons(),
        "burst_labels": {
            "production": production_bursts.tolist(),
            "independent": independent_bursts.tolist(),
            "equal": bool(np.array_equal(production_bursts, independent_bursts)),
        },
        "rhs": [
            asdict(item) | {"tolerance": item.tolerance, "passed": item.passed}
            for item in model_rhs_comparisons()
        ],
        "trajectories": [
            asdict(item) | {"tolerance": item.tolerance, "passed": item.passed}
            for item in model_trajectory_comparisons()
        ],
        "derivative_cycles": [
            asdict(item) | {"passed": item.passed} for item in derivative_cycle_comparisons(budget)
        ],
    }


def main() -> int:
    print(json.dumps(comparison_summary(), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
