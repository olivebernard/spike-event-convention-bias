"""Independent reference kernels for spike-event convention validation.

The implementation is intentionally direct: scalar bracket scans, bisection,
finite-difference derivatives, a handwritten dynamic program, and closed-form
spike-train expressions.  It has no dependency on the primary ``spikebias``
package and is not intended as a high-throughput production detector.

Boundary conventions made explicit here
---------------------------------------
* A sampled upward-crossing candidate has ``left < level`` and
  ``right >= level``.  Continuous bisection rejects an exactly sampled
  tangency when the signal does not proceed above the level.
* Grid localization returns the right (first-at/above) sample.
* A merge window is keep-first/non-paralyzing; separation equal to the window
  is retained.
* Each rising-derivative maximum is searched in the sample-index interval
  ending at an independently detected local voltage maximum.
* DP substitutions must cost strictly less than one gap.
* A short burst interval is ``ISI <= max_isi``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import atan2, cos, exp, hypot, isfinite, pi, sin, sqrt
from typing import Literal

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]


@dataclass(frozen=True)
class EventLocalization:
    """Localized events and their source sample indices."""

    times: FloatArray
    sample_indices: IntArray
    refined: BoolArray

    def as_dict(self) -> dict[str, object]:
        return {
            "times": self.times.tolist(),
            "sample_indices": self.sample_indices.tolist(),
            "refined": self.refined.tolist(),
        }


@dataclass(frozen=True)
class MergeResult:
    """Events retained by a keep-first refractory merge."""

    times: FloatArray
    retained_original_indices: IntArray
    cluster_of_original_event: IntArray
    removed_count: int

    def as_dict(self) -> dict[str, object]:
        return {
            "times": self.times.tolist(),
            "retained_original_indices": self.retained_original_indices.tolist(),
            "cluster_of_original_event": self.cluster_of_original_event.tolist(),
            "removed_count": self.removed_count,
        }


@dataclass(frozen=True)
class MatchResult:
    """Ledger from order-preserving event matching."""

    matches: tuple[tuple[int, int, float, float], ...]
    unmatched_reference: tuple[int, ...]
    unmatched_candidate: tuple[int, ...]
    total_cost: float
    cost_scale: float

    @property
    def unmatched_fraction(self) -> float:
        total = (
            2 * len(self.matches) + len(self.unmatched_reference) + len(self.unmatched_candidate)
        )
        if total == 0:
            return 0.0
        return (len(self.unmatched_reference) + len(self.unmatched_candidate)) / total

    def as_dict(self) -> dict[str, object]:
        return {
            "matches": [
                {
                    "reference_index": ref_idx,
                    "candidate_index": cand_idx,
                    "dt": dt,
                    "normalized_cost": normalized_cost,
                }
                for ref_idx, cand_idx, dt, normalized_cost in self.matches
            ],
            "unmatched_reference": list(self.unmatched_reference),
            "unmatched_candidate": list(self.unmatched_candidate),
            "unmatched_fraction": self.unmatched_fraction,
            "total_cost": self.total_cost,
            "cost_scale": self.cost_scale,
        }


@dataclass(frozen=True)
class PhaseLockingResult:
    """Circular phase-locking summary."""

    count: int
    magnitude: float
    mean_phase: float
    mean_lag_fraction: float

    def as_dict(self) -> dict[str, object]:
        return {
            "count": self.count,
            "magnitude": self.magnitude,
            "mean_phase": self.mean_phase,
            "mean_lag_fraction": self.mean_lag_fraction,
        }


def _as_finite_1d(values: Sequence[float] | FloatArray, name: str) -> FloatArray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def _trajectory(
    times: Sequence[float] | FloatArray,
    values: Sequence[float] | FloatArray,
) -> tuple[FloatArray, FloatArray]:
    time_array = _as_finite_1d(times, "times")
    value_array = _as_finite_1d(values, "values")
    if len(time_array) != len(value_array):
        raise ValueError("times and values must have equal length")
    if len(time_array) < 2:
        raise ValueError("at least two samples are required")
    if np.any(np.diff(time_array) <= 0.0):
        raise ValueError("times must be strictly increasing")
    return time_array, value_array


def bisect_root(
    function: Callable[[float], float],
    left: float,
    right: float,
    *,
    target: float = 0.0,
    time_tolerance: float = 1e-12,
    value_tolerance: float = 0.0,
    max_iterations: int = 100,
) -> float:
    """Locate a bracketed scalar root by bisection only.

    Endpoints are accepted if they meet ``value_tolerance``.  Otherwise the
    endpoint residuals must have opposite signs.
    """

    if not (isfinite(left) and isfinite(right) and left < right):
        raise ValueError("left and right must be finite and ordered")
    if time_tolerance <= 0.0 or value_tolerance < 0.0 or max_iterations < 1:
        raise ValueError("invalid bisection tolerance or iteration count")
    f_left = float(function(left) - target)
    f_right = float(function(right) - target)
    if not (isfinite(f_left) and isfinite(f_right)):
        raise ValueError("function must be finite at bracket endpoints")
    if abs(f_left) <= value_tolerance:
        return left
    if abs(f_right) <= value_tolerance:
        return right
    if f_left * f_right >= 0.0:
        raise ValueError("root is not strictly bracketed")

    for _ in range(max_iterations):
        midpoint = left + 0.5 * (right - left)
        f_midpoint = float(function(midpoint) - target)
        if not isfinite(f_midpoint):
            raise ValueError("function became non-finite during bisection")
        if abs(f_midpoint) <= value_tolerance or right - left <= 2.0 * time_tolerance:
            return midpoint
        if (f_left < 0.0) == (f_midpoint < 0.0):
            left = midpoint
            f_left = f_midpoint
        else:
            right = midpoint
    return left + 0.5 * (right - left)


def detect_upward_crossings(
    times: Sequence[float] | FloatArray,
    values: Sequence[float] | FloatArray,
    level: float,
    *,
    localization: Literal["grid", "linear", "bisection", "root"] = "linear",
    signal: Callable[[float], float] | None = None,
    root_tolerance: float = 1e-12,
) -> EventLocalization:
    """Detect strictly-below to at/above crossings and localize each event."""

    time_array, value_array = _trajectory(times, values)
    if not isfinite(level):
        raise ValueError("level must be finite")
    if localization == "root":
        localization = "bisection"
    if localization not in {"grid", "linear", "bisection"}:
        raise ValueError(f"unknown localization: {localization}")
    if localization == "bisection" and signal is None:
        raise ValueError("bisection localization requires a continuous signal")

    event_times: list[float] = []
    right_indices: list[int] = []
    refined: list[bool] = []
    for right in range(1, len(time_array)):
        left = right - 1
        if not (value_array[left] < level <= value_array[right]):
            continue
        if (
            localization == "bisection"
            and value_array[right] == level
            and right + 1 < len(time_array)
        ):
            assert signal is not None
            probe_time = float(
                time_array[right] + 0.5 * (time_array[right + 1] - time_array[right])
            )
            if float(signal(probe_time)) <= level:
                continue
        if localization == "grid":
            event_time = float(time_array[right])
            was_refined = False
        elif localization == "linear":
            fraction = (level - value_array[left]) / (value_array[right] - value_array[left])
            event_time = float(time_array[left] + fraction * (time_array[right] - time_array[left]))
            was_refined = True
        else:
            assert signal is not None
            event_time = bisect_root(
                signal,
                float(time_array[left]),
                float(time_array[right]),
                target=level,
                time_tolerance=root_tolerance,
            )
            was_refined = True
        event_times.append(event_time)
        right_indices.append(right)
        refined.append(was_refined)

    return EventLocalization(
        np.asarray(event_times, dtype=np.float64),
        np.asarray(right_indices, dtype=np.int64),
        np.asarray(refined, dtype=np.bool_),
    )


def quadratic_vertex(
    times: Sequence[float] | FloatArray,
    values: Sequence[float] | FloatArray,
) -> tuple[float, float, bool]:
    """Refine a three-point maximum by an explicit divided-difference parabola."""

    time_array = _as_finite_1d(times, "times")
    value_array = _as_finite_1d(values, "values")
    if len(time_array) != 3 or len(value_array) != 3:
        raise ValueError("quadratic refinement requires exactly three points")
    if np.any(np.diff(time_array) <= 0.0):
        raise ValueError("times must be strictly increasing")

    x0 = float(time_array[0] - time_array[1])
    x2 = float(time_array[2] - time_array[1])
    y0, y1, y2 = (float(item) for item in value_array)
    slope_left = (y1 - y0) / -x0
    slope_right = (y2 - y1) / x2
    curvature = (slope_right - slope_left) / (x2 - x0)
    linear = slope_left - curvature * x0
    if curvature >= 0.0:
        return float(time_array[1]), y1, False
    offset = -linear / (2.0 * curvature)
    if offset < x0 or offset > x2:
        return float(time_array[1]), y1, False
    vertex_value = y1 + linear * offset + curvature * offset * offset
    return float(time_array[1] + offset), vertex_value, True


def detect_local_maxima(
    times: Sequence[float] | FloatArray,
    values: Sequence[float] | FloatArray,
    *,
    quadratic: bool = True,
    minimum_value: float = -np.inf,
) -> EventLocalization:
    """Detect sample-local maxima, optionally using three-point refinement."""

    time_array, value_array = _trajectory(times, values)
    event_times: list[float] = []
    sample_indices: list[int] = []
    refined: list[bool] = []
    for index in range(1, len(time_array) - 1):
        is_maximum = (
            value_array[index] > value_array[index - 1]
            and value_array[index] >= value_array[index + 1]
            and value_array[index] >= minimum_value
        )
        if not is_maximum:
            continue
        if quadratic:
            event_time, _, was_refined = quadratic_vertex(
                time_array[index - 1 : index + 2],
                value_array[index - 1 : index + 2],
            )
        else:
            event_time = float(time_array[index])
            was_refined = False
        event_times.append(event_time)
        sample_indices.append(index)
        refined.append(was_refined)
    return EventLocalization(
        np.asarray(event_times, dtype=np.float64),
        np.asarray(sample_indices, dtype=np.int64),
        np.asarray(refined, dtype=np.bool_),
    )


def _lagrange_derivative(
    nodes: FloatArray,
    values: FloatArray,
    evaluation_time: float,
) -> float:
    derivative = 0.0
    for basis_index in range(3):
        other = [index for index in range(3) if index != basis_index]
        numerator = 2.0 * evaluation_time - nodes[other[0]] - nodes[other[1]]
        denominator = (nodes[basis_index] - nodes[other[0]]) * (
            nodes[basis_index] - nodes[other[1]]
        )
        derivative += values[basis_index] * numerator / denominator
    return float(derivative)


def finite_difference_derivative(
    times: Sequence[float] | FloatArray,
    values: Sequence[float] | FloatArray,
) -> FloatArray:
    """Differentiate using local quadratic formulas, including one-sided edges."""

    time_array, value_array = _trajectory(times, values)
    if len(time_array) == 2:
        slope = (value_array[1] - value_array[0]) / (time_array[1] - time_array[0])
        return np.asarray([slope, slope], dtype=np.float64)
    derivative = np.empty(len(time_array), dtype=np.float64)
    for index in range(len(time_array)):
        if index == 0:
            sample = slice(0, 3)
        elif index == len(time_array) - 1:
            sample = slice(len(time_array) - 3, len(time_array))
        else:
            sample = slice(index - 1, index + 2)
        derivative[index] = _lagrange_derivative(
            time_array[sample],
            value_array[sample],
            float(time_array[index]),
        )
    return derivative


def detect_derivative_threshold(
    times: Sequence[float] | FloatArray,
    values: Sequence[float] | FloatArray,
    derivative_level: float,
) -> EventLocalization:
    """Finite-difference derivative followed by linear upward crossings."""

    derivative = finite_difference_derivative(times, values)
    return detect_upward_crossings(
        times,
        derivative,
        derivative_level,
        localization="linear",
    )


def derivative_peaks_before_events(
    times: Sequence[float] | FloatArray,
    values: Sequence[float] | FloatArray,
    voltage_peak_times: Sequence[float] | FloatArray,
) -> EventLocalization:
    """Find each positive derivative maximum in a voltage-peak-bounded cycle.

    The first search starts at the trajectory beginning.  Later searches use
    ``previous_peak < t <= current_peak``.  A concave three-point derivative
    peak is refined only when its neighbors remain inside that interval.  A
    cycle without a positive derivative maximum contributes no event.
    """

    time_array, value_array = _trajectory(times, values)
    events = _as_finite_1d(voltage_peak_times, "voltage_peak_times")
    if np.any(np.diff(events) <= 0.0):
        raise ValueError("voltage_peak_times must be strictly increasing")
    derivative = finite_difference_derivative(time_array, value_array)
    localized: list[float] = []
    indices: list[int] = []
    refinement_flags: list[bool] = []
    previous = -np.inf
    for event in events:
        available = np.flatnonzero((time_array > previous) & (time_array <= event))
        if len(available) == 0:
            raise ValueError("no trajectory sample precedes a voltage peak")
        index = int(available[np.argmax(derivative[available])])
        if derivative[index] <= 0.0:
            previous = float(event)
            continue
        was_refined = False
        event_time = float(time_array[index])
        if (
            index > available[0]
            and index < available[-1]
            and derivative[index] > derivative[index - 1]
            and derivative[index] >= derivative[index + 1]
        ):
            event_time, _, was_refined = quadratic_vertex(
                time_array[index - 1 : index + 2],
                derivative[index - 1 : index + 2],
            )
        localized.append(event_time)
        indices.append(index)
        refinement_flags.append(was_refined)
        previous = float(event)
    return EventLocalization(
        np.asarray(localized, dtype=np.float64),
        np.asarray(indices, dtype=np.int64),
        np.asarray(refinement_flags, dtype=np.bool_),
    )


def derivative_peaks_before_local_maxima(
    times: Sequence[float] | FloatArray,
    values: Sequence[float] | FloatArray,
    *,
    minimum_voltage: float = -np.inf,
) -> EventLocalization:
    """Independently anchor one positive derivative maximum to each voltage peak."""

    time_array, value_array = _trajectory(times, values)
    maxima = detect_local_maxima(
        time_array,
        value_array,
        quadratic=True,
        minimum_value=minimum_voltage,
    )
    derivative = finite_difference_derivative(time_array, value_array)
    localized: list[float] = []
    indices: list[int] = []
    refinement_flags: list[bool] = []
    first_index = 0
    for peak_index in maxima.sample_indices:
        last_index = int(peak_index)
        if last_index < first_index:
            continue
        candidates = np.arange(first_index, last_index + 1, dtype=np.int64)
        index = int(candidates[np.argmax(derivative[candidates])])
        if derivative[index] > 0.0:
            event_time = float(time_array[index])
            was_refined = False
            if index > first_index and index < last_index:
                event_time, _, was_refined = quadratic_vertex(
                    time_array[index - 1 : index + 2],
                    derivative[index - 1 : index + 2],
                )
            localized.append(event_time)
            indices.append(index)
            refinement_flags.append(was_refined)
        first_index = last_index + 1
    return EventLocalization(
        np.asarray(localized, dtype=np.float64),
        np.asarray(indices, dtype=np.int64),
        np.asarray(refinement_flags, dtype=np.bool_),
    )


def merge_events(
    event_times: Sequence[float] | FloatArray,
    merge_window: float,
) -> MergeResult:
    """Sort then perform a keep-first, non-paralyzing refractory merge."""

    events = _as_finite_1d(event_times, "event_times")
    if merge_window < 0.0 or not isfinite(merge_window):
        raise ValueError("merge_window must be finite and non-negative")
    if len(events) == 0:
        return MergeResult(
            np.asarray([], dtype=np.float64),
            np.asarray([], dtype=np.int64),
            np.asarray([], dtype=np.int64),
            0,
        )
    order = np.argsort(events, kind="stable")
    sorted_events = events[order]
    kept_sorted_indices = [0]
    cluster_sorted = np.zeros(len(events), dtype=np.int64)
    cluster = 0
    last_retained = float(sorted_events[0])
    for sorted_index in range(1, len(sorted_events)):
        candidate = float(sorted_events[sorted_index])
        if candidate - last_retained >= merge_window:
            kept_sorted_indices.append(sorted_index)
            cluster += 1
            last_retained = candidate
        cluster_sorted[sorted_index] = cluster
    clusters_original = np.empty(len(events), dtype=np.int64)
    clusters_original[order] = cluster_sorted
    retained_original = order[np.asarray(kept_sorted_indices, dtype=np.int64)]
    return MergeResult(
        sorted_events[np.asarray(kept_sorted_indices, dtype=np.int64)],
        retained_original.astype(np.int64, copy=False),
        clusters_original,
        len(events) - len(kept_sorted_indices),
    )


def _stable_chronological(
    events: FloatArray,
) -> tuple[FloatArray, IntArray]:
    order = np.argsort(events, kind="stable")
    return events[order], order.astype(np.int64, copy=False)


def match_events_dp(
    reference_times: Sequence[float] | FloatArray,
    candidate_times: Sequence[float] | FloatArray,
    *,
    isi_fraction: float = 0.25,
    cost_scale: float | None = None,
) -> MatchResult:
    """Order-preserving minimum-cost match using a handwritten recurrence.

    Each insertion/deletion costs one.  A substitution is considered only when
    ``abs(dt) / cost_scale < 1``.  Inputs are stably sorted; ledger indices
    refer to the original input arrays.
    """

    reference_input = _as_finite_1d(reference_times, "reference_times")
    candidate_input = _as_finite_1d(candidate_times, "candidate_times")
    reference, reference_order = _stable_chronological(reference_input)
    candidate, candidate_order = _stable_chronological(candidate_input)
    if cost_scale is None:
        if len(reference) < 2:
            raise ValueError("two reference events or an explicit cost_scale are required")
        positive_isis = np.diff(reference)
        positive_isis = positive_isis[positive_isis > 0.0]
        if len(positive_isis) == 0:
            raise ValueError("reference median ISI is undefined")
        if isi_fraction <= 0.0 or not isfinite(isi_fraction):
            raise ValueError("isi_fraction must be finite and positive")
        cost_scale = float(isi_fraction * np.median(positive_isis))
    if cost_scale <= 0.0 or not isfinite(cost_scale):
        raise ValueError("cost_scale must be finite and positive")

    rows = len(reference) + 1
    columns = len(candidate) + 1
    costs = np.full((rows, columns), np.inf, dtype=np.float64)
    operation = np.zeros((rows, columns), dtype=np.int8)
    costs[:, 0] = np.arange(rows, dtype=np.float64)
    costs[0, :] = np.arange(columns, dtype=np.float64)
    operation[1:, 0] = 1  # delete reference
    operation[0, 1:] = 2  # insert candidate
    for row in range(1, rows):
        for column in range(1, columns):
            delete_cost = costs[row - 1, column] + 1.0
            insert_cost = costs[row, column - 1] + 1.0
            normalized = abs(reference[row - 1] - candidate[column - 1]) / cost_scale
            match_cost = costs[row - 1, column - 1] + normalized
            if normalized >= 1.0:
                match_cost = np.inf
            best = min(delete_cost, insert_cost, match_cost)
            costs[row, column] = best
            if match_cost == best:
                operation[row, column] = 3
            elif delete_cost <= insert_cost:
                operation[row, column] = 1
            else:
                operation[row, column] = 2

    row = len(reference)
    column = len(candidate)
    matches_reversed: list[tuple[int, int, float, float]] = []
    unmatched_reference: list[int] = []
    unmatched_candidate: list[int] = []
    while row > 0 or column > 0:
        step = int(operation[row, column])
        if step == 3:
            ref_sorted_index = row - 1
            cand_sorted_index = column - 1
            dt = float(candidate[cand_sorted_index] - reference[ref_sorted_index])
            matches_reversed.append(
                (
                    int(reference_order[ref_sorted_index]),
                    int(candidate_order[cand_sorted_index]),
                    dt,
                    abs(dt) / cost_scale,
                )
            )
            row -= 1
            column -= 1
        elif step == 1:
            unmatched_reference.append(int(reference_order[row - 1]))
            row -= 1
        elif step == 2:
            unmatched_candidate.append(int(candidate_order[column - 1]))
            column -= 1
        else:
            raise RuntimeError("invalid DP traceback")

    matches = tuple(reversed(matches_reversed))
    return MatchResult(
        matches,
        tuple(sorted(unmatched_reference)),
        tuple(sorted(unmatched_candidate)),
        float(costs[-1, -1]),
        float(cost_scale),
    )


def van_rossum_distance(
    first_times: Sequence[float] | FloatArray,
    second_times: Sequence[float] | FloatArray,
    tau: float,
) -> float:
    r"""Closed-form van Rossum distance for exponential causal kernels.

    This uses the dimensionless normalization

    .. math::
       D^2 = \tfrac12\sum_{ij}e^{-|a_i-a_j|/\tau}
           + \tfrac12\sum_{ij}e^{-|b_i-b_j|/\tau}
           - \sum_{ij}e^{-|a_i-b_j|/\tau}.
    """

    first = _as_finite_1d(first_times, "first_times")
    second = _as_finite_1d(second_times, "second_times")
    if tau <= 0.0 or not isfinite(tau):
        raise ValueError("tau must be finite and positive")

    first_self = 0.0
    for left in first:
        for right in first:
            first_self += exp(-abs(float(left - right)) / tau)
    second_self = 0.0
    for left in second:
        for right in second:
            second_self += exp(-abs(float(left - right)) / tau)
    cross = 0.0
    for left in first:
        for right in second:
            cross += exp(-abs(float(left - right)) / tau)
    squared = 0.5 * first_self + 0.5 * second_self - cross
    return sqrt(max(0.0, squared))


def phase_locking(phases: Sequence[float] | FloatArray) -> PhaseLockingResult:
    """Summarize phases in radians by the first circular moment."""

    phase_array = _as_finite_1d(phases, "phases")
    if len(phase_array) == 0:
        return PhaseLockingResult(0, float("nan"), float("nan"), float("nan"))
    cosine = sum(cos(float(phase)) for phase in phase_array) / len(phase_array)
    sine = sum(sin(float(phase)) for phase in phase_array) / len(phase_array)
    mean_phase = atan2(sine, cosine)
    lag_fraction = mean_phase / (2.0 * pi)
    return PhaseLockingResult(
        len(phase_array),
        hypot(cosine, sine),
        mean_phase,
        lag_fraction,
    )


def phase_locking_to_reference(
    reference_times: Sequence[float] | FloatArray,
    observed_times: Sequence[float] | FloatArray,
) -> PhaseLockingResult:
    """Convert observations to phase within reference intervals, then summarize."""

    reference = np.sort(_as_finite_1d(reference_times, "reference_times"))
    observed = _as_finite_1d(observed_times, "observed_times")
    if len(reference) < 2 or np.any(np.diff(reference) <= 0.0):
        raise ValueError("at least two unique reference events are required")
    phases: list[float] = []
    for event in observed:
        interval = int(np.searchsorted(reference, event, side="right") - 1)
        if interval < 0 or interval >= len(reference) - 1:
            continue
        fraction = (event - reference[interval]) / (reference[interval + 1] - reference[interval])
        phases.append(float(2.0 * pi * fraction))
    return phase_locking(phases)


def burst_labels(
    event_times: Sequence[float] | FloatArray,
    max_isi: float,
    *,
    min_spikes: int = 3,
) -> IntArray:
    """Label events in contiguous short-ISI runs; non-burst events are ``-1``."""

    events = _as_finite_1d(event_times, "event_times")
    if np.any(np.diff(events) <= 0.0):
        raise ValueError("event_times must be strictly increasing")
    if max_isi < 0.0 or not isfinite(max_isi):
        raise ValueError("max_isi must be finite and non-negative")
    if min_spikes < 2:
        raise ValueError("min_spikes must be at least two")
    labels = np.full(len(events), -1, dtype=np.int64)
    if len(events) < min_spikes:
        return labels
    short_edges = np.diff(events) <= max_isi
    edge = 0
    burst_id = 0
    while edge < len(short_edges):
        if not short_edges[edge]:
            edge += 1
            continue
        run_start = edge
        while edge + 1 < len(short_edges) and short_edges[edge + 1]:
            edge += 1
        run_end = edge
        spike_count = run_end - run_start + 2
        if spike_count >= min_spikes:
            labels[run_start : run_end + 2] = burst_id
            burst_id += 1
        edge += 1
    return labels


def classify_prc(
    phase_shifts: Sequence[float] | FloatArray,
    error_budget: float,
) -> Literal["type_i", "type_ii", "indeterminate"]:
    """Apply the frozen Type-I/Type-II phase-response classification rule."""

    shifts = _as_finite_1d(phase_shifts, "phase_shifts")
    if error_budget < 0.0 or not isfinite(error_budget):
        raise ValueError("error_budget must be finite and non-negative")
    positive = bool(np.any(shifts > error_budget))
    negative = bool(np.any(shifts < -error_budget))
    if positive and negative:
        return "type_ii"
    if positive and not negative:
        return "type_i"
    return "indeterminate"


__all__ = [
    "BoolArray",
    "EventLocalization",
    "FloatArray",
    "IntArray",
    "MatchResult",
    "MergeResult",
    "PhaseLockingResult",
    "bisect_root",
    "burst_labels",
    "classify_prc",
    "derivative_peaks_before_events",
    "derivative_peaks_before_local_maxima",
    "detect_derivative_threshold",
    "detect_local_maxima",
    "detect_upward_crossings",
    "finite_difference_derivative",
    "match_events_dp",
    "merge_events",
    "phase_locking",
    "phase_locking_to_reference",
    "quadratic_vertex",
    "van_rossum_distance",
]
