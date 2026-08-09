"""Frozen timing, count, burst, synchrony, phase, and PRC endpoints."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .matching import MatchResult, match_events, median_isi
from .trajectory import FloatArray


@dataclass(frozen=True)
class TimingMetrics:
    signed_shifts: FloatArray
    absolute_shifts: FloatArray
    normalized_shifts: FloatArray
    median_signed_shift: float
    percentile95_absolute_shift: float
    unmatched_fraction: float


@dataclass(frozen=True)
class CountMetrics:
    left_count: int
    right_count: int
    count_change: int
    left_rate: float
    right_rate: float
    rate_change: float
    median_isi_change: float


@dataclass(frozen=True)
class PhaseLocking:
    magnitude: float
    mean_lag_radians: float
    matched_pairs: int


@dataclass(frozen=True)
class PRCDifference:
    phase: FloatArray
    difference: FloatArray
    rms_difference: float
    max_absolute_difference: float
    left_type: str
    right_type: str
    reversal: bool


def timing_metrics(result: MatchResult) -> TimingMetrics:
    shifts = np.asarray(
        [row.right_time - row.left_time for row in result.matched], dtype=np.float64
    )
    absolute = np.abs(shifts)
    normalized = shifts / result.median_isi
    return TimingMetrics(
        shifts,
        absolute,
        normalized,
        float(np.median(shifts)) if len(shifts) else float("nan"),
        float(np.percentile(absolute, 95)) if len(absolute) else float("nan"),
        result.unmatched_fraction,
    )


def count_metrics(
    left: FloatArray | list[float],
    right: FloatArray | list[float],
    *,
    observation_duration: float,
) -> CountMetrics:
    a, b = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    if observation_duration <= 0:
        raise ValueError("observation_duration must be positive")
    left_isi = median_isi(a) if len(a) >= 2 else float("nan")
    right_isi = median_isi(b) if len(b) >= 2 else float("nan")
    return CountMetrics(
        len(a),
        len(b),
        len(b) - len(a),
        len(a) / observation_duration,
        len(b) / observation_duration,
        (len(b) - len(a)) / observation_duration,
        right_isi - left_isi,
    )


def burst_labels(
    times: FloatArray | list[float],
    *,
    max_within_burst_isi: float,
    min_spikes: int = 3,
) -> FloatArray:
    """Label contiguous short-ISI runs; non-burst events receive ``-1``."""

    events = np.asarray(times, dtype=float)
    if max_within_burst_isi <= 0:
        raise ValueError("burst cutoff must be positive")
    if min_spikes < 2:
        raise ValueError("min_spikes must be at least two")
    if len(events) == 0:
        return np.asarray([], dtype=np.int64)
    if np.any(np.diff(events) <= 0):
        raise ValueError("event times must increase strictly")
    labels = np.full(len(events), -1, dtype=np.int64)
    if len(events) < min_spikes:
        return labels
    short_edges = np.diff(events) <= max_within_burst_isi
    edge = 0
    burst_id = 0
    while edge < len(short_edges):
        if not short_edges[edge]:
            edge += 1
            continue
        start = edge
        while edge + 1 < len(short_edges) and short_edges[edge + 1]:
            edge += 1
        end = edge
        if end - start + 2 >= min_spikes:
            labels[start : end + 2] = burst_id
            burst_id += 1
        edge += 1
    return labels


def burst_label_change(
    left: FloatArray | list[float],
    right: FloatArray | list[float],
    *,
    max_within_burst_isi: float,
    reference_median_isi: float | None = None,
) -> float:
    """Fraction of matched events whose binary burst membership differs.

    Burst-cluster identifiers are local to each event train and are therefore
    not compared directly.  This matched-event quantity is permutation
    invariant with respect to cluster numbering, but it intentionally does not
    measure global burst presence/count or unmatched burst events.  Those
    coverage quantities must be reported separately.
    """

    match = match_events(left, right, reference_median_isi=reference_median_isi)
    labels_a = burst_labels(left, max_within_burst_isi=max_within_burst_isi)
    labels_b = burst_labels(right, max_within_burst_isi=max_within_burst_isi)
    if not match.matched:
        return float("nan")
    changes = [
        (labels_a[row.left_index] >= 0) != (labels_b[row.right_index] >= 0)
        for row in match.matched
        if row.left_index is not None and row.right_index is not None
    ]
    return float(np.mean(changes))


def van_rossum_distance(
    left: FloatArray | list[float],
    right: FloatArray | list[float],
    *,
    tau: float,
) -> float:
    """Exact exponential-kernel van Rossum distance."""

    if tau <= 0:
        raise ValueError("tau must be positive")
    a, b = np.asarray(left, dtype=float), np.asarray(right, dtype=float)

    def kernel_sum(x: FloatArray, y: FloatArray) -> float:
        if not len(x) or not len(y):
            return 0.0
        return float(np.exp(-np.abs(x[:, None] - y[None, :]) / tau).sum())

    squared = 0.5 * kernel_sum(a, a) + 0.5 * kernel_sum(b, b) - kernel_sum(a, b)
    return float(np.sqrt(max(squared, 0.0)))


def phase_locking(
    left: FloatArray | list[float],
    right: FloatArray | list[float],
    *,
    reference_isi: float,
) -> PhaseLocking:
    match = match_events(left, right, reference_median_isi=reference_isi)
    if not match.matched:
        return PhaseLocking(float("nan"), float("nan"), 0)
    phases = np.asarray(
        [
            2.0 * np.pi * (row.right_time - row.left_time) / reference_isi
            for row in match.matched
        ]
    )
    vector = np.mean(np.exp(1j * phases))
    return PhaseLocking(float(abs(vector)), float(np.angle(vector)), len(phases))


def classify_prc(shifts: FloatArray | list[float], *, error_budget: float) -> str:
    values = np.asarray(shifts, dtype=float)
    positive = bool(np.any(values > error_budget))
    negative = bool(np.any(values < -error_budget))
    if positive and not negative:
        return "type_i"
    if positive and negative:
        return "type_ii"
    return "indeterminate"


def phase_resolved_prc_difference(
    phase: FloatArray | list[float],
    left: FloatArray | list[float],
    right: FloatArray | list[float],
    *,
    error_budget: float,
) -> PRCDifference:
    p = np.asarray(phase, dtype=float)
    a, b = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    if p.shape != a.shape or a.shape != b.shape:
        raise ValueError("phase and both PRCs must have identical shapes")
    difference = b - a
    left_type = classify_prc(a, error_budget=error_budget)
    right_type = classify_prc(b, error_budget=error_budget)
    reversal = {left_type, right_type} == {"type_i", "type_ii"}
    return PRCDifference(
        p,
        difference,
        float(np.sqrt(np.mean(difference**2))),
        float(np.max(np.abs(difference))),
        left_type,
        right_type,
        reversal,
    )


def synchrony_ranking_reversal(
    left_condition: tuple[float, float],
    right_condition: tuple[float, float],
    *,
    tie_budget: float,
) -> bool:
    """Compare two predeclared condition distances under two conventions."""

    left_delta = left_condition[0] - left_condition[1]
    right_delta = right_condition[0] - right_condition[1]
    return (
        abs(left_delta) > tie_budget
        and abs(right_delta) > tie_budget
        and left_delta * right_delta < 0
    )


def conclusion_reversal(left: str, right: str) -> bool:
    """Frozen categorical rule: only Type-I/Type-II changes reverse."""

    return {left, right} == {"type_i", "type_ii"}


def normalized_downstream_sensitivity(change: float, *, fixed_scale: float) -> float:
    if fixed_scale <= 0:
        raise ValueError("fixed scale must be positive")
    return abs(change) / fixed_scale


def classify_cell(
    *,
    unmatched_fraction: float,
    categorical_reversal: bool,
    percentile95_absolute_shift: float,
    median_reference_isi: float,
    metric_time_scale: float,
) -> str:
    if unmatched_fraction > 0.0 or categorical_reversal:
        return "unsafe"
    if (
        percentile95_absolute_shift > 0.01 * median_reference_isi
        or percentile95_absolute_shift > 0.10 * metric_time_scale
    ):
        return "timing-sensitive"
    return "safe"
