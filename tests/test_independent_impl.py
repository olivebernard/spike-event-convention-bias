"""Analytic and metamorphic tests for the clean-room reference implementation."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from math import asin, exp, pi, sin, sqrt
from pathlib import Path

import numpy as np
import pytest

from validation.independent_impl import (
    bisect_root,
    burst_labels,
    classify_prc,
    derivative_peaks_before_events,
    derivative_peaks_before_local_maxima,
    detect_derivative_threshold,
    detect_local_maxima,
    detect_upward_crossings,
    finite_difference_derivative,
    match_events_dp,
    merge_events,
    phase_locking,
    phase_locking_to_reference,
    quadratic_vertex,
    van_rossum_distance,
)
from validation.independent_runner import run_controls


def _frozen_pulse_value(
    time: float,
    *,
    onset: float,
    rise: float,
    fall: float,
    baseline: float = -60.0,
    amplitude: float = 100.0,
) -> float:
    peak = onset + rise
    if onset <= time <= peak:
        return baseline + amplitude * sin(pi * (time - onset) / (2.0 * rise)) ** 2
    if peak < time <= peak + fall:
        return baseline + amplitude * np.cos(pi * (time - peak) / (2.0 * fall)) ** 2
    return baseline


def _frozen_pulse_train(
    times: np.ndarray,
    pulses: list[tuple[float, float, float]],
    *,
    baseline: float = -60.0,
    amplitude: float = 100.0,
) -> np.ndarray:
    values = np.full(len(times), baseline, dtype=np.float64)
    for index, time in enumerate(times):
        for onset, rise, fall in pulses:
            pulse_value = _frozen_pulse_value(
                float(time),
                onset=onset,
                rise=rise,
                fall=fall,
                baseline=baseline,
                amplitude=amplitude,
            )
            values[index] = max(values[index], pulse_value)
    return values


def test_bisection_finds_nonlinear_root_and_rejects_bad_bracket() -> None:
    root = bisect_root(lambda time: time**3 + time - 2.0, 0.0, 2.0)
    assert root == pytest.approx(1.0, abs=1e-12)
    with pytest.raises(ValueError, match="bracketed"):
        bisect_root(lambda time: time**2 + 1.0, -1.0, 1.0)


def test_crossing_localizations_have_frozen_first_above_semantics() -> None:
    times = np.asarray([-0.4, 0.1, 0.6, 1.1])
    values = 2.0 * (times - 0.35)
    grid = detect_upward_crossings(times, values, 0.0, localization="grid")
    linear = detect_upward_crossings(times, values, 0.0, localization="linear")
    root = detect_upward_crossings(
        times,
        values,
        0.0,
        localization="root",
        signal=lambda time: 2.0 * (time - 0.35),
    )
    assert grid.times.tolist() == [0.6]
    assert grid.sample_indices.tolist() == [2]
    assert not grid.refined[0]
    assert linear.times == pytest.approx([0.35])
    assert root.times == pytest.approx([0.35], abs=1e-12)


def test_crossings_are_upward_only_and_include_right_equality() -> None:
    times = [0.0, 1.0, 2.0, 3.0, 4.0]
    values = [-1.0, 0.0, 1.0, 0.0, -1.0]
    result = detect_upward_crossings(times, values, 0.0, localization="grid")
    assert result.times.tolist() == [1.0]


def test_crossing_translation_and_amplitude_offset_invariance() -> None:
    times = np.linspace(-1.0, 2.0, 14)
    values = (times - 0.2) + 0.1 * (times - 0.2) ** 3
    baseline = detect_upward_crossings(times, values, 0.0, localization="linear")
    translated = detect_upward_crossings(
        times + 17.5,
        values + 23.0,
        23.0,
        localization="linear",
    )
    assert translated.times - 17.5 == pytest.approx(baseline.times, abs=5e-15)


def test_linear_crossing_error_decreases_under_sampling_refinement() -> None:
    exact = 0.4
    signal = lambda time: np.exp(time) - np.exp(exact)  # noqa: E731
    errors = []
    for spacing in [0.5, 0.25, 0.125]:
        times = np.arange(-0.5, 1.0 + spacing / 2.0, spacing)
        values = signal(times)
        localized = detect_upward_crossings(times, values, 0.0, localization="linear")
        errors.append(abs(localized.times[0] - exact))
    assert errors[2] < errors[1] < errors[0]


def test_irregular_three_point_quadratic_vertex_is_exact() -> None:
    times = np.asarray([-0.8, 0.1, 1.3])
    values = 4.2 - 1.7 * (times - 0.37) ** 2
    time, value, refined = quadratic_vertex(times, values)
    assert refined
    assert time == pytest.approx(0.37, abs=2e-16)
    assert value == pytest.approx(4.2, abs=1e-15)


def test_quadratic_refinement_falls_back_for_nonconcave_triplet() -> None:
    time, value, refined = quadratic_vertex([-1.0, 0.0, 1.0], [1.0, 0.0, 1.0])
    assert (time, value, refined) == (0.0, 0.0, False)


def test_local_maxima_detect_two_peaks_and_refine_asymmetric_sampling() -> None:
    first_times = np.asarray([-1.0, -0.3, 0.2, 0.9])
    second_times = np.asarray([2.1, 2.9, 3.4, 4.0])
    times = np.concatenate([first_times, second_times])
    first_peak = 2.0 - (first_times - 0.1) ** 2
    valley_and_second = 3.0 - 0.5 * (second_times - 3.1) ** 2
    values = np.concatenate([first_peak, valley_and_second])
    result = detect_local_maxima(times, values)
    assert result.times == pytest.approx([0.1, 3.1], abs=2e-15)
    assert result.refined.tolist() == [True, True]


def test_finite_difference_is_exact_for_quadratic_on_irregular_grid() -> None:
    times = np.asarray([-2.0, -1.1, -0.2, 0.6, 1.9, 3.0])
    values = -0.75 * times**2 + 2.5 * times - 8.0
    expected = -1.5 * times + 2.5
    assert finite_difference_derivative(times, values) == pytest.approx(expected, abs=2e-14)


def test_derivative_threshold_linear_is_exact_for_quadratic_signal() -> None:
    times = np.asarray([-1.0, -0.3, 0.2, 0.9, 1.5])
    values = times**2
    result = detect_derivative_threshold(times, values, 1.0)
    assert result.times == pytest.approx([0.5], abs=2e-15)


def test_derivative_peak_precedes_gaussian_voltage_peak() -> None:
    times = np.arange(-2.0, 2.0001, 0.002)
    values = np.exp(-(times**2))
    result = derivative_peaks_before_events(times, values, [0.0])
    assert result.times == pytest.approx([-1.0 / sqrt(2.0)], abs=1e-5)
    assert result.times[0] < 0.0


def test_derivative_peaks_are_anchored_to_independently_detected_voltage_maxima() -> None:
    times = np.arange(-3.0, 8.0001, 0.002)
    values = np.exp(-(times**2)) + np.exp(-((times - 5.0) ** 2))
    result = derivative_peaks_before_local_maxima(
        times,
        values,
        minimum_voltage=0.5,
    )
    voltage_peaks = detect_local_maxima(times, values, minimum_value=0.5)
    assert len(result.times) == len(voltage_peaks.times) == 2
    assert np.all(result.times < voltage_peaks.times)
    assert result.times[1] > voltage_peaks.times[0]


@pytest.mark.parametrize(
    ("onset", "rise", "fall"),
    [(8.0, 2.0, 2.0), (8.5, 1.5, 5.0)],
)
def test_frozen_pulse_family_exact_crossings_peak_and_derivative_peak(
    onset: float,
    rise: float,
    fall: float,
) -> None:
    times = np.arange(0.0, 16.0001, 0.001)
    signal = lambda time: _frozen_pulse_value(  # noqa: E731
        time,
        onset=onset,
        rise=rise,
        fall=fall,
    )
    values = np.asarray([signal(float(time)) for time in times])
    for threshold in (-20.0, 0.0, 20.0):
        exact = onset + (2.0 * rise / pi) * asin(sqrt((threshold + 60.0) / 100.0))
        crossings = detect_upward_crossings(
            times,
            values,
            threshold,
            localization="bisection",
            signal=signal,
        )
        assert crossings.times == pytest.approx([exact], abs=1e-12)
    peaks = detect_local_maxima(times, values)
    if rise == fall:
        assert peaks.times == pytest.approx([onset + rise], abs=2e-12)
    else:
        # The frozen asymmetric pulse is C1 but has unequal curvature on its
        # two sides. Three-point quadratic localization converges to, but is
        # not exactly equal to, the analytic peak on a finite grid.
        assert abs(peaks.times[0] - (onset + rise)) < 0.0005
    derivative_peak = derivative_peaks_before_events(times, values, [onset + rise])
    assert derivative_peak.times == pytest.approx([onset + rise / 2.0], abs=2e-6)
    derivative = finite_difference_derivative(times, values)
    peak_index = int(np.argmax(derivative[times <= onset + rise]))
    assert derivative[peak_index] == pytest.approx(100.0 * pi / (2.0 * rise), rel=2e-6)


def test_frozen_grazing_control_has_peak_but_no_continuous_mid_crossing() -> None:
    onset = 28.0
    rise = 2.0
    times = np.arange(0.0, 60.0001, 0.001)
    signal = lambda time: _frozen_pulse_value(  # noqa: E731
        time,
        onset=onset,
        rise=rise,
        fall=2.0,
        amplitude=60.0,
    )
    values = np.asarray([signal(float(time)) for time in times])
    low = detect_upward_crossings(
        times,
        values,
        -20.0,
        localization="bisection",
        signal=signal,
    )
    middle = detect_upward_crossings(
        times,
        values,
        0.0,
        localization="bisection",
        signal=signal,
    )
    high = detect_upward_crossings(
        times,
        values,
        20.0,
        localization="bisection",
        signal=signal,
    )
    assert len(low.times) == 1
    assert len(middle.times) == 0
    assert len(high.times) == 0
    assert detect_local_maxima(times, values).times == pytest.approx([30.0], abs=2e-12)


def test_frozen_close_doublet_merge_count() -> None:
    pulses = [(28.0, 0.2, 0.2), (28.75, 0.2, 0.2)]
    times = np.arange(0.0, 60.0001, 0.001)
    values = _frozen_pulse_train(times, pulses)

    def signal(time: float) -> float:
        return max(
            _frozen_pulse_value(time, onset=onset, rise=rise, fall=fall)
            for onset, rise, fall in pulses
        )

    events = detect_upward_crossings(
        times,
        values,
        0.0,
        localization="bisection",
        signal=signal,
    ).times
    assert len(events) == 2
    assert len(merge_events(events, 1.0).times) == 1


def test_merge_is_keep_first_non_paralyzing_and_counts_removals() -> None:
    merged = merge_events([1.8, 0.9, 0.0, 1.0, 2.0], merge_window=1.0)
    assert merged.times.tolist() == [0.0, 1.0, 2.0]
    assert merged.removed_count == 2
    assert len(np.unique(merged.cluster_of_original_event)) == 3


def test_merge_is_input_permutation_invariant_except_original_indices() -> None:
    first = merge_events([0.0, 0.2, 1.0, 2.1], 1.0)
    second = merge_events([2.1, 1.0, 0.2, 0.0], 1.0)
    assert second.times == pytest.approx(first.times)
    assert second.removed_count == first.removed_count


def test_zero_merge_retains_duplicate_events() -> None:
    result = merge_events([1.0, 1.0, 1.5], 0.0)
    assert result.times.tolist() == [1.0, 1.0, 1.5]
    assert result.removed_count == 0


def test_dp_matches_in_order_and_retains_full_unmatched_ledger() -> None:
    result = match_events_dp([0.0, 10.0, 20.0], [0.3, 10.2, 25.0])
    assert [(item[0], item[1]) for item in result.matches] == [(0, 0), (1, 1)]
    assert [item[2] for item in result.matches] == pytest.approx([0.3, 0.2])
    assert result.unmatched_reference == (2,)
    assert result.unmatched_candidate == (2,)
    assert result.unmatched_fraction == pytest.approx(1.0 / 3.0)


def test_dp_match_at_gap_boundary_is_forbidden() -> None:
    result = match_events_dp([0.0], [2.0], cost_scale=2.0)
    assert result.matches == ()
    assert result.unmatched_reference == (0,)
    assert result.unmatched_candidate == (0,)
    assert result.total_cost == 2.0


def test_dp_is_chronological_under_input_permutations() -> None:
    baseline = match_events_dp([0.0, 10.0, 20.0], [0.2, 9.8, 20.1])
    permuted = match_events_dp([20.0, 0.0, 10.0], [9.8, 20.1, 0.2])
    baseline_offsets = sorted(item[2] for item in baseline.matches)
    permuted_offsets = sorted(item[2] for item in permuted.matches)
    assert permuted_offsets == pytest.approx(baseline_offsets)
    assert permuted.total_cost == pytest.approx(baseline.total_cost)


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ([], []),
        ([0.0], [0.0]),
        ([0.0, 2.0, 8.0], [1.0, 4.0]),
    ],
)
def test_van_rossum_identity_and_symmetry(
    first: list[float],
    second: list[float],
) -> None:
    forward = van_rossum_distance(first, second, 2.0)
    reverse = van_rossum_distance(second, first, 2.0)
    assert forward == pytest.approx(reverse, abs=2e-15)
    assert van_rossum_distance(first, first, 2.0) == pytest.approx(0.0, abs=2e-15)


def test_van_rossum_single_spike_closed_form() -> None:
    shift = 0.7
    tau = 3.0
    expected = sqrt(1.0 - exp(-shift / tau))
    assert van_rossum_distance([0.0], [shift], tau) == pytest.approx(expected, abs=2e-15)


def test_van_rossum_is_translation_and_permutation_invariant() -> None:
    first = np.asarray([4.0, 0.0, 10.0])
    second = np.asarray([10.4, 0.2, 4.1])
    baseline = van_rossum_distance(first, second, 1.0)
    transformed = van_rossum_distance(first[::-1] + 10_000.0, second[[1, 2, 0]] + 10_000.0, 1.0)
    assert transformed == pytest.approx(baseline, abs=5e-13)


def test_phase_locking_known_phase_and_translation_invariance() -> None:
    reference = np.arange(0.0, 70.0, 10.0)
    observed = reference[:-1] + 2.5
    baseline = phase_locking_to_reference(reference, observed)
    translated = phase_locking_to_reference(reference + 123.4, observed + 123.4)
    assert baseline.count == 6
    assert baseline.magnitude == pytest.approx(1.0, abs=2e-15)
    assert baseline.mean_phase == pytest.approx(pi / 2.0, abs=2e-15)
    assert baseline.mean_lag_fraction == pytest.approx(0.25, abs=2e-15)
    assert translated.magnitude == pytest.approx(baseline.magnitude, abs=2e-15)
    assert translated.mean_lag_fraction == pytest.approx(
        baseline.mean_lag_fraction,
        abs=2e-15,
    )


def test_identical_train_phase_locking_negative_control() -> None:
    events = np.arange(0.0, 70.0, 10.0)
    match = match_events_dp(events, events)
    result = phase_locking_to_reference(events, events)
    assert len(match.matches) == len(events)
    assert [item[2] for item in match.matches] == pytest.approx(np.zeros(len(events)))
    assert match.unmatched_reference == ()
    assert match.unmatched_candidate == ()
    assert van_rossum_distance(events, events, 1.0) == pytest.approx(0.0, abs=2e-15)
    assert result.count == len(events) - 1
    assert result.magnitude == pytest.approx(1.0, abs=2e-15)
    assert result.mean_phase == pytest.approx(0.0, abs=2e-15)
    assert result.mean_lag_fraction == pytest.approx(0.0, abs=2e-15)


def test_phase_locking_opposite_phases_cancel() -> None:
    result = phase_locking([0.0, pi])
    assert result.magnitude == pytest.approx(0.0, abs=1e-15)


def test_frozen_shape_only_prc_reverses_peak_to_mid_threshold_class() -> None:
    phases = np.arange(16, dtype=np.float64) / 16.0
    alpha_mid = (2.0 / pi) * asin(sqrt(0.6))
    rise_change = 0.8 * np.sin(2.0 * pi * phases)
    peak_shifts = np.full(16, 0.2)
    middle_threshold_shifts = 0.2 - (1.0 - alpha_mid) * rise_change
    assert classify_prc(peak_shifts, 1e-12) == "type_i"
    assert classify_prc(middle_threshold_shifts, 1e-12) == "type_ii"
    assert np.min(middle_threshold_shifts) < 0.0 < np.max(middle_threshold_shifts)


def test_frozen_synthetic_pair_van_rossum_ranking_reversal() -> None:
    period = 20.0
    count = 20
    tau = 0.05 * period
    peaks_a = np.arange(count, dtype=np.float64) * period
    condition_a_b = peaks_a + 0.25
    condition_b_b = peaks_a.copy()
    peak_distance_a = van_rossum_distance(peaks_a, condition_a_b, tau)
    peak_distance_b = van_rossum_distance(peaks_a, condition_b_b, tau)
    assert peak_distance_b < peak_distance_a

    alpha_mid = (2.0 / pi) * asin(sqrt(0.6))
    middle_a = peaks_a - (1.0 - alpha_mid) * 2.0
    condition_a_middle_b = condition_a_b - (1.0 - alpha_mid) * 2.0
    condition_b_middle_b = condition_b_b - (1.0 - alpha_mid) * 3.0
    middle_distance_a = van_rossum_distance(middle_a, condition_a_middle_b, tau)
    middle_distance_b = van_rossum_distance(middle_a, condition_b_middle_b, tau)
    assert (1.0 - alpha_mid) > 0.25
    assert middle_distance_a < middle_distance_b


def test_burst_labels_include_boundary_isi_and_are_translation_invariant() -> None:
    events = np.asarray([0.0, 0.5, 1.0, 4.0, 4.2, 4.4, 8.0, 8.1])
    baseline = burst_labels(events, 0.5)
    translated = burst_labels(events + 90.0, 0.5)
    assert baseline.tolist() == [0, 0, 0, 1, 1, 1, -1, -1]
    assert translated.tolist() == baseline.tolist()


def test_burst_labels_change_when_merge_removes_required_spikes() -> None:
    events = np.asarray([0.0, 0.1, 0.2, 3.0])
    before = burst_labels(events, 0.5)
    after_merge = burst_labels(merge_events(events, 0.15).times, 0.5)
    assert before.tolist() == [0, 0, 0, -1]
    assert after_merge.tolist() == [-1, -1, -1]


@pytest.mark.parametrize(
    ("shifts", "expected"),
    [
        ([0.0, 0.2, 0.4], "type_i"),
        ([-0.3, 0.4], "type_ii"),
        ([-0.05, 0.0, 0.05], "indeterminate"),
        ([-0.2, -0.3], "indeterminate"),
    ],
)
def test_frozen_prc_classification(
    shifts: list[float],
    expected: str,
) -> None:
    assert classify_prc(shifts, error_budget=0.1) == expected


def test_bad_trajectory_inputs_are_rejected() -> None:
    with pytest.raises(ValueError, match="strictly increasing"):
        detect_upward_crossings([0.0, 0.0], [-1.0, 1.0], 0.0)
    with pytest.raises(ValueError, match="finite"):
        van_rossum_distance([float("nan")], [], 1.0)
    with pytest.raises(ValueError, match="strictly increasing"):
        burst_labels([0.0, 1.0, 0.5], 1.0)


def test_runner_controls_are_machine_readable_and_pass() -> None:
    result = run_controls()
    assert result["schema_version"] == 1
    assert result["status"] == "pass"
    assert result["summary"]["failed"] == 0
    serialized = json.dumps(result, allow_nan=False)
    assert "clean_room_independent" in serialized


def test_runner_cli_emits_json() -> None:
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
        output = Path(directory) / "independent-controls.json"
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "validation.independent_runner",
                "--output",
                str(output),
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert completed.returncode == 0, completed.stderr
        stdout_result = json.loads(completed.stdout)
        file_result = json.loads(output.read_text(encoding="utf-8"))
        assert stdout_result["status"] == "pass"
        assert file_result["summary"] == stdout_result["summary"]
