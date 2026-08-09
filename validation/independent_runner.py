"""Run bounded clean-room controls and emit machine-readable JSON."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from math import asin, exp, pi, sin, sqrt
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from validation.independent_impl import (
    burst_labels,
    classify_prc,
    derivative_peaks_before_events,
    detect_local_maxima,
    detect_upward_crossings,
    finite_difference_derivative,
    match_events_dp,
    merge_events,
    phase_locking_to_reference,
    van_rossum_distance,
)


def _check(
    name: str,
    measured: Any,
    expected: Any,
    tolerance: float,
) -> dict[str, Any]:
    measured_array = np.asarray(measured)
    expected_array = np.asarray(expected)
    if measured_array.shape != expected_array.shape:
        passed = False
        error = float("inf")
    elif measured_array.size == 0:
        passed = True
        error = 0.0
    else:
        error = float(np.max(np.abs(measured_array - expected_array)))
        passed = bool(error <= tolerance)
    return {
        "name": name,
        "passed": passed,
        "max_abs_error": error,
        "tolerance": tolerance,
        "measured": measured_array.tolist(),
        "expected": expected_array.tolist(),
    }


def run_controls() -> dict[str, Any]:
    """Execute deterministic analytic and metamorphic controls."""

    start = perf_counter()
    checks: list[dict[str, Any]] = []

    sample_times = np.arange(-2.0, 2.01, 0.2)
    linear_signal = lambda time: 3.0 * (time - 0.35)  # noqa: E731
    linear_values = np.asarray([linear_signal(time) for time in sample_times])
    root = detect_upward_crossings(
        sample_times,
        linear_values,
        0.0,
        localization="bisection",
        signal=linear_signal,
    )
    checks.append(_check("exact_linear_crossing", root.times, [0.35], 1e-11))

    parabola_times = np.arange(-1.0, 3.01, 0.2)
    parabola_values = 7.0 - 2.5 * (parabola_times - 0.37) ** 2
    peak = detect_local_maxima(parabola_times, parabola_values)
    checks.append(_check("quadratic_peak", peak.times, [0.37], 2e-14))

    polynomial_times = np.asarray([-1.0, -0.4, 0.2, 0.9, 1.7])
    polynomial_values = 2.0 * polynomial_times**2 - 3.0 * polynomial_times + 5.0
    derivative = finite_difference_derivative(polynomial_times, polynomial_values)
    checks.append(
        _check(
            "finite_difference_quadratic",
            derivative,
            4.0 * polynomial_times - 3.0,
            2e-13,
        )
    )

    gaussian_times = np.arange(-2.0, 2.001, 0.01)
    gaussian_values = np.exp(-(gaussian_times**2))
    derivative_peak = derivative_peaks_before_events(
        gaussian_times,
        gaussian_values,
        [0.0],
    )
    exact_derivative_peak = -1.0 / sqrt(2.0)
    checks.append(
        _check(
            "gaussian_derivative_peak",
            derivative_peak.times,
            [exact_derivative_peak],
            2e-4,
        )
    )

    merged = merge_events([2.0, 0.0, 0.4, 1.0, 1.9], 1.0)
    checks.append(_check("merge_keep_first", merged.times, [0.0, 1.0, 2.0], 0.0))

    matching = match_events_dp([0.0, 10.0, 20.0], [0.2, 9.8, 30.0])
    checks.append(
        _check(
            "dp_matched_time_offsets",
            [match[2] for match in matching.matches],
            [0.2, -0.2],
            1e-14,
        )
    )
    checks.append(
        _check(
            "dp_unmatched_counts",
            [len(matching.unmatched_reference), len(matching.unmatched_candidate)],
            [1, 1],
            0.0,
        )
    )

    shift = 0.7
    tau = 2.0
    distance = van_rossum_distance([0.0], [shift], tau)
    checks.append(
        _check(
            "van_rossum_single_spike",
            [distance],
            [sqrt(1.0 - exp(-shift / tau))],
            2e-15,
        )
    )

    references = np.arange(0.0, 60.0, 10.0)
    phase = phase_locking_to_reference(references, references[:-1] + 2.5)
    checks.append(_check("phase_locking_magnitude", [phase.magnitude], [1.0], 2e-15))
    checks.append(_check("phase_locking_lag", [phase.mean_lag_fraction], [0.25], 2e-15))

    labels = burst_labels([0.0, 0.5, 1.0, 4.0, 4.4, 4.8, 8.0], 0.5)
    checks.append(_check("burst_labels", labels, [0, 0, 0, 1, 1, 1, -1], 0.0))

    translated_distance = van_rossum_distance(
        np.asarray([0.0, 5.0, 11.0]) + 123.0,
        np.asarray([0.4, 5.2, 10.8]) + 123.0,
        1.5,
    )
    original_distance = van_rossum_distance([0.0, 5.0, 11.0], [0.4, 5.2, 10.8], 1.5)
    checks.append(
        _check(
            "time_translation_invariance",
            [translated_distance],
            [original_distance],
            1e-14,
        )
    )

    refined_times = np.arange(-2.0, 2.0001, 0.05)
    refined_values = np.asarray([linear_signal(time) for time in refined_times])
    refined_crossing = detect_upward_crossings(
        refined_times,
        refined_values,
        0.0,
        localization="linear",
    )
    coarse_crossing = detect_upward_crossings(
        sample_times,
        linear_values,
        0.0,
        localization="linear",
    )
    checks.append(
        _check(
            "linear_sampling_refinement",
            refined_crossing.times,
            coarse_crossing.times,
            2e-15,
        )
    )

    # Frozen analytic pulse-family equations from config commit 93ff011.
    onset = 8.0
    rise = 2.0
    baseline = -60.0
    amplitude = 100.0
    pulse_times = np.arange(0.0, 14.0001, 0.002)

    def frozen_pulse(time: float) -> float:
        peak_time = onset + rise
        if onset <= time <= peak_time:
            return baseline + amplitude * sin(pi * (time - onset) / (2.0 * rise)) ** 2
        if peak_time < time <= peak_time + 2.0:
            return baseline + amplitude * np.cos(pi * (time - peak_time) / 4.0) ** 2
        return baseline

    pulse_values = np.asarray([frozen_pulse(time) for time in pulse_times])
    for threshold in (-20.0, 0.0, 20.0):
        exact_crossing = onset + (2.0 * rise / pi) * asin(sqrt((threshold - baseline) / amplitude))
        detected = detect_upward_crossings(
            pulse_times,
            pulse_values,
            threshold,
            localization="bisection",
            signal=frozen_pulse,
        )
        checks.append(
            _check(
                f"frozen_pulse_root_{threshold:g}",
                detected.times,
                [exact_crossing],
                2e-12,
            )
        )

    phase_grid = np.arange(16, dtype=np.float64) / 16.0
    alpha_mid = (2.0 / pi) * asin(sqrt(0.6))
    rise_change = 0.8 * np.sin(2.0 * pi * phase_grid)
    middle_shifts = 0.2 - (1.0 - alpha_mid) * rise_change
    peak_class = classify_prc(np.full(16, 0.2), 1e-12)
    middle_class = classify_prc(middle_shifts, 1e-12)
    checks.append(
        {
            "name": "frozen_shape_only_prc_classes",
            "passed": peak_class == "type_i" and middle_class == "type_ii",
            "max_abs_error": 0.0,
            "tolerance": 0.0,
            "measured": [peak_class, middle_class],
            "expected": ["type_i", "type_ii"],
        }
    )

    elapsed = perf_counter() - start
    passed = all(check["passed"] for check in checks)
    return {
        "schema_version": 1,
        "implementation": "clean_room_independent_numpy_scalar",
        "status": "pass" if passed else "fail",
        "summary": {
            "passed": sum(check["passed"] for check in checks),
            "failed": sum(not check["passed"] for check in checks),
            "total": len(checks),
        },
        "runtime_seconds": elapsed,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
        "controls": checks,
        "constants": {"two_pi": 2.0 * pi},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="optional JSON output path")
    parser.add_argument("--pretty", action="store_true", help="indent JSON output")
    arguments = parser.parse_args(argv)
    result = run_controls()
    rendered = json.dumps(
        result,
        indent=2 if arguments.pretty else None,
        sort_keys=True,
        allow_nan=False,
    )
    if arguments.output is not None:
        arguments.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0 if result["status"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main())
