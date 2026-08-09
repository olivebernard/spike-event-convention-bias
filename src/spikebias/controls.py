"""Frozen piecewise-sine analytic signals with exact event truth."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .trajectory import FloatArray, Trajectory


@dataclass(frozen=True)
class AnalyticControl:
    name: str
    trajectory: Trajectory
    peak_times: FloatArray
    description: str


def pulse_waveform(
    t: FloatArray,
    onset: float,
    *,
    amplitude: float = 100.0,
    baseline: float = 0.0,
    rise: float = 2.0,
    fall: float = 2.0,
) -> FloatArray:
    """Piecewise sin² rise/cos² fall from the frozen control specification."""

    if rise <= 0 or fall <= 0:
        raise ValueError("pulse rise and fall must be positive")
    peak = onset + rise
    values = np.full_like(t, baseline)
    rising = (t >= onset) & (t <= peak)
    falling = (t > peak) & (t <= peak + fall)
    values[rising] += amplitude * np.sin(np.pi * (t[rising] - onset) / (2 * rise)) ** 2
    values[falling] += amplitude * np.cos(np.pi * (t[falling] - peak) / (2 * fall)) ** 2
    return values


def exact_upcrossing(
    onset: float,
    rise: float,
    threshold: float,
    *,
    baseline: float = -60.0,
    amplitude: float = 100.0,
) -> float:
    fraction = (threshold - baseline) / amplitude
    if not 0.0 < fraction < 1.0:
        raise ValueError("threshold must lie strictly within the pulse range")
    return onset + (2.0 * rise / np.pi) * np.arcsin(np.sqrt(fraction))


def _pulse_train(
    t: FloatArray,
    pulses: list[tuple[float, float, float]],
    *,
    baseline: float = -60.0,
    amplitude: float = 100.0,
) -> FloatArray:
    values = np.full_like(t, baseline)
    for onset, rise, fall in pulses:
        values += pulse_waveform(
            t, onset, amplitude=amplitude, baseline=0.0, rise=rise, fall=fall
        )
    return values


def analytic_controls(dt: float = 0.002) -> dict[str, AnalyticControl]:
    """Return transverse, asymmetric, grazing, doublet, and shape-only controls."""

    if dt <= 0:
        raise ValueError("dt must be positive")
    transverse_pulses = [(8.0, 2.0, 2.0), (28.0, 2.0, 2.0), (48.0, 2.0, 2.0)]
    asymmetric_pulses = [(8.5, 1.5, 5.0), (28.5, 1.5, 5.0), (48.5, 1.5, 5.0)]
    doublet_pulses = [(28.0, 0.2, 0.2), (28.75, 0.2, 0.2)]

    def grid(duration: float) -> FloatArray:
        return np.arange(0.0, duration + dt / 2, dt, dtype=np.float64)

    def build(
        name: str, t: FloatArray, v: FloatArray, peaks: FloatArray, description: str
    ) -> AnalyticControl:
        trajectory = Trajectory(
            t,
            v,
            model="analytic",
            regime=name,
            annotations={
                "truth_peak_times": peaks.tolist(),
                "reference_isi": 20.0,
                "analytic_truth": True,
            },
        )
        return AnalyticControl(name, trajectory, peaks, description)

    t60 = grid(60.0)
    controls = {
        "transverse": build(
            "transverse",
            t60,
            _pulse_train(t60, transverse_pulses),
            np.asarray([10.0, 30.0, 50.0]),
            "Symmetric transverse crossings with exact peak times.",
        ),
        "asymmetric": build(
            "asymmetric",
            t60,
            _pulse_train(t60, asymmetric_pulses),
            np.asarray([10.0, 30.0, 50.0]),
            "Equal-height pulses with fast rise and slow decay.",
        ),
        "grazing": build(
            "grazing",
            t60,
            _pulse_train(t60, [(28.0, 2.0, 2.0)], amplitude=60.0),
            np.asarray([30.0]),
            "Pulses tangent to the middle voltage threshold.",
        ),
        "close_doublet": build(
            "close_doublet",
            t60,
            _pulse_train(t60, doublet_pulses),
            np.asarray([28.2, 28.95]),
            "Resolved peaks separated by less than the primary merge window.",
        ),
    }
    return controls


def shape_only_prc_control(phase_count: int = 16) -> dict[str, FloatArray | float | str]:
    """Exact fixed-perturbed-peak PRC reversal positive control."""

    if phase_count < 4:
        raise ValueError("phase_count must be at least four")
    phases = np.arange(phase_count, dtype=np.float64) / float(phase_count)
    rise_change = 0.8 * np.sin(2.0 * np.pi * phases)
    true_peak_shift = np.full(phase_count, 0.2, dtype=np.float64)
    alpha_mid = (2.0 / np.pi) * np.arcsin(np.sqrt(0.6))
    middle_shift = true_peak_shift - (1.0 - alpha_mid) * rise_change
    return {
        "phase": phases,
        "peak_shift": true_peak_shift,
        "middle_threshold_shift": middle_shift,
        "alpha_mid": float(alpha_mid),
        "period": 20.0,
        "phase_reference": "unperturbed_dense_middle_threshold_period",
        "construction": "exact analytic threshold fraction on a common unperturbed phase grid",
    }


def synthetic_pair_event_times() -> dict[str, tuple[FloatArray, FloatArray]]:
    """Exact peak- and mid-threshold trains for the frozen synchrony reversal."""

    peak_a = 2.0 + np.arange(20, dtype=np.float64) * 20.0
    alpha_mid = (2.0 / np.pi) * np.arcsin(np.sqrt(0.6))
    conditions: dict[str, tuple[FloatArray, FloatArray]] = {}
    # condition A: equal shapes, B peak lags by 0.25 ms.
    conditions["peak_condition_a"] = (peak_a, peak_a + 0.25)
    conditions["mid_condition_a"] = (
        peak_a - (1.0 - alpha_mid) * 2.0,
        peak_a + 0.25 - (1.0 - alpha_mid) * 2.0,
    )
    # condition B: aligned peaks, B rises in 3 rather than 2 ms.
    conditions["peak_condition_b"] = (peak_a, peak_a.copy())
    conditions["mid_condition_b"] = (
        peak_a - (1.0 - alpha_mid) * 2.0,
        peak_a - (1.0 - alpha_mid) * 3.0,
    )
    return conditions
