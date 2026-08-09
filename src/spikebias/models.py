"""Direct implementations of the four frozen published neuron models."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.integrate import solve_ivp

from .trajectory import FloatArray, Trajectory


@dataclass(frozen=True)
class SolverSettings:
    output_dt: float
    rtol: float = 1e-10
    max_step: float = 0.02


def _uniform_grid(start: float, stop: float, dt: float) -> FloatArray:
    if stop <= start or dt <= 0:
        raise ValueError("duration and output spacing must be positive")
    count = int(np.floor((stop - start) / dt + 1e-10))
    return start + np.arange(count + 1, dtype=np.float64) * dt


def _solve_continuous(
    rhs: Callable[[float, FloatArray], FloatArray],
    y0: list[float],
    duration: float,
    settings: SolverSettings,
    *,
    model: str,
    regime: str,
    state_names: tuple[str, ...],
    time_unit: str = "ms",
    voltage_unit: str = "mV",
    annotations: dict[str, Any] | None = None,
) -> Trajectory:
    t = _uniform_grid(0.0, duration, settings.output_dt)
    scales = np.maximum(np.abs(np.asarray(y0, dtype=float)), 1.0)
    solution = solve_ivp(
        rhs,
        (0.0, float(t[-1])),
        y0,
        method="DOP853",
        dense_output=True,
        rtol=settings.rtol,
        atol=1e-12 * scales,
        max_step=settings.max_step,
    )
    if not solution.success or solution.sol is None:
        raise RuntimeError(f"{model} integration failed: {solution.message}")
    state_matrix = solution.sol(t)
    return Trajectory(
        t,
        state_matrix[0],
        model=model,
        regime=regime,
        time_unit=time_unit,
        voltage_unit=voltage_unit,
        state={
            name: state_matrix[index]
            for index, name in enumerate(state_names)
            if index != 0
        },
        annotations=annotations or {},
    )


def _ratio_limit(x: float, scale: float) -> float:
    """Return x/(1-exp(-x/scale)) with its removable singularity handled."""

    z = x / scale
    if abs(z) < 1e-7:
        return scale * (1.0 + z / 2.0 + z * z / 12.0)
    return x / -np.expm1(-z)


def simulate_hodgkin_huxley(
    input_current: float,
    duration: float,
    settings: SolverSettings | None = None,
    *,
    regime: str = "custom",
) -> Trajectory:
    """Hodgkin-Huxley 1952 membrane equations (DOI 10.1113/jphysiol.1952.sp004764)."""

    settings = settings or SolverSettings(output_dt=0.002)

    def rates(v: float) -> tuple[float, float, float, float, float, float]:
        alpha_m = 0.1 * _ratio_limit(v + 40.0, 10.0)
        beta_m = 4.0 * np.exp(-(v + 65.0) / 18.0)
        alpha_h = 0.07 * np.exp(-(v + 65.0) / 20.0)
        beta_h = 1.0 / (1.0 + np.exp(-(v + 35.0) / 10.0))
        alpha_n = 0.01 * _ratio_limit(v + 55.0, 10.0)
        beta_n = 0.125 * np.exp(-(v + 65.0) / 80.0)
        return alpha_m, beta_m, alpha_h, beta_h, alpha_n, beta_n

    def rhs(_t: float, y: FloatArray) -> FloatArray:
        v, m, h, n = y
        am, bm, ah, bh, an, bn = rates(float(v))
        ionic = (
            120.0 * m**3 * h * (v - 50.0)
            + 36.0 * n**4 * (v + 77.0)
            + 0.3 * (v + 54.4)
        )
        return np.array(
            [input_current - ionic, am * (1.0 - m) - bm * m,
             ah * (1.0 - h) - bh * h, an * (1.0 - n) - bn * n],
            dtype=np.float64,
        )

    am, bm, ah, bh, an, bn = rates(-65.0)
    y0 = [-65.0, am / (am + bm), ah / (ah + bh), an / (an + bn)]
    return _solve_continuous(
        rhs,
        y0,
        duration,
        settings,
        model="hodgkin_huxley",
        regime=regime,
        state_names=("v", "m", "h", "n"),
        annotations={
            "input_current": input_current,
            "source_doi": "10.1113/jphysiol.1952.sp004764",
        },
    )


def simulate_morris_lecar(
    input_current: float,
    duration: float,
    settings: SolverSettings | None = None,
    *,
    capacitance: float = 20.0,
    g_ca: float = 4.4,
    g_k: float = 8.0,
    g_l: float = 2.0,
    v_ca: float = 120.0,
    v_k: float = -84.0,
    v_l: float = -60.0,
    v1: float = -1.2,
    v2: float = 18.0,
    v3: float = 2.0,
    v4: float = 30.0,
    phi: float = 0.04,
    regime: str = "custom",
    legacy_parameter_source_doi: str | None = None,
) -> Trajectory:
    """Morris-Lecar equations with the declared frozen parameter tuple.

    ``legacy_parameter_source_doi`` exists solely to reproduce metadata-sensitive
    checksums from the immutable 2026-07-29 run. New simulations omit it and
    record the corrected tuple provenance.
    """

    settings = settings or SolverSettings(output_dt=0.002)
    if min(capacitance, g_ca, g_k, g_l, v2, v4, phi) <= 0.0:
        raise ValueError("Morris-Lecar scales and conductances must be positive")

    def rhs(_t: float, y: FloatArray) -> FloatArray:
        v, w = y
        m_inf = 0.5 * (1.0 + np.tanh((v - v1) / v2))
        w_inf = 0.5 * (1.0 + np.tanh((v - v3) / v4))
        tau_w = 1.0 / np.cosh((v - v3) / (2.0 * v4))
        dv = (
            input_current
            - g_ca * m_inf * (v - v_ca)
            - g_k * w * (v - v_k)
            - g_l * (v - v_l)
        ) / capacitance
        return np.array([dv, phi * (w_inf - w) / tau_w], dtype=np.float64)

    v0 = -60.0
    w0 = 0.5 * (1.0 + np.tanh((v0 - v3) / v4))
    annotations: dict[str, Any] = {
        "input_current": input_current,
        "source_doi": "10.1016/S0006-3495(81)84782-0",
        "parameters": {
            "capacitance": capacitance,
            "g_ca": g_ca,
            "g_k": g_k,
            "g_l": g_l,
            "v_ca": v_ca,
            "v_k": v_k,
            "v_l": v_l,
            "v1": v1,
            "v2": v2,
            "v3": v3,
            "v4": v4,
            "phi": phi,
        },
    }
    if legacy_parameter_source_doi is None:
        annotations.update(
            {
                "parameter_tuple_status": "frozen_author_specified",
                "parameter_tuple_documentation_doi": "10.1007/s00285-017-1101-1",
                "parameter_tuple_origin_claimed": False,
            }
        )
    else:
        annotations["parameter_source_doi"] = legacy_parameter_source_doi
    return _solve_continuous(
        rhs,
        [v0, w0],
        duration,
        settings,
        model="morris_lecar",
        regime=regime,
        state_names=("v", "w"),
        annotations=annotations,
    )


def simulate_hindmarsh_rose(
    input_current: float,
    duration: float,
    settings: SolverSettings | None = None,
    *,
    a: float = 1.0,
    b: float = 3.0,
    c: float = 1.0,
    d: float = 5.0,
    r: float = 0.006,
    s: float = 4.0,
    x_rest: float = -1.6,
    regime: str = "custom",
) -> Trajectory:
    """Hindmarsh-Rose 1984 equations (DOI 10.1098/rspb.1984.0024)."""

    settings = settings or SolverSettings(output_dt=0.005, max_step=0.05)

    def rhs(_t: float, y: FloatArray) -> FloatArray:
        x, y_fast, z = y
        return np.array(
            [
                y_fast - a * x**3 + b * x**2 - z + input_current,
                c - d * x**2 - y_fast,
                r * (s * (x - x_rest) - z),
            ],
            dtype=np.float64,
        )

    return _solve_continuous(
        rhs,
        [-1.6, -10.0, 0.0],
        duration,
        settings,
        model="hindmarsh_rose",
        regime=regime,
        state_names=("x", "y", "z"),
        time_unit="model_time",
        voltage_unit="model_voltage",
        annotations={"input_current": input_current, "source_doi": "10.1098/rspb.1984.0024"},
    )


def simulate_izhikevich(
    input_current: float,
    duration: float,
    settings: SolverSettings | None = None,
    *,
    a: float = 0.02,
    b: float = 0.2,
    c: float = -65.0,
    d: float = 8.0,
    regime: str = "regular_spiking",
) -> Trajectory:
    """Piecewise Izhikevich 2003 RS equations (DOI 10.1109/TNN.2003.820440)."""

    settings = settings or SolverSettings(output_dt=0.002, max_step=0.02)
    grid = _uniform_grid(0.0, duration, settings.output_dt)
    voltage = np.empty_like(grid)
    recovery = np.empty_like(grid)
    assigned = np.zeros(len(grid), dtype=bool)
    reset_times: list[float] = []
    current_t = 0.0
    current_y = np.array([-65.0, b * -65.0], dtype=np.float64)

    def rhs(_t: float, y: FloatArray) -> FloatArray:
        v, u = y
        return np.array(
            [0.04 * v**2 + 5.0 * v + 140.0 - u + input_current, a * (b * v - u)],
            dtype=np.float64,
        )

    def spike_event(_t: float, y: FloatArray) -> float:
        return float(y[0] - 30.0)

    spike_event.direction = 1.0  # type: ignore[attr-defined]
    spike_event.terminal = True  # type: ignore[attr-defined]

    while current_t < duration - 1e-12:
        solution = solve_ivp(
            rhs,
            (current_t, duration),
            current_y,
            method="DOP853",
            dense_output=True,
            events=spike_event,
            rtol=settings.rtol,
            atol=np.array([1e-10, 1e-11]),
            max_step=settings.max_step,
        )
        if not solution.success or solution.sol is None:
            raise RuntimeError(f"izhikevich integration failed: {solution.message}")
        end_t = float(solution.t[-1])
        selection = (grid >= current_t - 1e-12) & (grid <= end_t + 1e-12) & ~assigned
        if np.any(selection):
            values = solution.sol(grid[selection])
            voltage[selection], recovery[selection] = values
            assigned[selection] = True
        if not solution.t_events[0].size:
            break
        event_t = float(solution.t_events[0][0])
        event_y = solution.y_events[0][0]
        reset_times.append(event_t)
        current_t = float(np.nextafter(event_t, duration))
        current_y = np.array([c, event_y[1] + d], dtype=np.float64)

    if not np.all(assigned):
        raise RuntimeError("izhikevich solver did not cover the requested uniform grid")
    return Trajectory(
        grid,
        voltage,
        model="izhikevich",
        regime=regime,
        state={"u": recovery},
        annotations={
            "input_current": input_current,
            "reset_times": reset_times,
            "reset_annotation_only": True,
            "source_doi": "10.1109/TNN.2003.820440",
        },
    )
