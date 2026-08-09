"""Independent fixed-step reference integrations for the four protocol models.

This module is intentionally isolated from :mod:`spikebias`.  It is a small
validation oracle, not a production simulator or an event detector.  All
continuous models use classical fixed-step fourth-order Runge--Kutta (RK4).
The Izhikevich model additionally locates its discontinuous reset inside a
step, records that time, applies the published reset map, and integrates the
remaining fraction of the step.

Times are milliseconds for Hodgkin--Huxley, Morris--Lecar and Izhikevich; the
Hindmarsh--Rose time coordinate is dimensionless/model time.  State-vector
ordering is documented beside each public simulator.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

Array = np.ndarray
Rhs = Callable[[float, Array], Array]


@dataclass(frozen=True)
class ReferenceTrace:
    """A uniformly sampled reference trajectory and any discontinuity times."""

    time: Array
    state: Array
    reset_times: Array

    @property
    def voltage(self) -> Array:
        """The first state component, the protocol's voltage-like coordinate."""

        return self.state[:, 0]


HH_PARAMETERS: Mapping[str, float] = {
    "capacitance": 1.0,
    "g_na": 120.0,
    "g_k": 36.0,
    "g_l": 0.3,
    "e_na": 50.0,
    "e_k": -77.0,
    "e_l": -54.4,
}

ML_PARAMETERS: Mapping[str, float] = {
    "capacitance": 20.0,
    "g_ca": 4.4,
    "g_k": 8.0,
    "g_l": 2.0,
    "v_ca": 120.0,
    "v_k": -84.0,
    "v_l": -60.0,
    "v_1": -1.2,
    "v_2": 18.0,
    "v_3": 2.0,
    "v_4": 30.0,
    "phi": 0.04,
}


def rk4_step(rhs: Rhs, time: float, state: Sequence[float], step: float) -> Array:
    """Advance one state with the classical explicit fourth-order RK method."""

    y = np.asarray(state, dtype=float)
    k1 = np.asarray(rhs(time, y), dtype=float)
    k2 = np.asarray(rhs(time + step / 2.0, y + step * k1 / 2.0), dtype=float)
    k3 = np.asarray(rhs(time + step / 2.0, y + step * k2 / 2.0), dtype=float)
    k4 = np.asarray(rhs(time + step, y + step * k3), dtype=float)
    return y + step * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0


def _time_grid(duration: float, step: float) -> Array:
    if duration <= 0.0 or step <= 0.0:
        raise ValueError("duration and step must be positive")
    n_steps = round(duration / step)
    if not np.isclose(n_steps * step, duration, rtol=0.0, atol=1e-12):
        raise ValueError("duration must be an integer multiple of step")
    return np.linspace(0.0, duration, n_steps + 1, dtype=float)


def _integrate_continuous(
    rhs: Rhs, initial_state: Sequence[float], duration: float, step: float
) -> ReferenceTrace:
    time = _time_grid(duration, step)
    state = np.empty((time.size, len(initial_state)), dtype=float)
    state[0] = initial_state
    for index in range(time.size - 1):
        state[index + 1] = rk4_step(rhs, time[index], state[index], step)
    return ReferenceTrace(time=time, state=state, reset_times=np.empty(0, dtype=float))


def _vtrap(x: float, scale: float) -> float:
    """Return x / (1 - exp(-x / scale)) without cancellation near zero."""

    scaled = x / scale
    if abs(scaled) < 1e-7:
        return scale * (1.0 + scaled / 2.0 + scaled * scaled / 12.0)
    return x / (-np.expm1(-scaled))


def _hh_rates(voltage: float) -> tuple[float, float, float, float, float, float]:
    """Hodgkin--Huxley alpha/beta rates in inverse milliseconds."""

    alpha_m = 0.1 * _vtrap(voltage + 40.0, 10.0)
    beta_m = 4.0 * np.exp(-(voltage + 65.0) / 18.0)
    alpha_h = 0.07 * np.exp(-(voltage + 65.0) / 20.0)
    beta_h = 1.0 / (1.0 + np.exp(-(voltage + 35.0) / 10.0))
    alpha_n = 0.01 * _vtrap(voltage + 55.0, 10.0)
    beta_n = 0.125 * np.exp(-(voltage + 65.0) / 80.0)
    return alpha_m, beta_m, alpha_h, beta_h, alpha_n, beta_n


def hodgkin_huxley_rhs(input_current: float = 10.0) -> Rhs:
    """Return the classic squid-axon HH ODE in absolute mV coordinates.

    State ordering is ``(V, m, h, n)``.  Current is microampere/cm^2.
    """

    p = HH_PARAMETERS

    def rhs(_time: float, state: Array) -> Array:
        voltage, m, h, n = state
        alpha_m, beta_m, alpha_h, beta_h, alpha_n, beta_n = _hh_rates(voltage)
        sodium = p["g_na"] * m**3 * h * (voltage - p["e_na"])
        potassium = p["g_k"] * n**4 * (voltage - p["e_k"])
        leak = p["g_l"] * (voltage - p["e_l"])
        return np.array(
            [
                (input_current - sodium - potassium - leak) / p["capacitance"],
                alpha_m * (1.0 - m) - beta_m * m,
                alpha_h * (1.0 - h) - beta_h * h,
                alpha_n * (1.0 - n) - beta_n * n,
            ]
        )

    return rhs


def hh_rest_state(voltage: float = -65.0) -> Array:
    """Return gating variables at their voltage-clamped steady state."""

    alpha_m, beta_m, alpha_h, beta_h, alpha_n, beta_n = _hh_rates(voltage)
    return np.array(
        [
            voltage,
            alpha_m / (alpha_m + beta_m),
            alpha_h / (alpha_h + beta_h),
            alpha_n / (alpha_n + beta_n),
        ]
    )


def simulate_hodgkin_huxley(
    duration: float,
    step: float,
    input_current: float = 10.0,
    initial_state: Sequence[float] | None = None,
) -> ReferenceTrace:
    """Integrate Hodgkin--Huxley with fixed-step RK4."""

    return _integrate_continuous(
        hodgkin_huxley_rhs(input_current),
        hh_rest_state() if initial_state is None else initial_state,
        duration,
        step,
    )


def _ml_steady_state(voltage: float) -> tuple[float, float, float]:
    p = ML_PARAMETERS
    m_inf = 0.5 * (1.0 + np.tanh((voltage - p["v_1"]) / p["v_2"]))
    w_inf = 0.5 * (1.0 + np.tanh((voltage - p["v_3"]) / p["v_4"]))
    tau_w = 1.0 / np.cosh((voltage - p["v_3"]) / (2.0 * p["v_4"]))
    return m_inf, w_inf, tau_w


def morris_lecar_rhs(input_current: float = 90.0) -> Rhs:
    """Return the two-variable Morris--Lecar ODE (state ``(V, w)``)."""

    p = ML_PARAMETERS

    def rhs(_time: float, state: Array) -> Array:
        voltage, w = state
        m_inf, w_inf, tau_w = _ml_steady_state(voltage)
        calcium = p["g_ca"] * m_inf * (voltage - p["v_ca"])
        potassium = p["g_k"] * w * (voltage - p["v_k"])
        leak = p["g_l"] * (voltage - p["v_l"])
        return np.array(
            [
                (input_current - calcium - potassium - leak) / p["capacitance"],
                p["phi"] * (w_inf - w) / tau_w,
            ]
        )

    return rhs


def ml_rest_state(voltage: float = -60.0) -> Array:
    """A conventional quiescent initial state for the Morris--Lecar system."""

    return np.array([voltage, _ml_steady_state(voltage)[1]])


def simulate_morris_lecar(
    duration: float,
    step: float,
    input_current: float = 90.0,
    initial_state: Sequence[float] | None = None,
) -> ReferenceTrace:
    """Integrate the frozen Morris--Lecar parameter tuple with RK4."""

    return _integrate_continuous(
        morris_lecar_rhs(input_current),
        ml_rest_state() if initial_state is None else initial_state,
        duration,
        step,
    )


def izhikevich_rhs(a: float = 0.02, b: float = 0.2, input_current: float = 10.0) -> Rhs:
    """Return the Izhikevich subthreshold ODE (state ``(v, u)``)."""

    def rhs(_time: float, state: Array) -> Array:
        voltage, recovery = state
        voltage_derivative = (
            0.04 * voltage * voltage + 5.0 * voltage + 140.0 - recovery + input_current
        )
        recovery_derivative = a * (b * voltage - recovery)
        return np.array([voltage_derivative, recovery_derivative])

    return rhs


def simulate_izhikevich(
    duration: float,
    step: float,
    *,
    a: float = 0.02,
    b: float = 0.2,
    c: float = -65.0,
    d: float = 8.0,
    input_current: float = 10.0,
    spike_peak: float = 30.0,
    initial_state: Sequence[float] | None = None,
) -> ReferenceTrace:
    """Integrate Izhikevich RS dynamics and locate/reset each threshold event.

    A reset is *not* encoded as an ordinary voltage event: its time is retained
    in ``reset_times`` and the stored state is the post-reset state on the
    regular output grid.  Bisection uses RK4 substeps solely to locate the
    discontinuity; it does not change the fixed output step.
    """

    time = _time_grid(duration, step)
    rhs = izhikevich_rhs(a=a, b=b, input_current=input_current)
    state = np.empty((time.size, 2), dtype=float)
    state[0] = np.array([c, b * c], dtype=float) if initial_state is None else initial_state
    reset_times: list[float] = []
    for index in range(time.size - 1):
        current = state[index].copy()
        remaining = step
        elapsed = 0.0
        reset_count = 0
        while remaining > 1e-14:
            if current[0] >= spike_peak:
                reset_times.append(time[index] + elapsed)
                current = np.array([c, current[1] + d])
                reset_count += 1
                continue
            candidate = rk4_step(rhs, time[index] + elapsed, current, remaining)
            if candidate[0] < spike_peak:
                current = candidate
                break
            lower, upper = 0.0, remaining
            for _ in range(48):
                middle = (lower + upper) / 2.0
                middle_state = rk4_step(rhs, time[index] + elapsed, current, middle)
                if middle_state[0] >= spike_peak:
                    upper = middle
                else:
                    lower = middle
            at_reset = rk4_step(rhs, time[index] + elapsed, current, upper)
            reset_times.append(time[index] + elapsed + upper)
            current = np.array([c, at_reset[1] + d])
            elapsed += upper
            remaining -= upper
            reset_count += 1
            if reset_count > 100:
                raise RuntimeError("more than 100 Izhikevich resets in one fixed step")
        state[index + 1] = current
    return ReferenceTrace(time=time, state=state, reset_times=np.asarray(reset_times, dtype=float))


def hindmarsh_rose_rhs(
    *,
    a: float = 1.0,
    b: float = 3.0,
    c: float = 1.0,
    d: float = 5.0,
    r: float = 0.006,
    s: float = 4.0,
    x_rest: float = -1.6,
    input_current: float = 3.25,
) -> Rhs:
    """Return Hindmarsh--Rose dynamics (state ``(x, y, z)``)."""

    def rhs(_time: float, state: Array) -> Array:
        x, y, z = state
        x_derivative = y - a * x**3 + b * x**2 + input_current - z
        y_derivative = c - d * x**2 - y
        z_derivative = r * (s * (x - x_rest) - z)
        return np.array([x_derivative, y_derivative, z_derivative])

    return rhs


def hindmarsh_rose_equilibrium(
    *,
    a: float = 1.0,
    b: float = 3.0,
    c: float = 1.0,
    d: float = 5.0,
    s: float = 4.0,
    x_rest: float = -1.6,
    input_current: float = 3.25,
) -> Array:
    """Return the real equilibrium nearest ``x_rest`` for the supplied parameters."""

    # Substitution y=c-d*x^2 and z=s*(x-x_rest) leaves this cubic in x.
    roots = np.roots([-a, b - d, -s, c + input_current + s * x_rest])
    real_roots = roots[np.abs(roots.imag) < 1e-10].real
    if real_roots.size == 0:
        raise RuntimeError("Hindmarsh--Rose equilibrium polynomial has no real root")
    x = float(real_roots[np.argmin(np.abs(real_roots - x_rest))])
    return np.array([x, c - d * x * x, s * (x - x_rest)])


def simulate_hindmarsh_rose(
    duration: float,
    step: float,
    *,
    input_current: float = 3.25,
    initial_state: Sequence[float] | None = None,
) -> ReferenceTrace:
    """Integrate the frozen Hindmarsh--Rose bursting stratum with RK4."""

    rhs = hindmarsh_rose_rhs(input_current=input_current)
    # This conventional off-equilibrium start enters the frozen bursting
    # regime.  Starting at the exact equilibrium would suppress the intended
    # oscillation by construction, even when that equilibrium is unstable.
    initial = np.array([-1.6, -10.0, 0.0]) if initial_state is None else initial_state
    return _integrate_continuous(rhs, initial, duration, step)
