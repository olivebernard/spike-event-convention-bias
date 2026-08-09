"""Tests for the independent RK4 model-reference calculations.

These are numerical sanity tests, not acceptance of a scientific claim or a
substitute for the frozen DOP853/dense-output reference procedure.
"""

from __future__ import annotations

import numpy as np
import pytest

from validation.reference_models import (
    hh_rest_state,
    hindmarsh_rose_equilibrium,
    hindmarsh_rose_rhs,
    hodgkin_huxley_rhs,
    izhikevich_rhs,
    ml_rest_state,
    morris_lecar_rhs,
    rk4_step,
    simulate_hindmarsh_rose,
    simulate_hodgkin_huxley,
    simulate_izhikevich,
    simulate_morris_lecar,
)


def _last_state_error(candidate, reference) -> float:
    return float(np.linalg.norm(candidate.state[-1] - reference.state[-1], ord=np.inf))


def test_equilibrium_and_limiting_sanity() -> None:
    """Gate variables and the constructed HR fixed point satisfy their RHSs."""

    hh_at_rest = hodgkin_huxley_rhs(0.0)(0.0, hh_rest_state())
    # -65 mV is the conventional rounded HH rest coordinate, not an exact
    # voltage equilibrium; gating derivatives must nevertheless vanish.
    assert np.allclose(hh_at_rest[1:], 0.0, atol=1e-14)
    assert abs(hh_at_rest[0]) < 1e-3

    ml_at_gate_equilibrium = morris_lecar_rhs(0.0)(0.0, ml_rest_state())
    assert np.isfinite(ml_at_gate_equilibrium).all()
    assert abs(ml_at_gate_equilibrium[1]) < 1e-14

    hr_equilibrium = hindmarsh_rose_equilibrium()
    assert np.allclose(hindmarsh_rose_rhs()(0.0, hr_equilibrium), 0.0, atol=1e-11)

    # Classical RK4 is exact for this constant-derivative limiting case.
    def linear_rhs(_time, _state) -> np.ndarray:
        return np.array([2.5])

    assert np.allclose(rk4_step(linear_rhs, 0.0, [1.0], 0.4), [2.0])


@pytest.mark.parametrize(
    ("runner", "kwargs"),
    [
        (simulate_hodgkin_huxley, {"duration": 50.0, "step": 0.02, "input_current": 10.0}),
        (simulate_morris_lecar, {"duration": 100.0, "step": 0.05, "input_current": 90.0}),
        (simulate_izhikevich, {"duration": 100.0, "step": 0.05, "input_current": 10.0}),
        (simulate_hindmarsh_rose, {"duration": 200.0, "step": 0.05, "input_current": 3.25}),
    ],
)
def test_all_reference_models_are_finite_and_deterministic(runner, kwargs) -> None:
    """A fixed configuration has finite, bitwise-repeatable reference output."""

    first = runner(**kwargs)
    second = runner(**kwargs)
    assert np.isfinite(first.time).all()
    assert np.isfinite(first.state).all()
    assert np.array_equal(first.time, second.time)
    assert np.array_equal(first.state, second.state)
    assert np.array_equal(first.reset_times, second.reset_times)


def test_izhikevich_reset_is_explicit_and_uses_the_published_map() -> None:
    """The reset time is labelled and its post-reset state is integrated onward."""

    trace = simulate_izhikevich(
        duration=0.1,
        step=0.1,
        initial_state=[30.0, -13.0],
        input_current=10.0,
    )
    expected = rk4_step(izhikevich_rhs(), 0.0, [-65.0, -5.0], 0.1)
    assert np.array_equal(trace.reset_times, np.array([0.0]))
    assert np.allclose(trace.state[-1], expected, rtol=0.0, atol=1e-12)
    # Output samples are post-reset values, so a reset annotation cannot be
    # silently treated as an ordinary sampled voltage crossing.
    assert np.all(trace.voltage[1:] < 30.0)


@pytest.mark.parametrize(
    ("runner", "kwargs", "coarse_step"),
    [
        (simulate_hodgkin_huxley, {"duration": 40.0, "input_current": 10.0}, 0.08),
        (simulate_morris_lecar, {"duration": 100.0, "input_current": 90.0}, 0.20),
        (simulate_izhikevich, {"duration": 100.0, "input_current": 10.0}, 0.20),
        (simulate_hindmarsh_rose, {"duration": 200.0, "input_current": 3.25}, 0.20),
    ],
)
def test_step_halving_moves_toward_a_fine_reference(runner, kwargs, coarse_step) -> None:
    """One halving reduces final-state error; no asymptotic order is claimed."""

    coarse = runner(step=coarse_step, **kwargs)
    fine = runner(step=coarse_step / 2.0, **kwargs)
    reference = runner(step=coarse_step / 16.0, **kwargs)
    coarse_error = _last_state_error(coarse, reference)
    fine_error = _last_state_error(fine, reference)
    assert fine_error < coarse_error / 2.0
    if coarse.reset_times.size:
        assert coarse.reset_times.size == fine.reset_times.size == reference.reset_times.size
        assert abs(fine.reset_times[-1] - reference.reset_times[-1]) < abs(
            coarse.reset_times[-1] - reference.reset_times[-1]
        )


def test_frozen_regime_outputs_are_plausible_without_exact_rate_claims() -> None:
    """Each frozen input produces the qualitative activity its stratum needs."""

    hh = simulate_hodgkin_huxley(duration=200.0, step=0.02, input_current=10.0)
    ml = simulate_morris_lecar(duration=400.0, step=0.05, input_current=90.0)
    izh = simulate_izhikevich(duration=200.0, step=0.05, input_current=10.0)
    hr = simulate_hindmarsh_rose(duration=1000.0, step=0.05, input_current=3.25)

    # Broad amplitude and event-count checks intentionally avoid asserting a
    # canonical firing rate, bifurcation, or biological interpretation.
    assert hh.voltage.min() < -60.0 and hh.voltage.max() > 20.0
    assert ml.voltage.min() < -50.0 and ml.voltage.max() > 20.0
    assert izh.reset_times.size >= 3
    assert np.all(np.diff(izh.reset_times) > 0.0)
    assert np.ptp(hr.voltage[hr.voltage.size // 2 :]) > 2.0
