"""Output-grid point sampling and the frozen anti-alias stratum."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, sosfilt, sosfiltfilt

from .trajectory import Trajectory

ANTIALIAS_SETTLING_TOLERANCE = 1e-3


@dataclass(frozen=True)
class SampledTrace:
    trajectory: Trajectory
    mode: str
    target_dt: float
    guard_interval: float
    parent_checksum: str
    grid_phase_fraction: float = 0.0


def _settling_samples(
    sos: np.ndarray,
    normalized_cutoff: float,
    *,
    tolerance: float = ANTIALIAS_SETTLING_TOLERANCE,
) -> int:
    """Bound the remaining causal impulse-response L1 mass."""

    if not 0.0 < tolerance < 1.0:
        raise ValueError("settling tolerance must lie between zero and one")
    horizon = max(4096, int(np.ceil(100.0 / normalized_cutoff)))
    impulse = np.zeros(horizon, dtype=float)
    impulse[0] = 1.0
    response = sosfilt(sos, impulse)
    magnitude = np.abs(response)
    total = float(np.sum(magnitude))
    tail = np.cumsum(magnitude[::-1])[::-1]
    settled = np.flatnonzero(tail <= tolerance * total)
    if len(settled) == 0:
        raise ValueError("anti-alias filter did not settle within the diagnostic horizon")
    return int(settled[0])


def sample_trajectory(
    reference: Trajectory,
    target_dt: float,
    *,
    mode: str = "point",
    grid_phase_fraction: float = 0.0,
) -> SampledTrace:
    """Derive an output grid from a dense reference at a declared grid phase.

    ``grid_phase_fraction`` is the offset from the reference origin expressed as
    a fraction of ``target_dt``.  The default remains the frozen phase-zero grid
    used by the confirmatory run.  Values in ``[0, 1)`` span all distinct grid
    alignments for a fixed sampling interval.
    """

    if target_dt < reference.dt * (1.0 - 1e-9):
        raise ValueError("target_dt must not be finer than the reference spacing")
    if mode not in {"point", "antialias"}:
        raise ValueError("mode must be 'point' or 'antialias'")
    if not np.isfinite(grid_phase_fraction) or not 0.0 <= grid_phase_fraction < 1.0:
        raise ValueError("grid_phase_fraction must be finite and lie in [0, 1)")
    grid_offset = float(grid_phase_fraction * target_dt)
    available_span = float(reference.t[-1] - reference.t[0] - grid_offset)
    count = int(np.floor(available_span / target_dt + 1e-10))
    target_t = (
        reference.t[0]
        + grid_offset
        + np.arange(count + 1, dtype=float) * target_dt
    )
    guard = 0.0
    source_v = reference.v
    if mode == "antialias":
        # cutoff = 0.4 * target Nyquist; Wn is relative to dense-grid Nyquist.
        normalized_cutoff = 0.4 * reference.dt / target_dt
        if not 0.0 < normalized_cutoff < 1.0:
            raise ValueError("invalid anti-alias cutoff for these sample rates")
        sos = butter(6, normalized_cutoff, output="sos")
        source_v = sosfiltfilt(sos, reference.v)
        # Exclude both SciPy's minimum padding span and the point at which the
        # remaining causal impulse-response L1 mass is <= 0.1%. This makes the
        # edge criterion quantitative and independent of trace amplitude.
        pad_samples = 3 * (2 * len(sos) + 1)
        settling_samples = _settling_samples(sos, normalized_cutoff)
        guard_samples = max(pad_samples, settling_samples)
        guard = guard_samples * reference.dt
        valid = (target_t >= reference.t[0] + guard) & (
            target_t <= reference.t[-1] - guard
        )
        target_t = target_t[valid]
        if len(target_t) < 3:
            raise ValueError("trace is too short after anti-alias edge guarding")
    sampled_v = np.interp(target_t, reference.t, source_v)
    annotations = {
        "sample_mode": mode,
        "target_dt": target_dt,
        "guard_interval": guard,
        "antialias_filter_order": 6 if mode == "antialias" else None,
        "antialias_cutoff_target_nyquist_fraction": (
            0.4 if mode == "antialias" else None
        ),
        "antialias_settling_l1_fraction": (
            ANTIALIAS_SETTLING_TOLERANCE if mode == "antialias" else None
        ),
        "parent_checksum": reference.checksum,
    }
    # Preserve phase-zero trajectory checksums and archived confirmatory
    # provenance.  Shift metadata is present only for the post-confirmatory
    # phase audit, where it is scientifically operative.
    if grid_phase_fraction != 0.0:
        annotations["grid_phase_fraction"] = float(grid_phase_fraction)
        annotations["grid_origin_offset"] = grid_offset
    trajectory = Trajectory(
        target_t,
        sampled_v,
        model=reference.model,
        regime=reference.regime,
        time_unit=reference.time_unit,
        voltage_unit=reference.voltage_unit,
        annotations=annotations,
    )
    return SampledTrace(
        trajectory,
        mode,
        target_dt,
        guard,
        reference.checksum,
        float(grid_phase_fraction),
    )

