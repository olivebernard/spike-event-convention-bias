"""Reference-trajectory refinement checks required before evidence use."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .events import detect_events
from .matching import match_events, median_isi
from .trajectory import Trajectory


@dataclass(frozen=True)
class RefinementAssessment:
    accepted: bool
    coarse_change: float
    fine_change: float
    error_limit: float
    stable_decrease: bool
    reason: str


def assess_reference_refinement(
    base: Trajectory,
    refinement_one: Trajectory,
    refinement_two: Trajectory,
    *,
    primary_metric_scale: float,
    mid_level: float | None = None,
) -> RefinementAssessment:
    """Assess two successive event-time refinements under the frozen criterion."""

    if not (
        base.model == refinement_one.model == refinement_two.model
        and base.regime == refinement_one.regime == refinement_two.regime
    ):
        raise ValueError("refinements must describe the same model/regime cell")
    kwargs = {}
    if mid_level is not None:
        kwargs["thresholds"] = {"low": mid_level, "mid": mid_level, "high": mid_level}
    event_sets = [
        detect_events(item, "vth_mid_root", **kwargs).times
        for item in (base, refinement_one, refinement_two)
    ]
    if any(len(events) < 2 for events in event_sets):
        return RefinementAssessment(
            False, float("inf"), float("inf"), 0.0, False, "insufficient_reference_events"
        )
    reference_isi = median_isi(event_sets[-1])

    def maximum_shift(left: np.ndarray, right: np.ndarray) -> float:
        result = match_events(left, right, reference_median_isi=reference_isi)
        if result.unmatched_fraction > 0 or not result.matched:
            return float("inf")
        return max(abs(row.right_time - row.left_time) for row in result.matched)

    coarse_change = maximum_shift(event_sets[0], event_sets[1])
    fine_change = maximum_shift(event_sets[1], event_sets[2])
    error_limit = 1e-4 * min(reference_isi, primary_metric_scale)
    stable = np.isfinite(fine_change) and fine_change < coarse_change
    accepted = stable and fine_change < error_limit
    reason = "accepted" if accepted else "NUMERICAL_NONCONVERGENCE"
    return RefinementAssessment(
        accepted, coarse_change, fine_change, error_limit, stable, reason
    )

