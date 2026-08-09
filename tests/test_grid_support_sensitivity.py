from __future__ import annotations

import numpy as np
import pytest

from spikebias.events import DetectedEvent, DetectionResult
from spikebias.sampling import SampledTrace
from spikebias.trajectory import Trajectory
from validation.grid_support_sensitivity import (
    SUPPORT_COLUMNS,
    GridSupportError,
    _guarded_interval,
    _retained_times,
)


def _trajectory(start: float, stop: float, step: float = 1.0) -> Trajectory:
    time = np.arange(start, stop + 0.5 * step, step, dtype=float)
    return Trajectory(time, np.sin(time), model="test", regime="test")


def _sampled(start: float, stop: float) -> SampledTrace:
    trajectory = _trajectory(start, stop)
    return SampledTrace(trajectory, "point", 1.0, 0.0, "parent")


def test_guarded_interval_uses_common_support_and_frozen_maximum() -> None:
    result = _guarded_interval(
        (_sampled(0.0, 20.0), _sampled(1.0, 21.0)),
        interval=1.0,
        merge_window=1.0,
        max_reference_isi=3.0,
    )
    assert result == (1.0, 20.0, 3.0, 4.0, 17.0)


def test_guarded_interval_rejects_less_than_one_reference_cycle() -> None:
    with pytest.raises(GridSupportError, match="shorter than one maximum reference ISI"):
        _guarded_interval(
            (_sampled(0.0, 8.0), _sampled(1.0, 9.0)),
            interval=1.0,
            merge_window=1.0,
            max_reference_isi=3.0,
        )


def test_guarded_event_filter_is_half_open() -> None:
    events = tuple(
        DetectedEvent(time, "vth_mid_grid", index)
        for index, time in enumerate((1.0, 2.0, 3.0))
    )
    result = DetectionResult("vth_mid_grid", events, (), {})
    assert _retained_times(result, start=1.0, stop=3.0, half_open=True).tolist() == [
        1.0,
        2.0,
    ]
    assert _retained_times(result, start=1.0, stop=3.0, half_open=False).tolist() == [
        1.0,
        2.0,
        3.0,
    ]


def test_artifact_contract_contains_every_required_support_field() -> None:
    assert set(SUPPORT_COLUMNS) == {
        "sampling_support_start",
        "sampling_support_stop",
        "filter_guard_width",
        "detection_support_start",
        "detection_support_stop",
        "evaluation_start",
        "evaluation_stop",
        "detector_context_guard",
        "merge_window",
        "support_policy",
        "edge_policy",
        "evaluation_inclusion",
        "grid_phase_fraction",
        "grid_origin_offset",
    }
