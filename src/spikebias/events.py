"""Eight frozen operational event conventions and refractory merging."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq

from .trajectory import FloatArray, Trajectory

CONVENTION_IDS = (
    "vth_low_root",
    "vth_mid_root",
    "vth_high_root",
    "vth_mid_grid",
    "vth_mid_linear",
    "vpeak_quadratic",
    "dvdt_peak_quadratic",
    "dvdt_threshold_linear",
)


@dataclass(frozen=True)
class DetectedEvent:
    time: float
    convention_id: str
    sample_index: int
    flags: tuple[str, ...] = ()


@dataclass(frozen=True)
class SuppressedEvent:
    time: float
    retained_time: float
    reason: str = "merge_window"


@dataclass(frozen=True)
class DetectionResult:
    convention_id: str
    events: tuple[DetectedEvent, ...]
    suppressed: tuple[SuppressedEvent, ...] = ()
    metadata: dict[str, Any] | None = None

    @property
    def times(self) -> FloatArray:
        return np.asarray([event.time for event in self.events], dtype=np.float64)


def physical_thresholds(trajectory: Trajectory) -> dict[str, float]:
    if trajectory.voltage_unit == "model_voltage":
        return {"low": 0.0, "mid": 0.5, "high": 1.0}
    return {"low": -20.0, "mid": 0.0, "high": 20.0}


def event_set_metadata(
    trajectory: Trajectory,
    convention_id: str,
    *,
    thresholds: dict[str, float],
    derivative_threshold: float | None,
    merge_window: float,
    uncertainty: float = 0.0,
) -> dict[str, Any]:
    """Emit exactly the frozen eight-field simulator-neutral metadata profile."""

    is_voltage_threshold = convention_id.startswith("vth_")
    definitions = {
        "vpeak_quadratic": "local_voltage_maximum",
        "dvdt_peak_quadratic": "rising_derivative_maximum",
        "dvdt_threshold_linear": "upward_derivative_crossing",
    }
    event_definition = (
        "upward_voltage_crossing"
        if is_voltage_threshold
        else definitions[convention_id]
    )
    if is_voltage_threshold:
        level_name = "mid"
        if "_low_" in convention_id:
            level_name = "low"
        elif "_high_" in convention_id:
            level_name = "high"
        quantity, value, direction = "voltage", thresholds[level_name], "upward"
        threshold_unit = trajectory.voltage_unit
    elif convention_id == "dvdt_threshold_linear":
        quantity, value, direction = "voltage_derivative", derivative_threshold, "upward"
        threshold_unit = f"{trajectory.voltage_unit}/{trajectory.time_unit}"
    elif convention_id == "vpeak_quadratic":
        quantity, value, direction = "voltage", None, "local_maximum"
        threshold_unit = trajectory.voltage_unit
    else:
        quantity, value, direction = "voltage_derivative", None, "local_maximum"
        threshold_unit = f"{trajectory.voltage_unit}/{trajectory.time_unit}"
    methods = {
        "vth_low_root": "dense_bracketed_root",
        "vth_mid_root": "dense_bracketed_root",
        "vth_high_root": "dense_bracketed_root",
        "vth_mid_grid": "sample_grid",
        "vth_mid_linear": "linear_interpolation",
        "vpeak_quadratic": "quadratic_three_point",
        "dvdt_peak_quadratic": "quadratic_three_point",
        "dvdt_threshold_linear": "linear_interpolation",
    }
    timestamp_meanings = {
        "vth_low_root": "upward low-threshold crossing",
        "vth_mid_root": "upward middle-threshold crossing",
        "vth_high_root": "upward high-threshold crossing",
        "vth_mid_grid": "first at-or-above sample after below sample",
        "vth_mid_linear": "linearly interpolated middle-threshold crossing",
        "vpeak_quadratic": "local voltage peak",
        "dvdt_peak_quadratic": "maximum rising derivative before local voltage maximum",
        "dvdt_threshold_linear": "upward derivative-threshold crossing",
    }
    sample_mode = str(trajectory.annotations.get("sample_mode", "dense_reference"))
    localization_method = methods[convention_id]
    if sample_mode != "dense_reference" and localization_method == "dense_bracketed_root":
        localization_method = "sampled_pchip_bracketed_root"
    implementation = {
        "dense_bracketed_root": "PCHIP reconstruction on high-resolution grid plus Brent root",
        "sampled_pchip_bracketed_root": (
            "PCHIP reconstruction on recorded sampled grid plus Brent root"
        ),
        "sample_grid": "first qualifying recorded sample",
        "linear_interpolation": "linear interpolation within qualifying sample bracket",
        "quadratic_three_point": "three-point local quadratic vertex with flagged fallback",
    }[localization_method]
    return {
        "event_definition": event_definition,
        "threshold_and_direction": {
            "quantity": quantity,
            "value": value,
            "unit": threshold_unit,
            "direction": direction,
        },
        "localization": {
            "method": localization_method,
            "implementation": implementation,
        },
        "output_grid": {
            "mode": sample_mode,
            "interval": trajectory.dt,
            "unit": trajectory.time_unit,
        },
        "merge_rule": {
            "window": merge_window,
            "unit": trajectory.time_unit,
            "representative": "earliest_predicate_event",
        },
        "burst_rule": {"definition": "not_applied_to_event_set", "parameters": {}},
        "timestamp_convention": {
            "meaning": timestamp_meanings[convention_id],
            "reference_frame": "trajectory time origin",
            "unit": trajectory.time_unit,
        },
        "uncertainty_or_tolerance": {
            "value": uncertainty,
            "unit": trajectory.time_unit,
            "basis": "caller-supplied detector/reference tolerance; zero means not yet estimated",
        },
    }


def _upward_brackets(values: FloatArray, level: float) -> FloatArray:
    # A below-to-equal sample is a bracket only if the signal subsequently lies above.
    tolerance = 16.0 * np.finfo(float).eps * max(float(np.max(np.abs(values))), abs(level), 1.0)
    candidates = np.flatnonzero(
        (values[:-1] < level - tolerance) & (values[1:] >= level - tolerance)
    )
    crossings: list[int] = []
    for index in candidates:
        if values[index + 1] > level + tolerance:
            crossings.append(int(index))
            continue
        after = index + 2
        while after < len(values) and abs(values[after] - level) <= tolerance:
            after += 1
        if after < len(values) and values[after] > level + tolerance:
            crossings.append(int(index))
    return np.asarray(crossings, dtype=np.int64)


def _at_or_above_sample_brackets(values: FloatArray, level: float) -> FloatArray:
    """Apply the frozen sampled predicate literally, including exact equality."""

    tolerance = 16.0 * np.finfo(float).eps * max(
        float(np.max(np.abs(values))),
        abs(level),
        1.0,
    )
    return np.flatnonzero(
        (values[:-1] < level - tolerance) & (values[1:] >= level - tolerance)
    )


def _linear_crossing(t0: float, t1: float, y0: float, y1: float, level: float) -> float:
    if y1 == y0:
        return t1
    return t0 + (level - y0) * (t1 - t0) / (y1 - y0)


def _quadratic_vertex(
    t: FloatArray, values: FloatArray, index: int
) -> tuple[float, tuple[str, ...]]:
    if index <= 0 or index >= len(values) - 1:
        return float(t[index]), ("sample_fallback_edge",)
    x = t[index - 1 : index + 2] - t[index]
    coefficients = np.polyfit(x, values[index - 1 : index + 2], 2)
    curvature, slope = float(coefficients[0]), float(coefficients[1])
    if curvature >= 0.0 or not np.isfinite(curvature):
        return float(t[index]), ("sample_fallback_nonconcave",)
    offset = -slope / (2.0 * curvature)
    if offset < x[0] or offset > x[-1]:
        return float(t[index]), ("sample_fallback_vertex_outside",)
    return float(t[index] + offset), ()


def _local_maxima(values: FloatArray) -> FloatArray:
    return np.flatnonzero((values[1:-1] > values[:-2]) & (values[1:-1] >= values[2:])) + 1


def _voltage_peak_events(
    trajectory: Trajectory,
    *,
    minimum_value: float,
    convention_id: str = "vpeak_quadratic",
) -> list[DetectedEvent]:
    events: list[DetectedEvent] = []
    for index in _local_maxima(trajectory.v):
        if trajectory.v[index] < minimum_value:
            continue
        time, flags = _quadratic_vertex(trajectory.t, trajectory.v, int(index))
        events.append(DetectedEvent(time, convention_id, int(index), flags))
    return events


def _derivative_peaks_before_voltage_maxima(
    trajectory: Trajectory,
    *,
    minimum_voltage: float,
) -> list[DetectedEvent]:
    """Find one rising-derivative maximum in each inter-peak cycle."""

    derivative = np.gradient(trajectory.v, trajectory.t, edge_order=2)
    anchors = _voltage_peak_events(
        trajectory,
        minimum_value=minimum_voltage,
    )
    events: list[DetectedEvent] = []
    previous_anchor = -1
    for anchor in anchors:
        start = previous_anchor + 1
        stop = anchor.sample_index + 1
        if stop <= start:
            previous_anchor = anchor.sample_index
            continue
        index = start + int(np.argmax(derivative[start:stop]))
        if derivative[index] <= 0.0:
            previous_anchor = anchor.sample_index
            continue
        if index <= start or index >= stop - 1:
            time = float(trajectory.t[index])
            flags = ("sample_fallback_search_window_edge",)
        else:
            time, flags = _quadratic_vertex(trajectory.t, derivative, index)
        events.append(DetectedEvent(time, "dvdt_peak_quadratic", index, flags))
        previous_anchor = anchor.sample_index
    return events


def _root_events(
    trajectory: Trajectory,
    convention_id: str,
    level: float,
) -> list[DetectedEvent]:
    interpolant = PchipInterpolator(trajectory.t, trajectory.v)
    events: list[DetectedEvent] = []
    for index in _upward_brackets(trajectory.v, level):
        left, right = float(trajectory.t[index]), float(trajectory.t[index + 1])
        try:
            root = brentq(lambda time: float(interpolant(time) - level), left, right)
            flags: tuple[str, ...] = ()
        except ValueError:
            root = _linear_crossing(
                left, right, float(trajectory.v[index]), float(trajectory.v[index + 1]), level
            )
            flags = ("linear_root_fallback",)
        events.append(DetectedEvent(root, convention_id, int(index + 1), flags))
    return events


def _voltage_reference_events(trajectory: Trajectory, level: float) -> list[DetectedEvent]:
    return _root_events(trajectory, "vth_mid_root", level)


def _merge(
    events: list[DetectedEvent],
    window: float,
) -> tuple[tuple[DetectedEvent, ...], tuple[SuppressedEvent, ...]]:
    if window < 0:
        raise ValueError("merge window must be non-negative")
    if not events:
        return (), ()
    retained = [events[0]]
    suppressed: list[SuppressedEvent] = []
    for event in events[1:]:
        if event.time - retained[-1].time < window:
            suppressed.append(SuppressedEvent(event.time, retained[-1].time))
        else:
            retained.append(event)
    return tuple(retained), tuple(suppressed)


def calibrate_derivative_threshold(
    trajectory: Trajectory,
    *,
    mid_level: float | None = None,
    fraction: float = 0.2,
) -> float:
    """Apply the frozen pilot rule to reference-event pre-crossing derivative peaks."""

    if not 0.0 < fraction < 1.0:
        raise ValueError("fraction must be between zero and one")
    levels = physical_thresholds(trajectory)
    level = levels["mid"] if mid_level is None else mid_level
    derivative = np.gradient(trajectory.v, trajectory.t, edge_order=2)
    references = _voltage_reference_events(trajectory, level)
    peak_events = _derivative_peaks_before_voltage_maxima(
        trajectory,
        minimum_voltage=levels["low"],
    )
    if not references or not peak_events:
        raise ValueError("cannot calibrate derivative threshold without reference events")
    peaks = [float(derivative[event.sample_index]) for event in peak_events]
    return fraction * float(np.median(peaks))


def detect_events(
    trajectory: Trajectory,
    convention_id: str,
    *,
    thresholds: dict[str, float] | None = None,
    derivative_threshold: float | None = None,
    merge_window: float = 0.0,
    uncertainty: float = 0.0,
) -> DetectionResult:
    """Detect events using one and only one frozen convention ID."""

    if convention_id not in CONVENTION_IDS:
        raise ValueError(f"unknown convention: {convention_id}")
    levels = thresholds or physical_thresholds(trajectory)
    events: list[DetectedEvent]
    if convention_id.startswith("vth_") and convention_id.endswith("_root"):
        key = convention_id.removeprefix("vth_").removesuffix("_root")
        events = _root_events(trajectory, convention_id, levels[key])
    elif convention_id in {"vth_mid_grid", "vth_mid_linear"}:
        brackets = _at_or_above_sample_brackets(trajectory.v, levels["mid"])
        events = []
        for index in brackets:
            if convention_id == "vth_mid_grid":
                time = float(trajectory.t[index + 1])
            else:
                time = _linear_crossing(
                    float(trajectory.t[index]),
                    float(trajectory.t[index + 1]),
                    float(trajectory.v[index]),
                    float(trajectory.v[index + 1]),
                    levels["mid"],
                )
            events.append(DetectedEvent(time, convention_id, int(index + 1)))
    elif convention_id == "vpeak_quadratic":
        events = _voltage_peak_events(
            trajectory,
            minimum_value=levels["low"],
        )
    else:
        derivative = np.gradient(trajectory.v, trajectory.t, edge_order=2)
        if convention_id == "dvdt_threshold_linear":
            if derivative_threshold is None:
                raise ValueError("dvdt_threshold_linear requires a frozen numeric threshold")
            events = []
            for index in _upward_brackets(derivative, derivative_threshold):
                time = _linear_crossing(
                    float(trajectory.t[index]),
                    float(trajectory.t[index + 1]),
                    float(derivative[index]),
                    float(derivative[index + 1]),
                    derivative_threshold,
                )
                events.append(DetectedEvent(time, convention_id, int(index + 1)))
        else:
            events = _derivative_peaks_before_voltage_maxima(
                trajectory,
                minimum_voltage=levels["low"],
            )
    retained, suppressed = _merge(events, merge_window)
    metadata = event_set_metadata(
        trajectory,
        convention_id,
        thresholds=levels,
        derivative_threshold=derivative_threshold,
        merge_window=merge_window,
        uncertainty=uncertainty,
    )
    return DetectionResult(convention_id, retained, suppressed, metadata)
