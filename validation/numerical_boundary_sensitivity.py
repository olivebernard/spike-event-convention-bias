"""Post-confirmatory audit of binary64 decision boundaries.

The frozen confirmatory run remains the record of execution.  This audit
reconstructs timing statistics and the 0.10-ISI matcher from their serialized
event-time operands with outward-rounded binary64 intervals.  Interval overlap
is resolved to the equality side: timing equality is safe and matcher equality
forbids substitution.  The rule is reported post hoc here and recommended as a
prospective portability policy for future runs.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import sys
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from spikebias.path_safety import (
    prepare_empty_output_directory,
    resolve_inside,
    write_new_bytes,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = (
    ROOT / "results" / "exploratory" / "numerical-boundary-confirmatory"
)

CLASSIFICATIONS = ("safe", "timing_sensitive", "unsafe", "non_evaluable")
TIMING_ISI_FRACTION = Fraction(1, 100)
PRIMARY_METRIC_ISI_FRACTION = Fraction(1, 20)
TIMING_METRIC_FRACTION = Fraction(1, 10)
TIGHT_MATCHER_ISI_FRACTION = Fraction(1, 10)
Q95_FRACTION = Fraction(95, 100)

EXPECTED_PRIMARY_EXECUTED = {
    "safe": 571,
    "timing_sensitive": 2836,
    "unsafe": 581,
    "non_evaluable": 212,
}
EXPECTED_PRIMARY_INTERVAL = {
    "safe": 575,
    "timing_sensitive": 2832,
    "unsafe": 581,
    "non_evaluable": 212,
}
EXPECTED_TIGHTER_EXECUTED = {
    "safe": 571,
    "timing_sensitive": 2571,
    "unsafe": 846,
    "non_evaluable": 212,
}
EXPECTED_TIGHTER_INTERVAL = {
    "safe": 575,
    "timing_sensitive": 2566,
    "unsafe": 847,
    "non_evaluable": 212,
}

EXPECTED_TIMING_KEYS = {
    (
        "analytic:asymmetric",
        "point:0.025",
        "vth_mid_grid__vs__dvdt_peak_quadratic",
    ),
    (
        "analytic:asymmetric",
        "point:0.05",
        "vth_mid_grid__vs__dvdt_peak_quadratic",
    ),
    (
        "analytic:asymmetric",
        "point:0.25",
        "vth_mid_linear__vs__dvdt_peak_quadratic",
    ),
    (
        "analytic:asymmetric",
        "point:0.5",
        "vth_mid_linear__vs__dvdt_peak_quadratic",
    ),
}
EXPECTED_MATCHER_KEY = (
    "analytic:close_doublet",
    "point:0.025",
    "vth_mid_grid__vs__vpeak_quadratic",
)

TIMING_COLUMNS = (
    "artifact_status",
    "post_hoc",
    "run_id",
    "cell_id",
    "model",
    "regime",
    "stratum_id",
    "stratum_type",
    "sample_mode",
    "sample_interval",
    "pair_id",
    "left_convention",
    "right_convention",
    "matched_pairs",
    "executed_q95_absolute_shift",
    "q95_interval_lower",
    "q95_interval_upper",
    "stored_reference_median_isi",
    "reference_median_isi_interval_lower",
    "reference_median_isi_interval_upper",
    "isi_threshold_interval_lower",
    "isi_threshold_interval_upper",
    "metric_threshold_interval_lower",
    "metric_threshold_interval_upper",
    "executed_classification",
    "interval_classification",
    "transition",
    "overlap_resolved_to_equality_side",
)

MATCHER_COLUMNS = (
    "artifact_status",
    "post_hoc",
    "run_id",
    "cell_id",
    "model",
    "regime",
    "stratum_id",
    "stratum_type",
    "sample_mode",
    "sample_interval",
    "pair_id",
    "left_convention",
    "right_convention",
    "left_event_index",
    "right_event_index",
    "left_time_stored",
    "right_time_stored",
    "absolute_distance_interval_lower",
    "absolute_distance_interval_upper",
    "stored_reference_median_isi",
    "matching_scale_interval_lower",
    "matching_scale_interval_upper",
    "normalized_cost_interval_lower",
    "normalized_cost_interval_upper",
    "archived_normalized_cost",
    "executed_substitution_allowed",
    "interval_substitution_allowed",
    "executed_tighter_classification",
    "interval_tighter_classification",
    "transition",
    "interval_tighter_unmatched_fraction",
    "interval_tighter_matched_pairs",
)


class BoundaryAuditError(RuntimeError):
    """Raised when frozen provenance or an audit invariant is inconsistent."""


@dataclass(frozen=True)
class Binary64Interval:
    """Closed binary64 interval with finite, ordered endpoints."""

    lower: float
    upper: float

    def __post_init__(self) -> None:
        if (
            not math.isfinite(self.lower)
            or not math.isfinite(self.upper)
            or self.lower > self.upper
        ):
            raise BoundaryAuditError(
                f"invalid binary64 interval [{self.lower}, {self.upper}]"
            )


@dataclass(frozen=True)
class ReferenceInterval:
    """Reference-ISI interval and how it was reconstructed."""

    interval: Binary64Interval
    source: str


@dataclass(frozen=True)
class MatchBoundary:
    """A nominally admitted substitution forbidden by interval overlap."""

    left_index: int
    right_index: int
    left_time: float
    right_time: float
    distance: Binary64Interval
    scale: Binary64Interval
    normalized_cost: Binary64Interval
    nominal_cost: float


@dataclass(frozen=True)
class IntervalMatchSummary:
    """Result of the tighter matcher replay."""

    unmatched_fraction: float
    shift_intervals: tuple[Binary64Interval, ...]
    matched_pairs: int
    forbidden_nominal_substitutions: tuple[MatchBoundary, ...]


@dataclass(frozen=True)
class _DPValue:
    nominal: float
    interval: Binary64Interval


def _next_down(value: float) -> float:
    return math.nextafter(value, -math.inf)


def _next_up(value: float) -> float:
    return math.nextafter(value, math.inf)


def _stored_interval(value: Any) -> Binary64Interval:
    """Treat one serialized finite float as uncertain by one ULP each way."""

    number = float(value)
    if not math.isfinite(number):
        raise BoundaryAuditError(f"stored operand is not finite: {value!r}")
    return Binary64Interval(_next_down(number), _next_up(number))


def _exact_fraction_interval(value: Fraction) -> Binary64Interval:
    """Smallest adjacent-binary64 enclosure of an exact rational."""

    nearest = float(value)
    represented = Fraction.from_float(nearest)
    if represented == value:
        return Binary64Interval(nearest, nearest)
    if represented < value:
        return Binary64Interval(nearest, _next_up(nearest))
    return Binary64Interval(_next_down(nearest), nearest)


def _exact_integer_interval(value: int) -> Binary64Interval:
    number = float(value)
    if int(number) != value:
        raise BoundaryAuditError(f"integer is not exactly representable: {value}")
    return Binary64Interval(number, number)


def _outward_add(
    left: Binary64Interval, right: Binary64Interval
) -> Binary64Interval:
    return Binary64Interval(
        _next_down(left.lower + right.lower),
        _next_up(left.upper + right.upper),
    )


def _outward_subtract(
    left: Binary64Interval, right: Binary64Interval
) -> Binary64Interval:
    return Binary64Interval(
        _next_down(left.lower - right.upper),
        _next_up(left.upper - right.lower),
    )


def _outward_abs(value: Binary64Interval) -> Binary64Interval:
    if value.lower <= 0.0 <= value.upper:
        return Binary64Interval(
            0.0,
            _next_up(max(-value.lower, value.upper)),
        )
    if value.upper < 0.0:
        return Binary64Interval(
            _next_down(-value.upper),
            _next_up(-value.lower),
        )
    return Binary64Interval(
        max(0.0, _next_down(value.lower)),
        _next_up(value.upper),
    )


def _outward_multiply(
    left: Binary64Interval, right: Binary64Interval
) -> Binary64Interval:
    products = (
        left.lower * right.lower,
        left.lower * right.upper,
        left.upper * right.lower,
        left.upper * right.upper,
    )
    return Binary64Interval(_next_down(min(products)), _next_up(max(products)))


def _outward_divide(
    numerator: Binary64Interval, denominator: Binary64Interval
) -> Binary64Interval:
    if denominator.lower <= 0.0 <= denominator.upper:
        raise BoundaryAuditError("interval division by a range containing zero")
    quotients = (
        numerator.lower / denominator.lower,
        numerator.lower / denominator.upper,
        numerator.upper / denominator.lower,
        numerator.upper / denominator.upper,
    )
    return Binary64Interval(_next_down(min(quotients)), _next_up(max(quotients)))


def _hull(
    left: Binary64Interval, right: Binary64Interval
) -> Binary64Interval:
    return Binary64Interval(
        min(left.lower, right.lower),
        max(left.upper, right.upper),
    )


def _linear_percentile_interval(
    values: list[Binary64Interval],
    quantile: Fraction,
) -> Binary64Interval:
    """Enclose NumPy's exact ``method='linear'`` percentile functional."""

    if not values:
        raise BoundaryAuditError("a percentile requires at least one interval")
    if not Fraction(0) <= quantile <= Fraction(1):
        raise BoundaryAuditError("percentile quantile lies outside [0, 1]")

    # Sorting the lower and upper endpoints separately encloses every possible
    # order statistic even when source intervals overlap.
    lower_order = sorted(value.lower for value in values)
    upper_order = sorted(value.upper for value in values)
    position = Fraction(len(values) - 1) * quantile
    lower_index = position.numerator // position.denominator
    weight = position - lower_index
    lower_value = Binary64Interval(
        lower_order[lower_index], upper_order[lower_index]
    )
    if weight == 0:
        return lower_value
    upper_value = Binary64Interval(
        lower_order[lower_index + 1],
        upper_order[lower_index + 1],
    )
    return _outward_add(
        lower_value,
        _outward_multiply(
            _exact_fraction_interval(weight),
            _outward_subtract(upper_value, lower_value),
        ),
    )


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise BoundaryAuditError(f"{path} must contain a JSON object")
    return value


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _canonical_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        + "\n"
    ).encode("utf-8")


def _csv_value(value: Any) -> str:
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, float):
        return format(value, ".17g")
    return str(value)


def _csv_bytes(
    columns: tuple[str, ...], rows: list[dict[str, Any]]
) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(
        stream,
        fieldnames=columns,
        extrasaction="raise",
        lineterminator="\n",
    )
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {column: _csv_value(row[column]) for column in columns}
        )
    return stream.getvalue().encode("utf-8")


def _normalized_classification(value: Any) -> str:
    normalized = str(value).strip().lower().replace("-", "_")
    if normalized not in CLASSIFICATIONS:
        raise BoundaryAuditError(f"unknown classification {value!r}")
    return normalized


def _counts(values: list[str]) -> dict[str, int]:
    counter = Counter(values)
    return {
        classification: counter[classification]
        for classification in CLASSIFICATIONS
    }


def _transitions(before: list[str], after: list[str]) -> dict[str, int]:
    counter = Counter(zip(before, after, strict=True))
    return {
        f"{left}->{right}": count
        for (left, right), count in sorted(counter.items())
        if left != right
    }


def _pair_key(row: dict[str, str]) -> tuple[str, str, str]:
    return row["cell_id"], row["stratum_id"], row["pair_id"]


def _reference_isi_interval(cell: dict[str, Any]) -> ReferenceInterval:
    stored = _stored_interval(cell["reference_median_isi"])
    convention_id = str(cell["reference_convention"])
    events = cell["conventions"][convention_id]["events"]
    if len(events) < 2:
        return ReferenceInterval(stored, "stored_only_fewer_than_two_reference_events")

    event_intervals = [_stored_interval(event["time"]) for event in events]
    isi_intervals = [
        _outward_subtract(right, left)
        for left, right in zip(
            event_intervals[:-1], event_intervals[1:], strict=True
        )
    ]
    if any(interval.lower <= 0.0 for interval in isi_intervals):
        raise BoundaryAuditError(
            f"{cell['cell_id']} reference events are not strictly ordered"
        )
    recomputed = _linear_percentile_interval(
        isi_intervals, Fraction(1, 2)
    )
    return ReferenceInterval(
        _hull(stored, recomputed),
        "hull_of_stored_and_recomputed_reference_median_isi",
    )


def _threshold_intervals(
    reference_isi: Binary64Interval,
) -> tuple[Binary64Interval, Binary64Interval]:
    isi_threshold = _outward_multiply(
        _exact_fraction_interval(TIMING_ISI_FRACTION),
        reference_isi,
    )
    metric_scale = _outward_multiply(
        _exact_fraction_interval(PRIMARY_METRIC_ISI_FRACTION),
        reference_isi,
    )
    metric_threshold = _outward_multiply(
        _exact_fraction_interval(TIMING_METRIC_FRACTION),
        metric_scale,
    )
    return isi_threshold, metric_threshold


def _interval_classification(
    *,
    q95: Binary64Interval | None,
    unmatched_events: int,
    left_count: int,
    right_count: int,
    reference_isi: Binary64Interval,
) -> str:
    # Preserve the frozen priority: structural unsafety first, then the
    # zero-match non-evaluable branch, then timing, then safe.
    if unmatched_events > 0 or left_count != right_count:
        return "unsafe"
    if q95 is None:
        return "non_evaluable"
    isi_threshold, metric_threshold = _threshold_intervals(reference_isi)
    if (
        q95.lower > isi_threshold.upper
        or q95.lower > metric_threshold.upper
    ):
        return "timing_sensitive"
    return "safe"


def _ledger_shift_intervals(
    ledger: list[dict[str, Any]],
) -> tuple[list[Binary64Interval], int]:
    shifts: list[Binary64Interval] = []
    unmatched_events = 0
    for operation in ledger:
        if operation.get("status") == "matched":
            shifts.append(
                _outward_abs(
                    _outward_subtract(
                        _stored_interval(operation["right_time"]),
                        _stored_interval(operation["left_time"]),
                    )
                )
            )
        else:
            unmatched_events += int(operation.get("left_index") is not None)
            unmatched_events += int(operation.get("right_index") is not None)
    return shifts, unmatched_events


def _events(convention: dict[str, Any]) -> list[float]:
    values = [float(event["time"]) for event in convention["events"]]
    if any(
        not math.isfinite(value)
        for value in values
    ) or any(
        right <= left
        for left, right in zip(values[:-1], values[1:], strict=True)
    ):
        raise BoundaryAuditError("event times must be finite and strictly increasing")
    return values


def _interval_match(
    left: list[float],
    right: list[float],
    *,
    reference_isi: Binary64Interval,
    stored_reference_isi: float,
) -> IntervalMatchSummary:
    """Replay the 0.10-ISI DP with interval-safe substitution eligibility."""

    left_intervals = [_stored_interval(value) for value in left]
    right_intervals = [_stored_interval(value) for value in right]
    scale = _outward_multiply(
        _exact_fraction_interval(TIGHT_MATCHER_ISI_FRACTION),
        reference_isi,
    )
    nominal_scale = float(TIGHT_MATCHER_ISI_FRACTION) * stored_reference_isi
    if nominal_scale <= 0.0:
        raise BoundaryAuditError("stored reference ISI is not positive")

    rows, columns = len(left) + 1, len(right) + 1
    costs: list[list[_DPValue | None]] = [
        [None] * columns for _ in range(rows)
    ]
    moves = [[0] * columns for _ in range(rows)]
    for row in range(rows):
        costs[row][0] = _DPValue(
            float(row), _exact_integer_interval(row)
        )
        if row:
            moves[row][0] = 1
    for column in range(columns):
        costs[0][column] = _DPValue(
            float(column), _exact_integer_interval(column)
        )
        if column:
            moves[0][column] = 2

    forbidden: list[MatchBoundary] = []
    one = _exact_integer_interval(1)
    for row in range(1, rows):
        for column in range(1, columns):
            above = costs[row - 1][column]
            beside = costs[row][column - 1]
            diagonal = costs[row - 1][column - 1]
            assert above is not None and beside is not None and diagonal is not None
            delete = _DPValue(
                above.nominal + 1.0,
                _outward_add(above.interval, one),
            )
            insert = _DPValue(
                beside.nominal + 1.0,
                _outward_add(beside.interval, one),
            )
            distance = _outward_abs(
                _outward_subtract(
                    left_intervals[row - 1],
                    right_intervals[column - 1],
                )
            )
            normalized = _outward_divide(distance, scale)
            nominal_cost = (
                abs(left[row - 1] - right[column - 1]) / nominal_scale
            )
            substitution_allowed = distance.upper < scale.lower
            match = _DPValue(
                (
                    diagonal.nominal + nominal_cost
                    if substitution_allowed
                    else math.inf
                ),
                _outward_add(diagonal.interval, normalized),
            )
            best = min(delete.nominal, insert.nominal, match.nominal)
            if match.nominal == best:
                costs[row][column], moves[row][column] = match, 3
            elif delete.nominal <= insert.nominal:
                costs[row][column], moves[row][column] = delete, 1
            else:
                costs[row][column], moves[row][column] = insert, 2
            if nominal_cost < 1.0 and not substitution_allowed:
                forbidden.append(
                    MatchBoundary(
                        row - 1,
                        column - 1,
                        left[row - 1],
                        right[column - 1],
                        distance,
                        scale,
                        normalized,
                        nominal_cost,
                    )
                )

    row, column = len(left), len(right)
    reverse_shifts: list[Binary64Interval] = []
    unmatched_events = 0
    while row or column:
        move = moves[row][column]
        if move == 3:
            reverse_shifts.append(
                _outward_abs(
                    _outward_subtract(
                        right_intervals[column - 1],
                        left_intervals[row - 1],
                    )
                )
            )
            row -= 1
            column -= 1
        elif move == 1:
            unmatched_events += 1
            row -= 1
        elif move == 2:
            unmatched_events += 1
            column -= 1
        else:
            raise BoundaryAuditError("interval matcher backtrace is invalid")
    reverse_shifts.reverse()
    denominator = max(len(left) + len(right), 1)
    return IntervalMatchSummary(
        unmatched_events / denominator,
        tuple(reverse_shifts),
        len(reverse_shifts),
        tuple(forbidden),
    )


def _resolve_input_paths(
    repository_root: Path,
    raw_manifest_arg: Path | None,
    analysis_manifest_arg: Path | None,
) -> tuple[Path, Path]:
    raw_path = raw_manifest_arg.resolve() if raw_manifest_arg else None
    analysis_path = (
        analysis_manifest_arg.resolve() if analysis_manifest_arg else None
    )
    if raw_path is None and analysis_path is None:
        candidates = sorted(
            (
                repository_root / "results" / "derived"
            ).glob("confirmatory-*/analysis_manifest.json")
        )
        candidates = [
            path
            for path in candidates
            if (
                repository_root
                / "results"
                / "raw"
                / str(_read_json(path).get("run_id", ""))
                / "manifest.json"
            ).is_file()
        ]
        if len(candidates) != 1:
            raise BoundaryAuditError(
                "default input discovery requires exactly one bound "
                f"confirmatory analysis manifest; found {len(candidates)}"
            )
        analysis_path = candidates[0].resolve()

    if analysis_path is None:
        assert raw_path is not None
        run_id = str(_read_json(raw_path).get("run_id", ""))
        analysis_path = (
            repository_root
            / "results"
            / "derived"
            / run_id
            / "analysis_manifest.json"
        ).resolve()
    if raw_path is None:
        run_id = str(_read_json(analysis_path).get("run_id", ""))
        raw_path = (
            repository_root
            / "results"
            / "raw"
            / run_id
            / "manifest.json"
        ).resolve()
    return raw_path, analysis_path


def _validate_inputs(
    raw_manifest_path: Path,
    analysis_manifest_path: Path,
) -> tuple[dict[str, Any], dict[str, Any], Path, Path, str]:
    raw_manifest = _read_json(raw_manifest_path)
    analysis_manifest = _read_json(analysis_manifest_path)
    run_id = str(raw_manifest.get("run_id", ""))
    if (
        not run_id
        or raw_manifest.get("run_kind") != "confirmatory"
        or raw_manifest.get("status") != "complete"
    ):
        raise BoundaryAuditError(
            "selected raw manifest is not a completed confirmatory run"
        )
    raw_sha = _sha256_file(raw_manifest_path)
    if (
        analysis_manifest.get("run_id") != run_id
        or analysis_manifest.get("source_manifest_sha256") != raw_sha
    ):
        raise BoundaryAuditError(
            "analysis manifest does not bind the selected raw manifest"
        )
    raw_dir = raw_manifest_path.parent
    derived_dir = analysis_manifest_path.parent
    for name, expected in sorted(raw_manifest["artifact_checksums"].items()):
        artifact = resolve_inside(raw_dir, name, "raw artifact path")
        if _sha256_file(artifact) != expected:
            raise BoundaryAuditError(f"raw artifact checksum mismatch: {name}")
    for name, expected in sorted(analysis_manifest["output_checksums"].items()):
        artifact = resolve_inside(derived_dir, name, "derived artifact path")
        if _sha256_file(artifact) != expected:
            raise BoundaryAuditError(
                f"derived artifact checksum mismatch: {name}"
            )
    return (
        raw_manifest,
        analysis_manifest,
        raw_dir,
        derived_dir,
        run_id,
    )


def _build_rows(
    raw_manifest_path: Path,
    analysis_manifest_path: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    (
        raw_manifest,
        analysis_manifest,
        raw_dir,
        derived_dir,
        run_id,
    ) = _validate_inputs(raw_manifest_path, analysis_manifest_path)
    pair_rows = _read_csv(derived_dir / "pairwise_comparisons.csv")
    matcher_rows = _read_csv(derived_dir / "matching_sensitivity.csv")
    pair_by_key = {_pair_key(row): row for row in pair_rows}
    matcher_by_key = {_pair_key(row): row for row in matcher_rows}
    if (
        len(pair_rows) != 4200
        or len(matcher_rows) != 4200
        or len(pair_by_key) != 4200
        or len(matcher_by_key) != 4200
        or set(pair_by_key) != set(matcher_by_key)
    ):
        raise BoundaryAuditError(
            "expected identical 4,200-row pair and matcher designs"
        )

    interval_primary_by_key: dict[tuple[str, str, str], str] = {}
    interval_tighter_by_key: dict[tuple[str, str, str], str] = {}
    timing_rows: list[dict[str, Any]] = []
    matcher_boundary_rows: list[dict[str, Any]] = []
    reference_sources: Counter[str] = Counter()
    seen: set[tuple[str, str, str]] = set()

    for entry in raw_manifest["cell_ledger"]:
        if entry.get("status") != "complete":
            continue
        cell_path = resolve_inside(raw_dir, entry.get("artifact_path"), "cell artifact path")
        cell = _read_json(cell_path)
        if "pairwise_comparisons" not in cell:
            continue
        reference = _reference_isi_interval(cell)
        reference_sources[reference.source] += 1
        stored_reference = float(cell["reference_median_isi"])
        if stored_reference <= 0.0:
            raise BoundaryAuditError("reference median ISI must be positive")
        strata: list[tuple[str, dict[str, Any], dict[str, Any]]] = [
            (
                "dense_reference",
                cell["conventions"],
                cell["pairwise_comparisons"],
            )
        ]
        strata.extend(
            (
                str(stratum_id),
                stratum["conventions"],
                stratum["pairwise_comparisons"],
            )
            for stratum_id, stratum in cell["sampling_strata"].items()
        )

        for stratum_id, conventions, comparisons in strata:
            for pair_id, raw_pair in comparisons.items():
                key = (str(cell["cell_id"]), stratum_id, str(pair_id))
                if key in seen or key not in pair_by_key:
                    raise BoundaryAuditError(
                        f"raw/derived pair-key mismatch: {key}"
                    )
                seen.add(key)
                pair = pair_by_key[key]
                matcher = matcher_by_key[key]
                if pair["run_id"] != run_id or matcher["run_id"] != run_id:
                    raise BoundaryAuditError(
                        f"derived row has the wrong run ID: {key}"
                    )
                left_id, right_id = str(pair_id).split(
                    "__vs__", maxsplit=1
                )
                left = _events(conventions[left_id])
                right = _events(conventions[right_id])
                left_count, right_count = len(left), len(right)
                if (
                    left_count != int(pair["left_count"])
                    or right_count != int(pair["right_count"])
                ):
                    raise BoundaryAuditError(
                        f"event-count mismatch for {key}"
                    )

                primary_shifts, primary_unmatched = _ledger_shift_intervals(
                    raw_pair["match_ledger"]
                )
                primary_q95 = (
                    _linear_percentile_interval(
                        primary_shifts, Q95_FRACTION
                    )
                    if primary_shifts
                    else None
                )
                executed_primary = _normalized_classification(
                    pair["classification"]
                )
                interval_primary = _interval_classification(
                    q95=primary_q95,
                    unmatched_events=primary_unmatched,
                    left_count=left_count,
                    right_count=right_count,
                    reference_isi=reference.interval,
                )
                interval_primary_by_key[key] = interval_primary
                if executed_primary != interval_primary:
                    assert primary_q95 is not None
                    isi_threshold, metric_threshold = _threshold_intervals(
                        reference.interval
                    )
                    timing_rows.append(
                        {
                            "artifact_status": "POST_HOC_NUMERICAL_AUDIT",
                            "post_hoc": True,
                            "run_id": run_id,
                            "cell_id": pair["cell_id"],
                            "model": pair["model"],
                            "regime": pair["regime"],
                            "stratum_id": pair["stratum_id"],
                            "stratum_type": pair["stratum_type"],
                            "sample_mode": pair["sample_mode"],
                            "sample_interval": pair["sample_interval"],
                            "pair_id": pair["pair_id"],
                            "left_convention": left_id,
                            "right_convention": right_id,
                            "matched_pairs": len(primary_shifts),
                            "executed_q95_absolute_shift": pair[
                                "q95_absolute_shift"
                            ],
                            "q95_interval_lower": primary_q95.lower,
                            "q95_interval_upper": primary_q95.upper,
                            "stored_reference_median_isi": stored_reference,
                            "reference_median_isi_interval_lower": (
                                reference.interval.lower
                            ),
                            "reference_median_isi_interval_upper": (
                                reference.interval.upper
                            ),
                            "isi_threshold_interval_lower": (
                                isi_threshold.lower
                            ),
                            "isi_threshold_interval_upper": (
                                isi_threshold.upper
                            ),
                            "metric_threshold_interval_lower": (
                                metric_threshold.lower
                            ),
                            "metric_threshold_interval_upper": (
                                metric_threshold.upper
                            ),
                            "executed_classification": executed_primary,
                            "interval_classification": interval_primary,
                            "transition": (
                                f"{executed_primary}->{interval_primary}"
                            ),
                            "overlap_resolved_to_equality_side": True,
                        }
                    )

                interval_match = _interval_match(
                    left,
                    right,
                    reference_isi=reference.interval,
                    stored_reference_isi=stored_reference,
                )
                tighter_q95 = (
                    _linear_percentile_interval(
                        list(interval_match.shift_intervals), Q95_FRACTION
                    )
                    if interval_match.shift_intervals
                    else None
                )
                executed_tighter = _normalized_classification(
                    matcher["sensitivity_classification"]
                )
                interval_tighter = _interval_classification(
                    q95=tighter_q95,
                    unmatched_events=round(
                        interval_match.unmatched_fraction
                        * max(left_count + right_count, 1)
                    ),
                    left_count=left_count,
                    right_count=right_count,
                    reference_isi=reference.interval,
                )
                interval_tighter_by_key[key] = interval_tighter

                archived_tighter = raw_pair[
                    "matching_sensitivity_0.10_isi"
                ]["match_ledger"]
                archived_matches = {
                    (
                        int(operation["left_index"]),
                        int(operation["right_index"]),
                    ): operation
                    for operation in archived_tighter
                    if operation.get("status") == "matched"
                }
                for boundary in interval_match.forbidden_nominal_substitutions:
                    operation = archived_matches.get(
                        (boundary.left_index, boundary.right_index)
                    )
                    if operation is None:
                        continue
                    matcher_boundary_rows.append(
                        {
                            "artifact_status": "POST_HOC_NUMERICAL_AUDIT",
                            "post_hoc": True,
                            "run_id": run_id,
                            "cell_id": pair["cell_id"],
                            "model": pair["model"],
                            "regime": pair["regime"],
                            "stratum_id": pair["stratum_id"],
                            "stratum_type": pair["stratum_type"],
                            "sample_mode": pair["sample_mode"],
                            "sample_interval": pair["sample_interval"],
                            "pair_id": pair["pair_id"],
                            "left_convention": left_id,
                            "right_convention": right_id,
                            "left_event_index": boundary.left_index,
                            "right_event_index": boundary.right_index,
                            "left_time_stored": boundary.left_time,
                            "right_time_stored": boundary.right_time,
                            "absolute_distance_interval_lower": (
                                boundary.distance.lower
                            ),
                            "absolute_distance_interval_upper": (
                                boundary.distance.upper
                            ),
                            "stored_reference_median_isi": stored_reference,
                            "matching_scale_interval_lower": (
                                boundary.scale.lower
                            ),
                            "matching_scale_interval_upper": (
                                boundary.scale.upper
                            ),
                            "normalized_cost_interval_lower": (
                                boundary.normalized_cost.lower
                            ),
                            "normalized_cost_interval_upper": (
                                boundary.normalized_cost.upper
                            ),
                            "archived_normalized_cost": operation["cost"],
                            "executed_substitution_allowed": True,
                            "interval_substitution_allowed": False,
                            "executed_tighter_classification": (
                                executed_tighter
                            ),
                            "interval_tighter_classification": (
                                interval_tighter
                            ),
                            "transition": (
                                f"{executed_tighter}->{interval_tighter}"
                            ),
                            "interval_tighter_unmatched_fraction": (
                                interval_match.unmatched_fraction
                            ),
                            "interval_tighter_matched_pairs": (
                                interval_match.matched_pairs
                            ),
                        }
                    )

    if seen != set(pair_by_key):
        raise BoundaryAuditError(
            f"replay covered {len(seen)} of {len(pair_by_key)} pair rows"
        )

    ordered_keys = sorted(pair_by_key)
    executed_primary = [
        _normalized_classification(pair_by_key[key]["classification"])
        for key in ordered_keys
    ]
    interval_primary = [
        interval_primary_by_key[key] for key in ordered_keys
    ]
    executed_tighter = [
        _normalized_classification(
            matcher_by_key[key]["sensitivity_classification"]
        )
        for key in ordered_keys
    ]
    interval_tighter = [
        interval_tighter_by_key[key] for key in ordered_keys
    ]
    primary_executed_counts = _counts(executed_primary)
    primary_interval_counts = _counts(interval_primary)
    tighter_executed_counts = _counts(executed_tighter)
    tighter_interval_counts = _counts(interval_tighter)
    primary_transitions = _transitions(
        executed_primary, interval_primary
    )
    tighter_transitions = _transitions(
        executed_tighter, interval_tighter
    )
    interval_sensitivity_transitions = _transitions(
        interval_primary, interval_tighter
    )
    timing_keys = {
        (row["cell_id"], row["stratum_id"], row["pair_id"])
        for row in timing_rows
    }
    matcher_keys = {
        (row["cell_id"], row["stratum_id"], row["pair_id"])
        for row in matcher_boundary_rows
    }
    expected_invariants = (
        primary_executed_counts == EXPECTED_PRIMARY_EXECUTED
        and primary_interval_counts == EXPECTED_PRIMARY_INTERVAL
        and primary_transitions == {"timing_sensitive->safe": 4}
        and timing_keys == EXPECTED_TIMING_KEYS
        and tighter_executed_counts == EXPECTED_TIGHTER_EXECUTED
        and tighter_interval_counts == EXPECTED_TIGHTER_INTERVAL
        and tighter_transitions
        == {
            "timing_sensitive->safe": 4,
            "timing_sensitive->unsafe": 1,
        }
        and interval_sensitivity_transitions
        == {"timing_sensitive->unsafe": 266}
        and matcher_keys == {EXPECTED_MATCHER_KEY}
        and len(matcher_boundary_rows) == 1
    )
    if not expected_invariants:
        raise BoundaryAuditError(
            "the complete-design numerical-boundary invariants drifted"
        )

    canonical_indices = [
        index
        for index, key in enumerate(ordered_keys)
        if pair_by_key[key]["model"] != "analytic"
    ]
    canonical_executed = [
        executed_primary[index] for index in canonical_indices
    ]
    canonical_interval = [
        interval_primary[index] for index in canonical_indices
    ]
    canonical_changed = sum(
        left != right
        for left, right in zip(
            canonical_executed, canonical_interval, strict=True
        )
    )
    if canonical_changed != 0:
        raise BoundaryAuditError(
            "a canonical primary classification changed"
        )

    input_checksums = {
        "raw_manifest.json": _sha256_file(raw_manifest_path),
        "analysis_manifest.json": _sha256_file(analysis_manifest_path),
        "pairwise_comparisons.csv": _sha256_file(
            derived_dir / "pairwise_comparisons.csv"
        ),
        "matching_sensitivity.csv": _sha256_file(
            derived_dir / "matching_sensitivity.csv"
        ),
    }
    summary = {
        "schema_version": 2,
        "artifact_status": "POST_HOC_NUMERICAL_AUDIT",
        "post_hoc": True,
        "input_run_id": run_id,
        "rule": {
            "post_hoc": True,
            "arithmetic": (
                "operand-aware outward-rounded binary64 interval arithmetic"
            ),
            "stored_operand_interval": (
                "[nextafter(x,-infinity),nextafter(x,+infinity)]"
            ),
            "timing_rule": (
                "timing-sensitive only when q95 interval lower is strictly "
                "greater than at least one materiality-threshold interval upper"
            ),
            "tighter_matcher_rule": (
                "substitution allowed only when absolute-distance interval "
                "upper is strictly below 0.10-ISI scale interval lower"
            ),
            "equality_side": (
                "interval overlap or equality is timing-safe and forbids "
                "matcher substitution"
            ),
            "q95_method": (
                "exact linear order-statistic interpolation with outward "
                "binary64 operations"
            ),
            "reference_isi": (
                "hull the stored reference median ISI with an interval "
                "recomputation when at least two reference events exist"
            ),
            "prospective_policy": (
                "Prospective policy for future runs: apply these operand-aware "
                "outward-interval comparisons before classification; this "
                "audit applies the policy post hoc and does not replace the "
                "frozen confirmatory execution."
            ),
        },
        "complete_design": {
            "denominator": len(ordered_keys),
            "executed_primary_partition": primary_executed_counts,
            "interval_primary_partition": primary_interval_counts,
            "executed_to_interval_transitions": primary_transitions,
            "timing_affected_rows": len(timing_rows),
        },
        "tighter_matcher": {
            "executed_partition": tighter_executed_counts,
            "interval_partition": tighter_interval_counts,
            "executed_to_interval_transitions": tighter_transitions,
            "matcher_boundary_rows": len(matcher_boundary_rows),
            "interval_primary_vs_tighter_changed_rows": 266,
            "interval_primary_vs_tighter_transitions": (
                interval_sensitivity_transitions
            ),
        },
        "canonical_primary_invariance": {
            "denominator": len(canonical_indices),
            "executed_partition": _counts(canonical_executed),
            "interval_partition": _counts(canonical_interval),
            "changed_rows": canonical_changed,
            "unchanged": canonical_changed == 0,
        },
        "affected_row_keys": {
            "timing": [
                {
                    "cell_id": cell_id,
                    "stratum_id": stratum_id,
                    "pair_id": pair_id,
                }
                for cell_id, stratum_id, pair_id in sorted(timing_keys)
            ],
            "matcher": [
                {
                    "cell_id": cell_id,
                    "stratum_id": stratum_id,
                    "pair_id": pair_id,
                }
                for cell_id, stratum_id, pair_id in sorted(matcher_keys)
            ],
        },
        "reference_isi_reconstruction": dict(
            sorted(reference_sources.items())
        ),
        "frozen_inputs_and_results": {
            "checksums_verified": True,
            "canonical_primary_results_unchanged": True,
            "executed_partitions_retained": True,
        },
        "input_checksums": input_checksums,
        "analysis_source_code_commit": analysis_manifest[
            "source_code_commit"
        ],
    }
    timing_rows.sort(
        key=lambda row: (
            row["cell_id"],
            row["stratum_id"],
            row["pair_id"],
        )
    )
    matcher_boundary_rows.sort(
        key=lambda row: (
            row["cell_id"],
            row["stratum_id"],
            row["pair_id"],
            row["left_event_index"],
            row["right_event_index"],
        )
    )
    return timing_rows, matcher_boundary_rows, summary


def _output_payloads(
    raw_manifest_path: Path,
    analysis_manifest_path: Path,
) -> dict[str, bytes]:
    timing_rows, matcher_rows, summary = _build_rows(
        raw_manifest_path, analysis_manifest_path
    )
    timing_payload = _csv_bytes(TIMING_COLUMNS, timing_rows)
    matcher_payload = _csv_bytes(MATCHER_COLUMNS, matcher_rows)
    summary_payload = _canonical_json_bytes(summary)
    manifest = {
        "schema_version": 2,
        "artifact_status": "POST_HOC_NUMERICAL_AUDIT",
        "post_hoc": True,
        "deterministic": True,
        "input_run_id": summary["input_run_id"],
        "generator": {
            "path": "validation/numerical_boundary_sensitivity.py",
            "sha256": _sha256_file(Path(__file__).resolve()),
        },
        "input_checksums": summary["input_checksums"],
        "output_checksums": {
            "summary.json": _sha256_bytes(summary_payload),
            "timing_boundary_rows.csv": _sha256_bytes(timing_payload),
            "matcher_boundary_rows.csv": _sha256_bytes(matcher_payload),
        },
    }
    return {
        "manifest.json": _canonical_json_bytes(manifest),
        "summary.json": summary_payload,
        "timing_boundary_rows.csv": timing_payload,
        "matcher_boundary_rows.csv": matcher_payload,
    }


def _write_payloads(
    output_dir: Path, payloads: dict[str, bytes]
) -> None:
    output_dir = prepare_empty_output_directory(output_dir)
    for name, payload in payloads.items():
        write_new_bytes(output_dir / name, payload)


def _check_payloads(
    output_dir: Path, payloads: dict[str, bytes]
) -> None:
    for name, expected in payloads.items():
        path = output_dir / name
        if not path.is_file() or path.read_bytes() != expected:
            raise BoundaryAuditError(
                "generated output is missing or not byte-identical: "
                f"{path}"
            )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Audit timing and matcher boundaries with outward binary64 "
            "intervals."
        )
    )
    parser.add_argument("--repository-root", type=Path, default=ROOT)
    parser.add_argument("--raw-manifest", type=Path)
    parser.add_argument("--analysis-manifest", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--check", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    repository_root = args.repository_root.resolve()
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir
        else (
            repository_root
            / "results"
            / "exploratory"
            / "numerical-boundary-confirmatory"
        )
    )
    try:
        raw_manifest, analysis_manifest = _resolve_input_paths(
            repository_root,
            args.raw_manifest,
            args.analysis_manifest,
        )
        payloads = _output_payloads(raw_manifest, analysis_manifest)
        if args.check:
            _check_payloads(output_dir, payloads)
            print(
                "Numerical boundary audit: PASS "
                "(all outputs byte-identical)"
            )
        else:
            _write_payloads(output_dir, payloads)
            print(output_dir / "manifest.json")
    except (
        BoundaryAuditError,
        KeyError,
        OSError,
        TypeError,
        ValueError,
    ) as error:
        print(
            "numerical_boundary_sensitivity: "
            f"{type(error).__name__}: {error}",
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
