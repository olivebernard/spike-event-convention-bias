"""Independent, deterministic reference calculations for the frozen analysis plan.

This module deliberately has no dependency on production result schemas.  It
operates on small typed records so that a result-table adapter can be checked
against the frozen rules without also validating the implementation that made
the table.  All intervals here are descriptive finite-design summaries; no
p-values or population-prevalence interpretation are provided.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Hashable, Iterable, Sequence
from dataclasses import asdict, dataclass
from enum import StrEnum
from math import sqrt
from typing import Literal

import numpy as np

BOOTSTRAP_DRAWS = 5_000
BOOTSTRAP_SEED = 13_014
WILSON_Z_95 = 1.959963984540054

Estimand = Literal["mean", "median", "proportion"]


@dataclass(frozen=True)
class WilsonInterval:
    """A descriptive two-sided Wilson score interval."""

    numerator: int
    denominator: int
    confidence_level: float
    estimate: float
    lower: float
    upper: float

    def machine_record(self) -> dict[str, int | float]:
        return asdict(self)


@dataclass(frozen=True)
class ReversalCell:
    """One conclusion-comparison cell for an exact reversal fraction.

    A cell is excluded only when it is structurally non-evaluable (for
    example, an indeterminate/tied comparison by the frozen conclusion rule).
    Such an exclusion must retain its reason.  Execution failures are not an
    alternate denominator convention: callers must first classify whether the
    failed cell is structurally non-evaluable and record the reason.
    """

    cell_id: str
    reversal: bool | None
    structural_non_evaluable: bool = False
    exclusion_reason: str | None = None


@dataclass(frozen=True)
class ReversalSummary:
    """Exact reversal accounting, including retained structural exclusions."""

    numerator: int
    denominator: int
    total_cells: int
    structural_non_evaluable: int
    exclusions_by_reason: dict[str, int]
    fraction: float
    wilson_95: WilsonInterval | None

    def machine_record(self) -> dict[str, object]:
        result = asdict(self)
        if self.wilson_95 is not None:
            result["wilson_95"] = self.wilson_95.machine_record()
        return result


class CellClassification(StrEnum):
    SAFE = "safe"
    TIMING_SENSITIVE = "timing_sensitive"
    UNSAFE = "unsafe"


@dataclass(frozen=True)
class CellClassificationInput:
    """Inputs required for the prespecified engineering classification."""

    cell_id: str
    q95_absolute_shift: float
    median_isi: float
    metric_scale: float
    count_difference: bool = False
    unmatched_event: bool = False
    categorical_reversal: bool = False


@dataclass(frozen=True)
class ClassifiedCell:
    """Classification plus the threshold values and triggering reasons."""

    cell_id: str
    classification: CellClassification
    q95_absolute_shift: float
    isi_threshold: float
    metric_scale_threshold: float
    reasons: tuple[str, ...]

    def machine_record(self) -> dict[str, object]:
        result = asdict(self)
        result["classification"] = self.classification.value
        result["reasons"] = list(self.reasons)
        return result


@dataclass(frozen=True)
class UnitEstimate:
    """One trajectory/regime analysis unit, assigned to a frozen stratum."""

    trajectory_id: str
    regime_id: str
    model_id: str
    stratum: str
    value: float


@dataclass(frozen=True)
class BootstrapInterval:
    """Deterministic stratified bootstrap percentile interval."""

    estimand: Estimand
    point_estimate: float
    lower: float
    upper: float
    draws: int
    seed: int
    resampling_unit: str
    strata: tuple[str, ...]
    units_per_stratum: dict[str, int]

    def machine_record(self) -> dict[str, object]:
        result = asdict(self)
        result["strata"] = list(self.strata)
        return result


@dataclass(frozen=True)
class LeaveOneModelOutSummary:
    """Descriptive sensitivity summary after omitting one named model."""

    omitted_model: str
    estimand: Estimand
    estimate: float
    units_retained: int

    def machine_record(self) -> dict[str, object]:
        return asdict(self)


def wilson_interval(
    numerator: int, denominator: int, confidence_level: float = 0.95
) -> WilsonInterval:
    """Compute a Wilson score interval from the exact numerator/denominator.

    The frozen plan uses the conventional two-sided 95% interval.  Other
    confidence levels are rejected so callers cannot silently change the plan.
    """

    _validate_count(numerator, "numerator")
    _validate_count(denominator, "denominator")
    if denominator == 0:
        raise ValueError("denominator must be positive")
    if numerator > denominator:
        raise ValueError("numerator cannot exceed denominator")
    if confidence_level != 0.95:
        raise ValueError("only the frozen 95% Wilson interval is supported")

    proportion = numerator / denominator
    z_squared = WILSON_Z_95**2
    center = (proportion + z_squared / (2 * denominator)) / (
        1 + z_squared / denominator
    )
    half_width = (
        WILSON_Z_95
        * sqrt(
            proportion * (1 - proportion) / denominator
            + z_squared / (4 * denominator**2)
        )
        / (1 + z_squared / denominator)
    )
    return WilsonInterval(
        numerator=numerator,
        denominator=denominator,
        confidence_level=confidence_level,
        estimate=proportion,
        lower=max(0.0, center - half_width),
        upper=min(1.0, center + half_width),
    )


def summarize_reversals(cells: Sequence[ReversalCell]) -> ReversalSummary:
    """Return exact reversal counts, excluding only documented structural cells."""

    if not cells:
        raise ValueError("at least one reversal cell is required")
    _require_unique((cell.cell_id for cell in cells), "cell_id")

    numerator = 0
    denominator = 0
    exclusions: Counter[str] = Counter()
    for cell in cells:
        if cell.structural_non_evaluable:
            if cell.reversal is not None:
                raise ValueError("structurally non-evaluable cells must have reversal=None")
            if not cell.exclusion_reason or not cell.exclusion_reason.strip():
                raise ValueError("structurally non-evaluable cells require an exclusion_reason")
            exclusions[cell.exclusion_reason] += 1
            continue
        if cell.exclusion_reason is not None:
            raise ValueError("evaluable cells cannot carry an exclusion_reason")
        if not isinstance(cell.reversal, bool):
            raise ValueError("evaluable cells require a boolean reversal value")
        denominator += 1
        numerator += int(cell.reversal)

    return ReversalSummary(
        numerator=numerator,
        denominator=denominator,
        total_cells=len(cells),
        structural_non_evaluable=sum(exclusions.values()),
        exclusions_by_reason=dict(sorted(exclusions.items())),
        fraction=numerator / denominator if denominator else float("nan"),
        wilson_95=wilson_interval(numerator, denominator) if denominator else None,
    )


def classify_cell(cell: CellClassificationInput) -> ClassifiedCell:
    """Apply the frozen safe/timing-sensitive/unsafe priority rule exactly."""

    _validate_nonnegative_finite(cell.q95_absolute_shift, "q95_absolute_shift")
    _validate_positive_finite(cell.median_isi, "median_isi")
    _validate_positive_finite(cell.metric_scale, "metric_scale")
    if not cell.cell_id:
        raise ValueError("cell_id must be non-empty")

    isi_threshold = 0.01 * cell.median_isi
    metric_threshold = 0.10 * cell.metric_scale
    unsafe_reasons = tuple(
        reason
        for present, reason in (
            (cell.count_difference, "count_difference"),
            (cell.unmatched_event, "unmatched_event"),
            (cell.categorical_reversal, "categorical_reversal"),
        )
        if present
    )
    if unsafe_reasons:
        classification = CellClassification.UNSAFE
        reasons = unsafe_reasons
    else:
        timing_reasons = tuple(
            reason
            for exceeds, reason in (
                (cell.q95_absolute_shift > isi_threshold, "q95_exceeds_1pct_median_isi"),
                (cell.q95_absolute_shift > metric_threshold, "q95_exceeds_10pct_metric_scale"),
            )
            if exceeds
        )
        classification = (
            CellClassification.TIMING_SENSITIVE if timing_reasons else CellClassification.SAFE
        )
        reasons = timing_reasons
    return ClassifiedCell(
        cell_id=cell.cell_id,
        classification=classification,
        q95_absolute_shift=cell.q95_absolute_shift,
        isi_threshold=isi_threshold,
        metric_scale_threshold=metric_threshold,
        reasons=reasons,
    )


def stratified_bootstrap(
    units: Sequence[UnitEstimate],
    estimand: Estimand,
    *,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> BootstrapInterval:
    """Bootstrap an explicit estimand by resampling trajectory/regime units.

    Units are resampled with replacement within ``stratum``.  The supplied
    record is one trajectory/regime unit; individual events, phases, samples,
    or convention-pair rows must not be passed as independent units.
    """

    _validate_units(units)
    if draws != BOOTSTRAP_DRAWS:
        raise ValueError(f"draws must equal frozen value {BOOTSTRAP_DRAWS}")
    if seed != BOOTSTRAP_SEED:
        raise ValueError(f"seed must equal frozen value {BOOTSTRAP_SEED}")
    if estimand not in {"mean", "median", "proportion"}:
        raise ValueError(f"unsupported estimand: {estimand}")
    grouped: dict[str, list[UnitEstimate]] = {}
    sorted_units = sorted(
        units,
        key=lambda item: (item.stratum, item.model_id, item.regime_id, item.trajectory_id),
    )
    values = np.array([unit.value for unit in sorted_units], dtype=float)
    _validate_estimand_values(values, estimand)
    for unit in sorted_units:
        grouped.setdefault(unit.stratum, []).append(unit)
    ordered_strata = tuple(sorted(grouped))
    rng = np.random.default_rng(seed)
    replicate_estimates = np.empty(draws, dtype=float)
    arrays = [
        np.array([unit.value for unit in grouped[stratum]], dtype=float)
        for stratum in ordered_strata
    ]
    for draw in range(draws):
        sampled = np.concatenate(
            [
                values_in_stratum[
                    rng.integers(0, len(values_in_stratum), len(values_in_stratum))
                ]
                for values_in_stratum in arrays
            ]
        )
        replicate_estimates[draw] = _estimate(sampled, estimand)

    return BootstrapInterval(
        estimand=estimand,
        point_estimate=_estimate(values, estimand),
        lower=float(np.quantile(replicate_estimates, 0.025, method="linear")),
        upper=float(np.quantile(replicate_estimates, 0.975, method="linear")),
        draws=draws,
        seed=seed,
        resampling_unit="trajectory_regime_unit",
        strata=ordered_strata,
        units_per_stratum={stratum: len(grouped[stratum]) for stratum in ordered_strata},
    )


def leave_one_model_out(
    units: Sequence[UnitEstimate], estimand: Estimand
) -> tuple[LeaveOneModelOutSummary, ...]:
    """Return one finite-design descriptive summary for every omitted model."""

    _validate_units(units)
    if estimand not in {"mean", "median", "proportion"}:
        raise ValueError(f"unsupported estimand: {estimand}")
    models = sorted({unit.model_id for unit in units})
    if len(models) < 2:
        raise ValueError("leave-one-model-out requires at least two models")
    summaries: list[LeaveOneModelOutSummary] = []
    for model in models:
        retained = np.array(
            [unit.value for unit in units if unit.model_id != model], dtype=float
        )
        _validate_estimand_values(retained, estimand)
        summaries.append(
            LeaveOneModelOutSummary(
                omitted_model=model,
                estimand=estimand,
                estimate=_estimate(retained, estimand),
                units_retained=len(retained),
            )
        )
    return tuple(summaries)


def _estimate(values: np.ndarray, estimand: Estimand) -> float:
    if estimand == "mean":
        return float(np.mean(values))
    if estimand == "median":
        return float(np.median(values))
    return float(np.mean(values))


def _validate_units(units: Sequence[UnitEstimate]) -> None:
    if not units:
        raise ValueError("at least one trajectory/regime unit is required")
    keys = []
    for unit in units:
        if not all((unit.trajectory_id, unit.regime_id, unit.model_id, unit.stratum)):
            raise ValueError(
                "trajectory_id, regime_id, model_id, and stratum must be non-empty"
            )
        _validate_finite(unit.value, "unit value")
        keys.append((unit.trajectory_id, unit.regime_id, unit.model_id, unit.stratum))
    _require_unique(keys, "trajectory/regime unit key")


def _validate_estimand_values(values: np.ndarray, estimand: Estimand) -> None:
    if estimand == "proportion" and not np.all(np.isin(values, [0.0, 1.0])):
        raise ValueError("proportion estimand requires values encoded as exactly 0 or 1")


def _validate_count(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")


def _validate_finite(value: float, name: str) -> None:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not np.isfinite(value):
        raise ValueError(f"{name} must be finite")


def _validate_nonnegative_finite(value: float, name: str) -> None:
    _validate_finite(value, name)
    if value < 0:
        raise ValueError(f"{name} must be non-negative")


def _validate_positive_finite(value: float, name: str) -> None:
    _validate_finite(value, name)
    if value <= 0:
        raise ValueError(f"{name} must be positive")


def _require_unique(values: Iterable[Hashable], label: str) -> None:
    collected = list(values)
    if len(set(collected)) != len(collected):
        raise ValueError(f"duplicate {label}")
