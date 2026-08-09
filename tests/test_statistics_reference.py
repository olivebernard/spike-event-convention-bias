"""Tests for the independent frozen statistical reference calculations."""

from __future__ import annotations

import math

import pytest

from validation.statistics_reference import (
    BOOTSTRAP_DRAWS,
    BOOTSTRAP_SEED,
    CellClassification,
    CellClassificationInput,
    ReversalCell,
    UnitEstimate,
    classify_cell,
    leave_one_model_out,
    stratified_bootstrap,
    summarize_reversals,
    wilson_interval,
)


def _units() -> list[UnitEstimate]:
    return [
        UnitEstimate("t1", "r1", "hh", "smooth", 0.0),
        UnitEstimate("t2", "r2", "hh", "smooth", 1.0),
        UnitEstimate("t3", "r1", "ml", "smooth", 0.0),
        UnitEstimate("t4", "r2", "ml", "sharp", 1.0),
        UnitEstimate("t5", "r1", "hr", "burst", 1.0),
        UnitEstimate("t6", "r2", "hr", "burst", 0.0),
    ]


def test_wilson_interval_hand_computable_cases() -> None:
    zero = wilson_interval(0, 10)
    half = wilson_interval(5, 10)

    assert zero.estimate == 0.0
    assert zero.lower == 0.0
    assert zero.upper == pytest.approx(0.2775328, abs=1e-7)
    assert half.estimate == 0.5
    assert half.lower == pytest.approx(0.2365931, abs=1e-7)
    assert half.upper == pytest.approx(0.7634069, abs=1e-7)


def test_reversal_denominator_excludes_only_documented_structural_cells() -> None:
    summary = summarize_reversals(
        [
            ReversalCell("a", True),
            ReversalCell("b", False),
            ReversalCell("c", None, True, "indeterminate_prc_class"),
            ReversalCell("d", None, True, "propagated_tie"),
        ]
    )

    assert (summary.numerator, summary.denominator, summary.total_cells) == (1, 2, 4)
    assert summary.structural_non_evaluable == 2
    assert summary.exclusions_by_reason == {"indeterminate_prc_class": 1, "propagated_tie": 1}
    assert summary.fraction == 0.5
    assert summary.wilson_95 is not None
    assert summary.wilson_95.denominator == 2


@pytest.mark.parametrize(
    "cell",
    [
        ReversalCell("a", None),
        ReversalCell("a", True, True, "tie"),
        ReversalCell("a", None, True),
        ReversalCell("a", False, False, "not_allowed"),
    ],
)
def test_reversal_accounting_rejects_invalid_records(cell: ReversalCell) -> None:
    with pytest.raises(ValueError):
        summarize_reversals([cell])


def test_classification_priority_and_threshold_boundaries() -> None:
    base = dict(cell_id="c", median_isi=100.0, metric_scale=20.0)
    assert (
        classify_cell(CellClassificationInput(q95_absolute_shift=1.0, **base)).classification
        is CellClassification.SAFE
    )
    timing = classify_cell(CellClassificationInput(q95_absolute_shift=1.000001, **base))
    assert timing.classification is CellClassification.TIMING_SENSITIVE
    assert timing.reasons == ("q95_exceeds_1pct_median_isi",)

    unsafe = classify_cell(
        CellClassificationInput(q95_absolute_shift=0.0, unmatched_event=True, **base)
    )
    assert unsafe.classification is CellClassification.UNSAFE
    assert unsafe.reasons == ("unmatched_event",)

    # The metric-scale rule is independently active and uses strict exceedance.
    metric_base = dict(cell_id="m", median_isi=1_000.0, metric_scale=10.0)
    assert (
        classify_cell(
            CellClassificationInput(q95_absolute_shift=1.0, **metric_base)
        ).classification
        is CellClassification.SAFE
    )
    assert classify_cell(
        CellClassificationInput(q95_absolute_shift=1.000001, **metric_base)
    ).classification is CellClassification.TIMING_SENSITIVE


def test_bootstrap_is_deterministic_and_invariant_to_input_row_order() -> None:
    forward = stratified_bootstrap(_units(), "proportion")
    reverse = stratified_bootstrap(list(reversed(_units())), "proportion")

    assert forward == reverse
    assert forward.draws == BOOTSTRAP_DRAWS
    assert forward.seed == BOOTSTRAP_SEED
    assert forward.resampling_unit == "trajectory_regime_unit"
    assert forward.point_estimate == 0.5
    assert forward.strata == ("burst", "sharp", "smooth")


def test_leave_one_model_out_has_hand_computable_finite_design_summaries() -> None:
    summaries = leave_one_model_out(_units(), "proportion")
    values = {summary.omitted_model: summary for summary in summaries}

    assert tuple(values) == ("hh", "hr", "ml")
    assert values["hh"].estimate == pytest.approx(0.5)
    assert values["hr"].estimate == pytest.approx(0.5)
    assert values["ml"].estimate == pytest.approx(0.5)
    assert all(summary.units_retained == 4 for summary in summaries)


@pytest.mark.parametrize(
    "call",
    [
        lambda: wilson_interval(1, 0),
        lambda: wilson_interval(2, 1),
        lambda: summarize_reversals([]),
        lambda: stratified_bootstrap([], "mean"),
        lambda: stratified_bootstrap(_units(), "proportion", draws=100),
        lambda: stratified_bootstrap(_units(), "proportion", seed=1),
        lambda: stratified_bootstrap(
            [UnitEstimate("t", "r", "m", "s", 0.5)], "proportion"
        ),
        lambda: leave_one_model_out(
            [UnitEstimate("t", "r", "m", "s", 1.0)], "mean"
        ),
        lambda: classify_cell(CellClassificationInput("", 0.0, 1.0, 1.0)),
        lambda: classify_cell(CellClassificationInput("c", math.nan, 1.0, 1.0)),
    ],
)
def test_empty_or_invalid_input_is_rejected(call) -> None:
    with pytest.raises(ValueError):
        call()
