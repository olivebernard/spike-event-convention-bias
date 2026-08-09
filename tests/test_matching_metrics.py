import numpy as np
import pytest

from spikebias.matching import match_events
from spikebias.metrics import (
    burst_label_change,
    classify_cell,
    classify_prc,
    conclusion_reversal,
    count_metrics,
    phase_locking,
    phase_resolved_prc_difference,
    synchrony_ranking_reversal,
    timing_metrics,
    van_rossum_distance,
)


def test_dp_rejects_substitution_at_gap_cost() -> None:
    left = np.array([0.0, 10.0, 20.0])
    # scale is 2.5; a 2.5 shift is exactly the forbidden cost-one boundary.
    result = match_events(left, [2.5, 10.0, 20.0], reference_median_isi=10.0)
    assert len(result.matched) == 2
    assert sum(row.status == "unmatched" for row in result.ledger) == 2
    assert result.unmatched_fraction == pytest.approx(1 / 3)


def test_timing_count_burst_and_phase_metrics() -> None:
    left = np.array([1.0, 11.0, 21.0, 31.0])
    right = left + 0.5
    match = match_events(left, right, reference_median_isi=10.0)
    timing = timing_metrics(match)
    assert timing.signed_shifts == pytest.approx(np.full(4, 0.5))
    assert timing.normalized_shifts == pytest.approx(np.full(4, 0.05))
    counts = count_metrics(left, right, observation_duration=40.0)
    assert counts.count_change == 0
    assert counts.rate_change == 0
    assert burst_label_change(
        left, right, max_within_burst_isi=12.0, reference_median_isi=10.0
    ) == 0
    locking = phase_locking(left, right, reference_isi=10.0)
    assert locking.magnitude == pytest.approx(1.0)
    assert locking.mean_lag_radians == pytest.approx(np.pi / 10)


def test_identical_train_negative_control() -> None:
    events = np.array([1.0, 11.0, 21.0, 31.0])
    match = match_events(events, events, reference_median_isi=10.0)
    timing = timing_metrics(match)
    locking = phase_locking(events, events, reference_isi=10.0)

    assert timing.signed_shifts == pytest.approx(np.zeros(4))
    assert timing.unmatched_fraction == 0.0
    assert van_rossum_distance(events, events, tau=1.0) == pytest.approx(0.0)
    assert locking.magnitude == pytest.approx(1.0)
    assert locking.mean_lag_radians == pytest.approx(0.0)


def test_burst_comparison_is_invariant_to_local_cluster_numbering() -> None:
    # The right train has an entirely unmatched early burst, so the later
    # matched burst is cluster 0 on the left and cluster 1 on the right.
    # Binary membership agrees for every matched event.
    left = np.array([10.0, 11.0, 12.0])
    right = np.array([0.0, 1.0, 2.0, 10.0, 11.0, 12.0])
    assert (
        burst_label_change(
            left,
            right,
            max_within_burst_isi=1.1,
            reference_median_isi=10.0,
        )
        == 0.0
    )


def test_van_rossum_prc_and_reversal_rules() -> None:
    events = np.array([1.0, 10.0, 20.0])
    assert van_rossum_distance(events, events, tau=1.0) == pytest.approx(0.0)
    assert van_rossum_distance(events, events + 0.5, tau=1.0) > 0
    assert classify_prc([0.0, 0.2], error_budget=0.01) == "type_i"
    assert classify_prc([-0.2, 0.2], error_budget=0.01) == "type_ii"
    assert classify_prc([0.0, 0.005], error_budget=0.01) == "indeterminate"
    assert conclusion_reversal("type_i", "type_ii")
    assert not conclusion_reversal("type_i", "indeterminate")
    difference = phase_resolved_prc_difference(
        [0.0, 0.5], [0.1, 0.2], [-0.1, 0.2], error_budget=0.01
    )
    assert difference.reversal
    assert synchrony_ranking_reversal((2.0, 1.0), (1.0, 2.0), tie_budget=0.1)


def test_cell_classification_order() -> None:
    assert (
        classify_cell(
            unmatched_fraction=0.1,
            categorical_reversal=False,
            percentile95_absolute_shift=0.0,
            median_reference_isi=10.0,
            metric_time_scale=1.0,
        )
        == "unsafe"
    )
    assert (
        classify_cell(
            unmatched_fraction=0.0,
            categorical_reversal=False,
            percentile95_absolute_shift=0.11,
            median_reference_isi=10.0,
            metric_time_scale=1.0,
        )
        == "timing-sensitive"
    )
