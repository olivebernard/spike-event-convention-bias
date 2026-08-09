from __future__ import annotations

from copy import deepcopy

import pytest

from validation.compare_guarded_phase_implementations import (
    INDEPENDENT_DIR,
    PRIMARY_DIR,
    CrossImplementationError,
    _require_identical,
    compare,
)


def test_projection_comparison_rejects_a_record_difference() -> None:
    key = ("cell", "point", 1.0, 0.0, "event")
    primary = {key: {"event_times": [1.0, 2.0]}}
    independent = deepcopy(primary)
    independent[key]["event_times"][1] = 2.1
    with pytest.raises(CrossImplementationError, match="record mismatch"):
        _require_identical("event-set", primary, independent)


def test_archived_guarded_implementations_agree_exactly() -> None:
    result, inputs = compare(PRIMARY_DIR, INDEPENDENT_DIR)
    assert result["status"] == "PASS"
    assert result["event_sets"]["records_compared"] == 5_376
    assert result["pair_records"]["records_compared"] == 18_816
    assert result["summaries"]["base_rows_changing_category"] == 38
    assert result["summaries"]["mismatches"] == 0
    assert len(inputs) == 6
