"""Independent A/B gate and post-remediation regression tests.

The assertions that exposed the original discrepancies remain ordinary,
xfail-free tests. They now guard the adjudicated Gate-2 semantics.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml

from spikebias.events import CONVENTION_IDS, DetectedEvent, _merge
from spikebias.matching import match_events
from spikebias.runner import read_manifest, run_bounded
from validation.cross_compare import (
    burst_label_comparison,
    compare_analytic_controls,
    derivative_cycle_comparisons,
    derive_analytic_tolerance,
    dp_case_comparisons,
    metric_comparisons,
    model_initial_states,
    model_rhs_comparisons,
    model_trajectory_comparisons,
    randomized_waveform_comparisons,
)
from validation.independent_impl import match_events_dp, merge_events


def test_tolerance_is_exactly_derived_from_all_frozen_terms() -> None:
    budget = derive_analytic_tolerance()
    assert budget.analytic_error > 0.0
    assert budget.refinement_change > 0.0
    assert budget.implementation_discrepancy > 0.0
    assert budget.tolerance == 3.0 * max(
        budget.analytic_error,
        budget.refinement_change,
        budget.implementation_discrepancy,
    )


def test_nongrazing_canonical_analytic_conventions_agree() -> None:
    comparisons = compare_analytic_controls()
    failures = [
        comparison.name
        for comparison in comparisons
        if not comparison.passed and not comparison.name.startswith("grazing:")
    ]
    assert failures == []


def test_grazing_sampled_crossing_semantics_agree() -> None:
    """Mutation: an exact sample touches the threshold but never exceeds it."""

    comparisons = {comparison.name: comparison for comparison in compare_analytic_controls()}
    affected = (
        comparisons["grazing:vth_mid_grid"],
        comparisons["grazing:vth_mid_linear"],
    )
    # Regression: the adjudicated sampled predicate counts the right-equal
    # sample even when the continuous waveform only touches the threshold.
    assert all(comparison.passed for comparison in affected)


def test_deterministic_random_waveform_controls_agree() -> None:
    comparisons = randomized_waveform_comparisons()
    assert [comparison.name for comparison in comparisons if not comparison.passed] == []


def test_dp_ledgers_agree_for_matches_ties_gaps_and_boundaries() -> None:
    assert dp_case_comparisons() == {
        "ordinary": True,
        "gaps": True,
        "gap_boundary": True,
        "tie": True,
        "empty_left": True,
        "empty_right": True,
    }


def test_dp_permutation_contracts_are_explicit() -> None:
    """Mutation: clean-room sorts permutations; production rejects them."""

    left = [20.0, 0.0, 10.0]
    right = [9.8, 20.1, 0.2]
    permuted = match_events_dp(left, right, cost_scale=2.5)
    canonical = match_events_dp(sorted(left), sorted(right), cost_scale=2.5)
    assert sorted(item[2] for item in permuted.matches) == pytest.approx(
        sorted(item[2] for item in canonical.matches)
    )
    with pytest.raises(ValueError, match="increase strictly"):
        match_events(
            left,
            right,
            reference_median_isi=10.0,
        )


def test_merge_boundary_and_permutation_metamorphics() -> None:
    """A separation equal to the window is retained on both valid domains."""

    independent = merge_events([2.0, 0.0, 1.0], 1.0)
    assert independent.times.tolist() == [0.0, 1.0, 2.0]
    production, suppressed = _merge(
        [
            DetectedEvent(float(time), "mutation", index)
            for index, time in enumerate([0.0, 1.0, 2.0])
        ],
        1.0,
    )
    assert [event.time for event in production] == [0.0, 1.0, 2.0]
    assert suppressed == ()


def test_van_rossum_phase_locking_and_prc_classes_agree() -> None:
    comparison = metric_comparisons()
    scale = np.finfo(float).eps
    assert comparison["van_rossum_error"] <= 8.0 * scale
    assert comparison["phase_magnitude_error"] <= scale
    assert comparison["phase_lag_error"] <= scale
    assert comparison["prc_production"] == comparison["prc_independent"] == "type_ii"
    assert comparison["van_rossum_translation_invariant"] is True


def test_shape_only_prc_consumes_configured_phase_count_and_error_budget(
    tmp_path: Path,
) -> None:
    repository = Path(__file__).parents[1]
    config_root = tmp_path / "repository"
    config_directory = config_root / "configs"
    config_directory.mkdir(parents=True)
    for name in (
        "models.yaml",
        "conventions.yaml",
        "analytic_controls.yaml",
        "event_metadata.schema.json",
    ):
        shutil.copy2(repository / "configs" / name, config_directory / name)
    shutil.copy2(repository / "uv.lock", config_root / "uv.lock")
    phase_count = 20
    error_budget = 0.075
    config = {
        "schema_version": 1,
        "run_kind": "pilot",
        "master_seed": 13013,
        "models": {"analytic": ["shape_only_prc"]},
        "conventions": list(CONVENTION_IDS),
        "sample_intervals_physical_ms": [],
        "sample_intervals_model_time": [],
        "sample_modes": [],
        "prc_phases": phase_count,
        "prc_error_budget": error_budget,
        "bootstrap_draws": 10,
        "burst_cutoff_isi_fraction": 0.5,
        "burst_min_spikes": 3,
    }
    config_path = config_directory / "prc.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    manifest_path = run_bounded(config_path, output_root=tmp_path / "results")
    manifest = read_manifest(manifest_path)
    artifact = manifest_path.parent / manifest["cell_ledger"][0]["artifact_path"]
    result = json.loads(artifact.read_text(encoding="utf-8"))
    assert result["phase_count"] == phase_count
    assert len(result["phase"]) == phase_count
    assert result["error_budget"] == error_budget
    assert result["comparison"]["left_type"] == "type_i"
    assert result["comparison"]["right_type"] == "type_ii"
    assert result["comparison"]["reversal"] is True


def test_burst_label_vectors_agree_at_cutoff_and_for_singletons() -> None:
    production, independent = burst_label_comparison()
    # Regression: both paths require three spikes and label shorter groups -1.
    np.testing.assert_array_equal(production, independent)


@pytest.mark.parametrize(
    "comparison",
    derivative_cycle_comparisons(),
    ids=lambda item: item.model,
)
def test_derivative_peak_is_in_its_own_voltage_peak_cycle(comparison) -> None:
    """HH/Izh mutation check: reject the superseded one-cycle-lag anchoring."""

    assert comparison.passed
    assert comparison.production_count == comparison.voltage_peak_count
    assert comparison.independent_count == comparison.voltage_peak_count
    assert comparison.legacy_middle_threshold_cycle_ordered is False


@pytest.mark.parametrize(
    "comparison",
    model_rhs_comparisons(),
    ids=lambda item: item.model,
)
def test_production_rhs_agrees_with_independent_equations(comparison) -> None:
    assert comparison.maximum_error <= comparison.tolerance


@pytest.mark.parametrize(
    ("model", "states"),
    model_initial_states().items(),
)
def test_model_default_initial_states_agree(model, states) -> None:
    production, independent = states
    # Initial conditions are exact configuration choices, so solver-error
    # tolerance is inapplicable.
    np.testing.assert_array_equal(
        production,
        independent,
        err_msg=f"{model} default initial state differs",
    )


@pytest.mark.parametrize(
    "comparison",
    model_trajectory_comparisons(),
    ids=lambda item: item.model,
)
def test_short_trajectories_and_event_counts_agree_under_rk4_refinement(
    comparison,
) -> None:
    assert comparison.maximum_final_state_error <= comparison.tolerance
    assert comparison.production_event_count == comparison.independent_event_count
    if comparison.reset_time_error is not None:
        assert comparison.reset_refinement_change is not None
        assert comparison.reset_time_error <= 3.0 * comparison.reset_refinement_change
