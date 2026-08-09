import numpy as np

from spikebias.cli import smoke_checks
from spikebias.controls import analytic_controls, exact_upcrossing
from spikebias.events import CONVENTION_IDS, calibrate_derivative_threshold, detect_events


def test_all_eight_conventions_recover_transverse_events() -> None:
    trajectory = analytic_controls()["transverse"].trajectory
    derivative_level = calibrate_derivative_threshold(trajectory)
    results = [
        detect_events(
            trajectory,
            convention,
            derivative_threshold=derivative_level,
            merge_window=0.0,
        )
        for convention in CONVENTION_IDS
    ]
    assert [len(result.events) for result in results] == [3] * 8
    np.testing.assert_allclose(
        results[1].times[0], exact_upcrossing(8.0, 2.0, 0.0), atol=1e-9
    )


def test_grazing_and_close_doublet_boundary_semantics() -> None:
    controls = analytic_controls()
    grazing = controls["grazing"].trajectory
    assert len(detect_events(grazing, "vth_low_root").events) == 1
    assert len(detect_events(grazing, "vth_mid_root").events) == 0
    assert len(detect_events(grazing, "vth_mid_grid").events) == 1
    assert len(detect_events(grazing, "vth_mid_linear").events) == 1
    assert len(detect_events(grazing, "vpeak_quadratic").events) == 1

    doublet = controls["close_doublet"].trajectory
    unmerged = detect_events(doublet, "vpeak_quadratic", merge_window=0.0)
    merged = detect_events(doublet, "vpeak_quadratic", merge_window=1.0)
    assert len(unmerged.events) == 2
    assert len(merged.events) == 1
    assert len(merged.suppressed) == 1
    assert merged.suppressed[0].reason == "merge_window"


def test_metadata_has_exact_frozen_top_level_fields() -> None:
    trajectory = analytic_controls()["transverse"].trajectory
    result = detect_events(trajectory, "vth_mid_root", merge_window=1.0)
    assert set(result.metadata) == {
        "event_definition",
        "threshold_and_direction",
        "localization",
        "output_grid",
        "merge_rule",
        "burst_rule",
        "timestamp_convention",
        "uncertainty_or_tolerance",
    }
    assert result.metadata["merge_rule"]["representative"] == "earliest_predicate_event"


def test_full_smoke_positive_controls() -> None:
    result = smoke_checks()
    assert result["status"] == "ok"
    assert result["prc_classes"] == ["type_i", "type_ii"]
    assert result["synthetic_pair_ranking_reversal"] is True
