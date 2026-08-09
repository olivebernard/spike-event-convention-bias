from __future__ import annotations

import csv
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path

from validation import numerical_boundary_sensitivity as audit

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = (
    ROOT
    / "results"
    / "exploratory"
    / "numerical-boundary-confirmatory"
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json(name: str) -> dict[str, object]:
    return json.loads((ARTIFACT_DIR / name).read_text(encoding="utf-8"))


def _csv(name: str) -> list[dict[str, str]]:
    with (ARTIFACT_DIR / name).open(
        encoding="utf-8", newline=""
    ) as handle:
        return list(csv.DictReader(handle))


def test_outward_interval_primitives_and_exact_linear_q95() -> None:
    stored = audit._stored_interval(1.0)
    assert stored.lower == math.nextafter(1.0, -math.inf)
    assert stored.upper == math.nextafter(1.0, math.inf)

    left = audit._stored_interval(28.125)
    right = audit._stored_interval(28.2)
    distance = audit._outward_abs(audit._outward_subtract(right, left))
    scale = audit._outward_multiply(
        audit._exact_fraction_interval(Fraction(1, 10)),
        audit._stored_interval(0.75),
    )
    normalized = audit._outward_divide(distance, scale)
    assert distance.lower < 0.075 < distance.upper
    assert scale.lower < 0.075 < scale.upper
    assert normalized.lower < 1.0 < normalized.upper

    values = [
        audit._stored_interval(0.05),
        audit._stored_interval(0.10),
        audit._stored_interval(0.20),
    ]
    q95 = audit._linear_percentile_interval(values, Fraction(95, 100))
    assert q95.lower < 0.19 < q95.upper


def test_analytic_equality_fixtures_choose_the_policy_equality_side() -> None:
    reference = audit._stored_interval(20.0)
    q95 = audit._linear_percentile_interval(
        [
            audit._outward_abs(
                audit._outward_subtract(
                    audit._stored_interval(9.25000000000002),
                    audit._stored_interval(9.35),
                )
            ),
            audit._outward_abs(
                audit._outward_subtract(
                    audit._stored_interval(29.250000000000025),
                    audit._stored_interval(29.35),
                )
            ),
            audit._outward_abs(
                audit._outward_subtract(
                    audit._stored_interval(49.24999999999999),
                    audit._stored_interval(49.35),
                )
            ),
        ],
        Fraction(95, 100),
    )
    assert (
        audit._interval_classification(
            q95=q95,
            unmatched_events=0,
            left_count=3,
            right_count=3,
            reference_isi=reference,
        )
        == "safe"
    )

    match = audit._interval_match(
        [28.125],
        [28.2],
        reference_isi=audit._stored_interval(0.75),
        stored_reference_isi=0.75,
    )
    assert match.matched_pairs == 0
    assert match.unmatched_fraction == 1.0
    assert len(match.forbidden_nominal_substitutions) == 1
    assert (
        match.forbidden_nominal_substitutions[0].normalized_cost.lower
        < 1.0
        < match.forbidden_nominal_substitutions[0].normalized_cost.upper
    )


def test_artifact_is_deterministic_checksum_bound_and_post_hoc() -> None:
    manifest = _json("manifest.json")
    summary = _json("summary.json")
    assert manifest["artifact_status"] == "POST_HOC_NUMERICAL_AUDIT"
    assert manifest["post_hoc"] is True
    assert manifest["deterministic"] is True
    assert summary["post_hoc"] is True
    assert "Prospective policy for future runs" in summary["rule"][
        "prospective_policy"
    ]

    generator = manifest["generator"]
    assert generator["sha256"] == _sha256(ROOT / generator["path"])
    for name, expected in manifest["output_checksums"].items():
        assert expected == _sha256(ARTIFACT_DIR / name)


def test_complete_design_partitions_and_canonical_primary_are_exact() -> None:
    summary = _json("summary.json")
    complete = summary["complete_design"]
    assert complete["executed_primary_partition"] == {
        "safe": 571,
        "timing_sensitive": 2836,
        "unsafe": 581,
        "non_evaluable": 212,
    }
    assert complete["interval_primary_partition"] == {
        "safe": 575,
        "timing_sensitive": 2832,
        "unsafe": 581,
        "non_evaluable": 212,
    }
    assert complete["executed_to_interval_transitions"] == {
        "timing_sensitive->safe": 4
    }

    tighter = summary["tighter_matcher"]
    assert tighter["executed_partition"] == {
        "safe": 571,
        "timing_sensitive": 2571,
        "unsafe": 846,
        "non_evaluable": 212,
    }
    assert tighter["interval_partition"] == {
        "safe": 575,
        "timing_sensitive": 2566,
        "unsafe": 847,
        "non_evaluable": 212,
    }
    assert tighter["interval_primary_vs_tighter_changed_rows"] == 266
    assert tighter["interval_primary_vs_tighter_transitions"] == {
        "timing_sensitive->unsafe": 266
    }
    canonical = summary["canonical_primary_invariance"]
    assert canonical["changed_rows"] == 0
    assert canonical["unchanged"] is True
    assert canonical["executed_partition"] == canonical["interval_partition"]


def test_exact_timing_and_matcher_boundary_rows_are_exposed() -> None:
    timing = _csv("timing_boundary_rows.csv")
    assert {
        (row["cell_id"], row["stratum_id"], row["pair_id"])
        for row in timing
    } == {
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
    assert len(timing) == 4
    for row in timing:
        assert row["transition"] == "timing_sensitive->safe"
        assert row["overlap_resolved_to_equality_side"] == "true"
        assert float(row["q95_interval_lower"]) <= float(
            row["metric_threshold_interval_upper"]
        )

    matcher = _csv("matcher_boundary_rows.csv")
    assert len(matcher) == 1
    row = matcher[0]
    assert (
        row["cell_id"],
        row["stratum_id"],
        row["pair_id"],
    ) == (
        "analytic:close_doublet",
        "point:0.025",
        "vth_mid_grid__vs__vpeak_quadratic",
    )
    assert row["transition"] == "timing_sensitive->unsafe"
    assert row["executed_substitution_allowed"] == "true"
    assert row["interval_substitution_allowed"] == "false"
    assert float(row["absolute_distance_interval_upper"]) >= float(
        row["matching_scale_interval_lower"]
    )
    assert (
        float(row["normalized_cost_interval_lower"])
        < 1.0
        < float(row["normalized_cost_interval_upper"])
    )
