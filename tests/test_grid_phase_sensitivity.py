from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest

REPOSITORY = Path(__file__).resolve().parents[1]
OUTPUT = REPOSITORY / "results" / "exploratory" / "grid-phase-confirmatory"
MANIFEST = OUTPUT / "manifest.json"
SUMMARY = OUTPUT / "summary.json"
PAIRWISE = OUTPUT / "grid_phase_pairwise.csv"
GENERATOR = REPOSITORY / "validation" / "grid_phase_sensitivity.py"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.skipif(not MANIFEST.is_file(), reason="requires archived grid-phase audit")
def test_grid_phase_artifact_is_checksummed_and_zero_phase_reproduces() -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))

    assert manifest["generator"] == {
        "path": "validation/grid_phase_sensitivity.py",
        "sha256": _sha256(GENERATOR),
    }
    for name, expected in manifest["output_checksums"].items():
        assert _sha256(OUTPUT / name) == expected
    assert summary["zero_phase_reproduction"] == {
        "pair_classifications_and_metrics_matched": 3920,
        "passed": True,
        "sampled_trajectory_checksums_matched": 140,
    }


@pytest.mark.skipif(not PAIRWISE.is_file(), reason="requires archived grid-phase audit")
def test_grid_phase_denominators_and_canonical_robustness() -> None:
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    with PAIRWISE.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == 31_360
    assert Counter(row["scope"] for row in rows) == {
        "canonical": 18_816,
        "analytic_control": 12_544,
    }
    assert summary["base_rows_changing_category"] == {
        "analytic_control": {"changed": 294, "total": 1568},
        "canonical": {"changed": 84, "total": 2352},
    }
    assert {
        record["count"]
        for record in summary["canonical_cells_with_event_set_discordance_by_phase"].values()
    } == {6}
    canonical_discordant_counts = [
        scopes["canonical"]["unsafe"]
        for scopes in summary["classification_counts_by_phase_and_scope"].values()
    ]
    assert min(canonical_discordant_counts) == 299
    assert max(canonical_discordant_counts) == 342
