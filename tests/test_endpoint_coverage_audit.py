from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = ROOT / "results" / "validation" / "endpoint-coverage-confirmatory"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_endpoint_coverage_artifact_is_complete_and_checksum_bound() -> None:
    manifest = json.loads((ARTIFACT_DIR / "manifest.json").read_text(encoding="utf-8"))
    summary = json.loads((ARTIFACT_DIR / "summary.json").read_text(encoding="utf-8"))
    event_sets = ARTIFACT_DIR / "burst_event_sets.csv"

    assert manifest["artifact_status"] == "POST_CONFIRMATORY_ENDPOINT_COVERAGE_AUDIT"
    assert manifest["output_checksums"][event_sets.name] == _sha256(event_sets)
    assert manifest["output_checksums"]["summary.json"] == _sha256(
        ARTIFACT_DIR / "summary.json"
    )
    assert summary["event_set_coverage"] == {
        "event_sets_with_any_within_cutoff_isi": 0,
        "positive_burst_event_sets": 0,
        "total_primary_event_sets": 1200,
    }


def test_endpoint_coverage_discloses_matched_label_limitation() -> None:
    summary = json.loads((ARTIFACT_DIR / "summary.json").read_text(encoding="utf-8"))
    pair = summary["pair_metric_coverage"]
    assert pair["evaluable_matched_label_rows"] == 3595
    assert pair["unavailable_rows"] == 605
    assert pair["changed_rows"] == 0
    assert pair[
        "evaluable_rows_with_unmatched_events_excluded_from_label_fraction"
    ] == 188

    with (ARTIFACT_DIR / "burst_event_sets.csv").open(
        encoding="utf-8", newline=""
    ) as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1200
    assert not any(row["positive_burst"] == "true" for row in rows)
