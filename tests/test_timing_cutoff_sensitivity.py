from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
from copy import deepcopy
from decimal import Decimal
from pathlib import Path

from validation.timing_cutoff_sensitivity import (
    EXPECTED_TIMING_COUNTS,
    TimingCutoffAuditError,
    _precedence_classification,
    build_artifacts,
    load_canonical_ledger,
)

REPOSITORY = Path(__file__).resolve().parents[1]
RUN_ID = "confirmatory-20260729T231645.375807Z"
SCRIPT = REPOSITORY / "validation" / "timing_cutoff_sensitivity.py"
LEDGER = (
    REPOSITORY
    / "results"
    / "derived"
    / RUN_ID
    / "pairwise_comparisons.csv"
)
OUTPUT = REPOSITORY / "results" / "robustness" / "timing-cutoff-sensitivity"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _row(**overrides: str) -> dict[str, str]:
    row = {
        "unmatched_fraction": "0",
        "count_change": "0",
        "burst_label_change_fraction": "0",
        "matched_pairs": "4",
        "q95_normalized_isi": "0.01",
    }
    row.update(overrides)
    return row


def test_precedence_and_strict_cutoff_equality() -> None:
    cutoff = Decimal("0.01")
    assert (
        _precedence_classification(
            _row(
                unmatched_fraction="0.5",
                matched_pairs="0",
                q95_normalized_isi="",
            ),
            cutoff,
        )
        == "event_set_discordant"
    )
    assert (
        _precedence_classification(
            _row(matched_pairs="0", q95_normalized_isi=""), cutoff
        )
        == "non_evaluable"
    )
    assert (
        _precedence_classification(_row(q95_normalized_isi="0.0100001"), cutoff)
        == "timing_discordant"
    )
    assert (
        _precedence_classification(_row(q95_normalized_isi="0.01"), cutoff)
        == "within_tolerance"
    )


def test_immutable_ledger_reconciles_requested_counts_without_forcing() -> None:
    rows, _ = load_canonical_ledger(LEDGER)
    row_records, scope_records, summary = build_artifacts(rows)

    assert len(rows) == 2520
    assert len(row_records) == 12_600
    assert len(scope_records) == 10
    assert summary["audit_reconciliation"] == {
        "expected_timing_discordant": EXPECTED_TIMING_COUNTS,
        "mismatches": [],
        "passed": True,
    }
    assert [
        summary["scope_by_cutoff"]["dense"][cutoff]["timing_discordant"]
        for cutoff in ("0.005", "0.01", "0.02", "0.05", "0.10")
    ] == [124, 101, 68, 32, 9]
    assert [
        summary["scope_by_cutoff"]["sampled"][cutoff]["timing_discordant"]
        for cutoff in ("0.005", "0.01", "0.02", "0.05", "0.10")
    ] == [1585, 1366, 1000, 456, 120]


def test_expected_count_mismatch_is_diagnosed_not_forced() -> None:
    rows, _ = load_canonical_ledger(LEDGER)
    altered = deepcopy(EXPECTED_TIMING_COUNTS)
    altered["dense"]["0.005"] = 125
    _, _, summary = build_artifacts(rows, expected_timing_counts=altered)

    assert summary["scope_by_cutoff"]["dense"]["0.005"]["timing_discordant"] == 124
    assert summary["audit_reconciliation"]["passed"] is False
    assert summary["audit_reconciliation"]["mismatches"] == [
        {
            "scope": "dense",
            "normalized_q95_cutoff": "0.005",
            "expected_timing_discordant": 125,
            "observed_timing_discordant": 124,
            "difference": -1,
        }
    ]


def test_mutated_ledger_is_rejected_by_checksum(tmp_path: Path) -> None:
    mutated = tmp_path / "pairwise.csv"
    mutated.write_bytes(LEDGER.read_bytes() + b"\n")
    try:
        load_canonical_ledger(mutated)
    except TimingCutoffAuditError as exc:
        assert "checksum mismatch" in str(exc)
    else:
        raise AssertionError("mutated immutable ledger was accepted")


def test_archived_outputs_are_checksummed_and_deterministic(tmp_path: Path) -> None:
    output_dir = tmp_path / "timing cutoff audit"
    subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--write",
            "--output-dir",
            str(output_dir),
        ],
        cwd=REPOSITORY,
        check=True,
        capture_output=True,
        text=True,
    )

    for filename in ("row_classifications.csv", "scope_by_cutoff.csv", "summary.json"):
        assert (output_dir / filename).read_bytes() == (OUTPUT / filename).read_bytes()

    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["generator"] == {
        "path": "validation/timing_cutoff_sensitivity.py",
        "sha256": _sha256(SCRIPT),
    }
    for filename, expected in manifest["output_checksums"].items():
        assert _sha256(output_dir / filename) == expected

    with (output_dir / "scope_by_cutoff.csv").open(
        "r", encoding="utf-8", newline=""
    ) as handle:
        rows = list(csv.DictReader(handle))
    assert all(row["audit_count_matches"] == "true" for row in rows)

    subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--check",
            "--output-dir",
            str(output_dir),
        ],
        cwd=REPOSITORY,
        check=True,
        capture_output=True,
        text=True,
    )
