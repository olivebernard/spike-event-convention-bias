"""PA-001B: post-confirmatory sensitivity to the normalized q95 cutoff.

This audit reclassifies the immutable canonical pairwise ledger at five
normalized q95 cutoffs.  Event-set discordance and zero-match
non-evaluability are reconstructed from row-level fields and take precedence
over timing.  The archived primary labels are neither edited nor used to
force the requested audit totals.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from spikebias.path_safety import prepare_empty_output_directory, write_new_bytes

ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "confirmatory-20260729T231645.375807Z"
DEFAULT_LEDGER = (
    ROOT / "results" / "derived" / RUN_ID / "pairwise_comparisons.csv"
)
DEFAULT_OUTPUT_DIR = ROOT / "results" / "robustness" / "timing-cutoff-sensitivity"
EXPECTED_LEDGER_SHA256 = "dd832a4d6909c9b6702e33caf42311adb86f9829be085c46cb0e8f81c40121ff"

CUTOFF_LABELS = ("0.005", "0.01", "0.02", "0.05", "0.10")
CANONICAL_MODELS = {
    "hindmarsh_rose",
    "hodgkin_huxley",
    "izhikevich",
    "morris_lecar",
}
EXPECTED_SCOPE_DENOMINATORS = {"dense": 168, "sampled": 2352}
EXPECTED_TIMING_COUNTS = {
    "dense": {
        "0.005": 124,
        "0.01": 101,
        "0.02": 68,
        "0.05": 32,
        "0.10": 9,
    },
    "sampled": {
        "0.005": 1585,
        "0.01": 1366,
        "0.02": 1000,
        "0.05": 456,
        "0.10": 120,
    },
}
CATEGORIES = (
    "within_tolerance",
    "timing_discordant",
    "event_set_discordant",
    "non_evaluable",
)

REQUIRED_COLUMNS = {
    "run_id",
    "cell_id",
    "model",
    "regime",
    "trajectory_checksum",
    "stratum_id",
    "stratum_type",
    "sample_mode",
    "sample_interval",
    "pair_id",
    "left_convention",
    "right_convention",
    "classification",
    "classification_reason",
    "q95_normalized_isi",
    "unmatched_fraction",
    "count_change",
    "burst_label_change_fraction",
    "matched_pairs",
}

ROW_COLUMNS = (
    "analysis_id",
    "artifact_status",
    "post_hoc",
    "run_id",
    "scope",
    "cell_id",
    "model",
    "regime",
    "trajectory_checksum",
    "stratum_id",
    "stratum_type",
    "sample_mode",
    "sample_interval",
    "pair_id",
    "left_convention",
    "right_convention",
    "source_classification",
    "source_classification_reason",
    "matched_pairs",
    "unmatched_fraction",
    "count_change",
    "burst_label_change_fraction",
    "q95_normalized_isi",
    "normalized_q95_cutoff",
    "comparison_rule",
    "sensitivity_classification",
)

SCOPE_COLUMNS = (
    "analysis_id",
    "artifact_status",
    "post_hoc",
    "run_id",
    "scope",
    "normalized_q95_cutoff",
    "within_tolerance",
    "timing_discordant",
    "event_set_discordant",
    "non_evaluable",
    "denominator",
    "expected_timing_discordant",
    "timing_count_difference",
    "audit_count_matches",
)


class TimingCutoffAuditError(RuntimeError):
    """Raised when the immutable ledger or archived audit has drifted."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _stable_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        + "\n"
    ).encode("utf-8")


def _csv_bytes(rows: list[dict[str, Any]], columns: tuple[str, ...]) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def _decimal(value: Any, label: str) -> Decimal:
    try:
        result = Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise TimingCutoffAuditError(f"{label} is not a decimal number: {value!r}") from exc
    if not result.is_finite():
        raise TimingCutoffAuditError(f"{label} must be finite")
    return result


def _int(value: Any, label: str) -> int:
    try:
        return int(str(value))
    except ValueError as exc:
        raise TimingCutoffAuditError(f"{label} is not an integer: {value!r}") from exc


def _precedence_classification(row: dict[str, str], cutoff: Decimal) -> str:
    """Apply event-set > non-evaluable > timing > within precedence."""

    unmatched = _decimal(row["unmatched_fraction"], "unmatched_fraction")
    count_change = _int(row["count_change"], "count_change")
    matched_pairs = _int(row["matched_pairs"], "matched_pairs")
    if unmatched < 0 or matched_pairs < 0:
        raise TimingCutoffAuditError("pair metrics must be non-negative")

    if count_change != 0 or unmatched > 0:
        return "event_set_discordant"
    if matched_pairs == 0:
        return "non_evaluable"

    q95_text = row["q95_normalized_isi"]
    if not q95_text:
        raise TimingCutoffAuditError("matched pair row lacks q95_normalized_isi")
    q95 = _decimal(q95_text, "q95_normalized_isi")
    if q95 < 0:
        raise TimingCutoffAuditError("q95_normalized_isi must be non-negative")
    return "timing_discordant" if q95 > cutoff else "within_tolerance"


def _source_precedence_classification(row: dict[str, str]) -> str:
    source = row["classification"]
    if source == "unsafe":
        return "event_set_discordant"
    if source == "non_evaluable":
        return "non_evaluable"
    if source in {"safe", "timing_sensitive"}:
        return "timing_eligible"
    raise TimingCutoffAuditError(f"unknown source classification: {source!r}")


def load_canonical_ledger(
    ledger_path: Path,
    *,
    expected_sha256: str = EXPECTED_LEDGER_SHA256,
) -> tuple[list[dict[str, str]], str]:
    ledger_path = ledger_path.resolve(strict=True)
    observed_sha256 = _sha256(ledger_path)
    if observed_sha256 != expected_sha256:
        raise TimingCutoffAuditError(
            "immutable pairwise ledger checksum mismatch: "
            f"{observed_sha256} != {expected_sha256}"
        )

    with ledger_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or not REQUIRED_COLUMNS.issubset(reader.fieldnames):
            missing = sorted(REQUIRED_COLUMNS.difference(reader.fieldnames or ()))
            raise TimingCutoffAuditError(f"pairwise ledger lacks columns: {missing}")
        rows = [row for row in reader if row["model"] in CANONICAL_MODELS]

    unexpected_models = {
        row["model"]
        for row in csv.DictReader(ledger_path.read_text(encoding="utf-8").splitlines())
        if row["model"] != "analytic" and row["model"] not in CANONICAL_MODELS
    }
    if unexpected_models:
        raise TimingCutoffAuditError(
            f"unexpected non-analytic model inventory: {sorted(unexpected_models)}"
        )
    if {row["run_id"] for row in rows} != {RUN_ID}:
        raise TimingCutoffAuditError("canonical ledger run identity has drifted")

    keys = [
        (row["cell_id"], row["stratum_id"], row["pair_id"])
        for row in rows
    ]
    if len(keys) != len(set(keys)):
        raise TimingCutoffAuditError("canonical ledger has duplicate pair-stratum keys")
    scope_counts = Counter(row["stratum_type"] for row in rows)
    if dict(scope_counts) != EXPECTED_SCOPE_DENOMINATORS:
        raise TimingCutoffAuditError(
            f"canonical scope denominators drifted: {dict(scope_counts)}"
        )

    for row in rows:
        source_precedence = _source_precedence_classification(row)
        reconstructed = _precedence_classification(row, Decimal("Infinity"))
        if reconstructed in {"event_set_discordant", "non_evaluable"}:
            if reconstructed != source_precedence:
                raise TimingCutoffAuditError(
                    "reconstructed high-priority class disagrees with source: "
                    f"{row['cell_id']} {row['stratum_id']} {row['pair_id']}"
                )
        elif source_precedence != "timing_eligible":
            raise TimingCutoffAuditError("source low-priority class is inconsistent")

    rows.sort(
        key=lambda row: (
            0 if row["stratum_type"] == "dense" else 1,
            row["cell_id"],
            row["stratum_id"],
            row["pair_id"],
        )
    )
    return rows, observed_sha256


def build_artifacts(
    source_rows: list[dict[str, str]],
    *,
    expected_timing_counts: dict[str, dict[str, int]] = EXPECTED_TIMING_COUNTS,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    row_records: list[dict[str, Any]] = []
    scope_records: list[dict[str, Any]] = []
    summary_counts: dict[str, dict[str, dict[str, int]]] = {
        scope: {} for scope in EXPECTED_SCOPE_DENOMINATORS
    }
    mismatches: list[dict[str, Any]] = []

    for cutoff_label in CUTOFF_LABELS:
        cutoff = Decimal(cutoff_label)
        by_scope: dict[str, Counter[str]] = {
            scope: Counter() for scope in EXPECTED_SCOPE_DENOMINATORS
        }
        for source in source_rows:
            scope = source["stratum_type"]
            category = _precedence_classification(source, cutoff)
            by_scope[scope][category] += 1
            row_records.append(
                {
                    "analysis_id": "PA-001B",
                    "artifact_status": "POST_CONFIRMATORY_ROBUSTNESS",
                    "post_hoc": "true",
                    "run_id": source["run_id"],
                    "scope": scope,
                    "cell_id": source["cell_id"],
                    "model": source["model"],
                    "regime": source["regime"],
                    "trajectory_checksum": source["trajectory_checksum"],
                    "stratum_id": source["stratum_id"],
                    "stratum_type": source["stratum_type"],
                    "sample_mode": source["sample_mode"],
                    "sample_interval": source["sample_interval"],
                    "pair_id": source["pair_id"],
                    "left_convention": source["left_convention"],
                    "right_convention": source["right_convention"],
                    "source_classification": source["classification"],
                    "source_classification_reason": source["classification_reason"],
                    "matched_pairs": source["matched_pairs"],
                    "unmatched_fraction": source["unmatched_fraction"],
                    "count_change": source["count_change"],
                    "burst_label_change_fraction": source[
                        "burst_label_change_fraction"
                    ],
                    "q95_normalized_isi": source["q95_normalized_isi"],
                    "normalized_q95_cutoff": cutoff_label,
                    "comparison_rule": "strictly_greater_than",
                    "sensitivity_classification": category,
                }
            )

        for scope in EXPECTED_SCOPE_DENOMINATORS:
            counts = {category: by_scope[scope][category] for category in CATEGORIES}
            denominator = sum(counts.values())
            if denominator != EXPECTED_SCOPE_DENOMINATORS[scope]:
                raise TimingCutoffAuditError(
                    f"{scope} denominator mismatch at cutoff {cutoff_label}: {denominator}"
                )
            observed = counts["timing_discordant"]
            expected = expected_timing_counts[scope][cutoff_label]
            difference = observed - expected
            if difference:
                mismatches.append(
                    {
                        "scope": scope,
                        "normalized_q95_cutoff": cutoff_label,
                        "expected_timing_discordant": expected,
                        "observed_timing_discordant": observed,
                        "difference": difference,
                    }
                )
            scope_records.append(
                {
                    "analysis_id": "PA-001B",
                    "artifact_status": "POST_CONFIRMATORY_ROBUSTNESS",
                    "post_hoc": "true",
                    "run_id": RUN_ID,
                    "scope": scope,
                    "normalized_q95_cutoff": cutoff_label,
                    **counts,
                    "denominator": denominator,
                    "expected_timing_discordant": expected,
                    "timing_count_difference": difference,
                    "audit_count_matches": str(difference == 0).lower(),
                }
            )
            summary_counts[scope][cutoff_label] = {
                **counts,
                "denominator": denominator,
            }

    monotonicity = {}
    for scope in EXPECTED_SCOPE_DENOMINATORS:
        timing = [
            summary_counts[scope][cutoff]["timing_discordant"]
            for cutoff in CUTOFF_LABELS
        ]
        within = [
            summary_counts[scope][cutoff]["within_tolerance"]
            for cutoff in CUTOFF_LABELS
        ]
        passed = all(
            left >= right for left, right in zip(timing, timing[1:], strict=False)
        )
        passed = passed and all(
            left <= right for left, right in zip(within, within[1:], strict=False)
        )
        if not passed:
            raise TimingCutoffAuditError(f"{scope} cutoff monotonicity failed")
        monotonicity[scope] = {
            "timing_discordant_nonincreasing": True,
            "within_tolerance_nondecreasing": True,
        }

    summary = {
        "schema_version": 1,
        "analysis_id": "PA-001B",
        "artifact_status": "POST_CONFIRMATORY_ROBUSTNESS",
        "post_hoc": True,
        "input_run_id": RUN_ID,
        "question": (
            "How does the canonical pairwise partition change when the strict "
            "normalized matched-event q95 cutoff varies from 0.005 to 0.10?"
        ),
        "cutoffs": [float(value) for value in CUTOFF_LABELS],
        "decision_rule": {
            "precedence": list(
                (
                    "event_set_discordant",
                    "non_evaluable",
                    "timing_discordant",
                    "within_tolerance",
                )
            ),
            "timing_discordant": "q95_normalized_isi > cutoff",
            "equality": "within_tolerance",
            "event_set_and_non_evaluable_states": (
                "reconstructed independently from count-change, unmatched-event, "
                "and matched-pair fields"
            ),
        },
        "denominators": {
            "canonical_rows": len(source_rows),
            "dense_rows": EXPECTED_SCOPE_DENOMINATORS["dense"],
            "sampled_rows": EXPECTED_SCOPE_DENOMINATORS["sampled"],
            "row_cutoff_evaluations": len(row_records),
        },
        "scope_by_cutoff": summary_counts,
        "audit_reconciliation": {
            "expected_timing_discordant": expected_timing_counts,
            "passed": not mismatches,
            "mismatches": mismatches,
        },
        "monotonicity_checks": monotonicity,
        "interpretation_boundary": (
            "This post-confirmatory finite-design sensitivity varies only the "
            "normalized matched-event q95 reporting cutoff. Event-set discordance "
            "and structural non-evaluability are invariant by construction, and "
            "q95 remains conditioned on the frozen matcher."
        ),
    }
    return row_records, scope_records, summary


def run_audit(
    ledger_path: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], dict[str, str]]:
    source_rows, ledger_sha256 = load_canonical_ledger(ledger_path)
    row_records, scope_records, summary = build_artifacts(source_rows)
    ledger_key = ledger_path.resolve().relative_to(ROOT).as_posix()
    inputs = {ledger_key: ledger_sha256}
    summary["source_ledger"] = {
        "path": ledger_key,
        "sha256": ledger_sha256,
    }
    return row_records, scope_records, summary, inputs


def _payloads(
    row_records: list[dict[str, Any]],
    scope_records: list[dict[str, Any]],
    summary: dict[str, Any],
) -> dict[str, bytes]:
    return {
        "row_classifications.csv": _csv_bytes(row_records, ROW_COLUMNS),
        "scope_by_cutoff.csv": _csv_bytes(scope_records, SCOPE_COLUMNS),
        "summary.json": _stable_json_bytes(summary),
    }


def write_outputs(
    output_dir: Path,
    row_records: list[dict[str, Any]],
    scope_records: list[dict[str, Any]],
    summary: dict[str, Any],
    inputs: dict[str, str],
) -> None:
    output_dir = prepare_empty_output_directory(output_dir)
    payloads = _payloads(row_records, scope_records, summary)
    for name, payload in payloads.items():
        write_new_bytes(output_dir / name, payload)
    manifest = {
        "schema_version": 1,
        "analysis_id": "PA-001B",
        "artifact_status": "POST_CONFIRMATORY_ROBUSTNESS",
        "input_run_id": RUN_ID,
        "generator": {
            "path": "validation/timing_cutoff_sensitivity.py",
            "sha256": _sha256(Path(__file__)),
        },
        "input_checksums": inputs,
        "output_checksums": {
            name: hashlib.sha256(payload).hexdigest()
            for name, payload in sorted(payloads.items())
        },
        "reproduction_commands": {
            "write": "uv run python validation/timing_cutoff_sensitivity.py --write",
            "check": "uv run python validation/timing_cutoff_sensitivity.py --check",
        },
    }
    write_new_bytes(output_dir / "manifest.json", _stable_json_bytes(manifest))


def check_outputs(
    output_dir: Path,
    row_records: list[dict[str, Any]],
    scope_records: list[dict[str, Any]],
    summary: dict[str, Any],
    inputs: dict[str, str],
) -> None:
    output_dir = output_dir.resolve(strict=True)
    payloads = _payloads(row_records, scope_records, summary)
    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("input_checksums") != inputs:
        raise TimingCutoffAuditError("archived input checksum map has drifted")
    if manifest.get("generator") != {
        "path": "validation/timing_cutoff_sensitivity.py",
        "sha256": _sha256(Path(__file__)),
    }:
        raise TimingCutoffAuditError("archived generator identity has drifted")
    for name, expected in payloads.items():
        path = output_dir / name
        if path.read_bytes() != expected:
            raise TimingCutoffAuditError(f"archived output differs: {name}")
        observed_hash = hashlib.sha256(expected).hexdigest()
        if manifest.get("output_checksums", {}).get(name) != observed_hash:
            raise TimingCutoffAuditError(f"archived checksum differs: {name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    if args.write and args.check:
        parser.error("--write and --check are mutually exclusive")

    row_records, scope_records, summary, inputs = run_audit(args.ledger)
    if args.write:
        write_outputs(
            args.output_dir,
            row_records,
            scope_records,
            summary,
            inputs,
        )
    if args.check:
        check_outputs(
            args.output_dir,
            row_records,
            scope_records,
            summary,
            inputs,
        )
    print(json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False))


if __name__ == "__main__":
    main()
