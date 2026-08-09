"""Exact cross-check of the primary and independent guarded-phase outputs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from spikebias.path_safety import prepare_empty_output_directory, write_new_bytes

ROOT = Path(__file__).resolve().parents[1]
PRIMARY_DIR = ROOT / "results" / "robustness" / "grid-phase-support"
INDEPENDENT_DIR = ROOT / "results" / "robustness" / "grid-phase-guarded-independent"
DEFAULT_OUTPUT_DIR = ROOT / "results" / "validation" / "guarded-phase-cross-check"
GUARDED_POLICY = "guarded_common_evaluation_after_detection"

EVENT_NUMERIC_FIELDS = (
    "sampling_support_start",
    "sampling_support_stop",
    "filter_guard_width",
    "detection_support_start",
    "detection_support_stop",
    "evaluation_start",
    "evaluation_stop",
    "detector_context_guard",
    "merge_window",
    "grid_phase_fraction",
    "grid_origin_offset",
    "maximum_reference_isi",
)
PAIR_NUMERIC_FIELDS = EVENT_NUMERIC_FIELDS + (
    "evaluation_duration",
    "reference_median_isi",
    "q95_absolute_shift",
    "q95_normalized_isi",
    "unmatched_fraction",
)


class CrossImplementationError(RuntimeError):
    """Raised when either archive drifts or the implementations disagree."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def _pretty_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        + "\n"
    ).encode("utf-8")


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise CrossImplementationError(f"{path} must contain a JSON object")
    return value


def _verify_manifest(directory: Path) -> dict[str, Any]:
    manifest = _load_json(directory / "manifest.json")
    checksums = manifest.get("output_checksums")
    if not isinstance(checksums, dict) or not checksums:
        raise CrossImplementationError(f"{directory} manifest lacks output checksums")
    for name, expected in checksums.items():
        path = directory / name
        if not path.is_file() or _sha256(path) != expected:
            raise CrossImplementationError(f"archived output checksum mismatch: {path}")
    return manifest


def _float(value: Any, *, optional: bool = False) -> float | None:
    if value is None or (isinstance(value, str) and value == ""):
        if optional:
            return None
        raise CrossImplementationError("required numeric value is empty")
    return float(value)


def _bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.lower() in {"true", "false"}:
        return value.lower() == "true"
    raise CrossImplementationError(f"invalid boolean: {value!r}")


def _event_key(row: dict[str, Any]) -> tuple[str, str, float, float, str]:
    return (
        str(row["cell_id"]),
        str(row["sample_mode"]),
        float(row["sample_interval"]),
        float(row["grid_phase_fraction"]),
        str(row["convention_id"]),
    )


def _pair_key(row: dict[str, Any]) -> tuple[str, str, float, float, str]:
    return (
        str(row["cell_id"]),
        str(row["sample_mode"]),
        float(row["sample_interval"]),
        float(row["grid_phase_fraction"]),
        str(row["pair_id"]),
    )


def _primary_events(path: Path) -> dict[tuple[str, str, float, float, str], dict[str, Any]]:
    records: dict[tuple[str, str, float, float, str], dict[str, Any]] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["support_policy"] != GUARDED_POLICY:
                continue
            projected = {
                "support_policy": row["support_policy"],
                "edge_policy": row["edge_policy"],
                "evaluation_inclusion": row["evaluation_inclusion"],
                **{
                    field: _float(
                        row["max_reference_isi"]
                        if field == "maximum_reference_isi"
                        else row[field]
                    )
                    for field in EVENT_NUMERIC_FIELDS
                },
                "full_detection_event_count": int(row["full_detection_count"]),
                "retained_event_count": int(row["event_count"]),
                "event_times": [float(value) for value in json.loads(row["event_times_json"])],
            }
            key = _event_key(row)
            if key in records:
                raise CrossImplementationError(f"duplicate primary event key: {key}")
            records[key] = projected
    return records


def _independent_events(
    path: Path,
) -> dict[tuple[str, str, float, float, str], dict[str, Any]]:
    records: dict[tuple[str, str, float, float, str], dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            projected = {
                "support_policy": row["support_policy"],
                "edge_policy": row["edge_policy"],
                "evaluation_inclusion": row["evaluation_inclusion"],
                **{field: _float(row[field]) for field in EVENT_NUMERIC_FIELDS},
                "full_detection_event_count": int(row["full_detection_event_count"]),
                "retained_event_count": int(row["retained_event_count"]),
                "event_times": [float(event["time"]) for event in row["retained_events"]],
            }
            key = _event_key(row)
            if key in records:
                raise CrossImplementationError(f"duplicate independent event key: {key}")
            records[key] = projected
    return records


def _primary_pairs(path: Path) -> dict[tuple[str, str, float, float, str], dict[str, Any]]:
    records: dict[tuple[str, str, float, float, str], dict[str, Any]] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["support_policy"] != GUARDED_POLICY:
                continue
            projected = {
                "support_policy": row["support_policy"],
                "edge_policy": row["edge_policy"],
                "evaluation_inclusion": row["evaluation_inclusion"],
                **{
                    field: _float(
                        row["max_reference_isi"]
                        if field == "maximum_reference_isi"
                        else row[field],
                        optional=field in {"q95_absolute_shift", "q95_normalized_isi"},
                    )
                    for field in PAIR_NUMERIC_FIELDS
                },
                "classification": row["classification"],
                "left_count": int(row["left_count"]),
                "right_count": int(row["right_count"]),
                "matched_pairs": int(row["matched_pairs"]),
                "base_row_changes_across_phases": _bool(
                    row["base_row_changes_across_phases"]
                ),
            }
            key = _pair_key(row)
            if key in records:
                raise CrossImplementationError(f"duplicate primary pair key: {key}")
            records[key] = projected
    return records


def _independent_pairs(
    path: Path,
) -> dict[tuple[str, str, float, float, str], dict[str, Any]]:
    records: dict[tuple[str, str, float, float, str], dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            projected = {
                "support_policy": row["support_policy"],
                "edge_policy": row["edge_policy"],
                "evaluation_inclusion": row["evaluation_inclusion"],
                **{
                    field: _float(
                        row[field],
                        optional=field in {"q95_absolute_shift", "q95_normalized_isi"},
                    )
                    for field in PAIR_NUMERIC_FIELDS
                },
                "classification": row["classification"],
                "left_count": int(row["left_count"]),
                "right_count": int(row["right_count"]),
                "matched_pairs": int(row["matched_pairs"]),
                "base_row_changes_across_phases": _bool(
                    row["base_row_changes_across_phases"]
                ),
            }
            key = _pair_key(row)
            if key in records:
                raise CrossImplementationError(f"duplicate independent pair key: {key}")
            records[key] = projected
    return records


def _projection_hash(records: dict[tuple[Any, ...], dict[str, Any]]) -> str:
    payload = b"".join(
        _canonical_json_bytes({"key": list(key), "record": records[key]})
        for key in sorted(records)
    )
    return hashlib.sha256(payload).hexdigest()


def _require_identical(
    label: str,
    primary: dict[tuple[Any, ...], dict[str, Any]],
    independent: dict[tuple[Any, ...], dict[str, Any]],
) -> str:
    if primary.keys() != independent.keys():
        missing = sorted(primary.keys() ^ independent.keys())[:5]
        raise CrossImplementationError(f"{label} key mismatch; examples: {missing}")
    for key in sorted(primary):
        if primary[key] != independent[key]:
            raise CrossImplementationError(
                f"{label} record mismatch at {key}: "
                f"primary={primary[key]!r}, independent={independent[key]!r}"
            )
    primary_hash = _projection_hash(primary)
    independent_hash = _projection_hash(independent)
    if primary_hash != independent_hash:
        raise CrossImplementationError(f"{label} projection hash mismatch")
    return primary_hash


def compare(
    primary_dir: Path,
    independent_dir: Path,
) -> tuple[dict[str, Any], dict[str, str]]:
    primary_dir = primary_dir.resolve(strict=True)
    independent_dir = independent_dir.resolve(strict=True)
    primary_manifest = _verify_manifest(primary_dir)
    independent_manifest = _verify_manifest(independent_dir)
    primary_events = _primary_events(primary_dir / "grid_phase_event_sets.csv")
    independent_events = _independent_events(independent_dir / "event_sets.jsonl")
    primary_pairs = _primary_pairs(primary_dir / "grid_phase_pairwise.csv")
    independent_pairs = _independent_pairs(independent_dir / "pair_rows.jsonl")
    event_hash = _require_identical("event-set", primary_events, independent_events)
    pair_hash = _require_identical("pair", primary_pairs, independent_pairs)

    classification_counts = Counter(
        record["classification"] for record in primary_pairs.values()
    )
    changed_keys = {
        key[:3] + (key[4],)
        for key, record in primary_pairs.items()
        if record["base_row_changes_across_phases"]
    }
    changed_by_cell = Counter(key[0] for key in changed_keys)
    max_isi_by_cell: dict[str, float] = {}
    for key, record in primary_events.items():
        cell_id = key[0]
        value = float(record["maximum_reference_isi"])
        previous = max_isi_by_cell.setdefault(cell_id, value)
        if previous != value:
            raise CrossImplementationError(f"maximum reference ISI drift in {cell_id}")

    primary_summary = _load_json(primary_dir / "summary.json")
    independent_summary = _load_json(independent_dir / "summary.json")
    guarded_summary = primary_summary["policies"][GUARDED_POLICY]
    expected_by_cell = {
        cell: int(guarded_summary["changed_rows_by_cell"].get(cell, 0))
        for cell in sorted(max_isi_by_cell)
    }
    observed_by_cell = {
        cell: int(changed_by_cell[cell]) for cell in sorted(max_isi_by_cell)
    }
    independent_by_cell = {
        cell: int(record["changed"])
        for cell, record in sorted(independent_summary["base_rows_by_cell"].items())
    }
    if expected_by_cell != observed_by_cell or observed_by_cell != independent_by_cell:
        raise CrossImplementationError("summary changed-row breakdown mismatch")
    if len(changed_keys) != int(independent_summary["base_rows_changing_category"]):
        raise CrossImplementationError("summary changed-row total mismatch")
    if dict(classification_counts) != independent_summary["classification_counts"]:
        raise CrossImplementationError("summary classification-count mismatch")
    if max_isi_by_cell != independent_summary["maximum_reference_isi_by_cell"]:
        raise CrossImplementationError("summary maximum-reference-ISI mismatch")

    summary_projection = {
        "base_pair_strata": 2352,
        "phase_pair_records": len(primary_pairs),
        "event_set_records": len(primary_events),
        "base_rows_changing_category": len(changed_keys),
        "changed_rows_by_cell": observed_by_cell,
        "classification_counts": dict(sorted(classification_counts.items())),
        "maximum_reference_isi_by_cell": max_isi_by_cell,
    }
    summary_hash = hashlib.sha256(_canonical_json_bytes(summary_projection)).hexdigest()
    inputs = {
        "primary_manifest": _sha256(primary_dir / "manifest.json"),
        "primary_event_sets": _sha256(primary_dir / "grid_phase_event_sets.csv"),
        "primary_pair_rows": _sha256(primary_dir / "grid_phase_pairwise.csv"),
        "independent_manifest": _sha256(independent_dir / "manifest.json"),
        "independent_event_sets": _sha256(independent_dir / "event_sets.jsonl"),
        "independent_pair_rows": _sha256(independent_dir / "pair_rows.jsonl"),
    }
    result = {
        "schema_version": 1,
        "status": "PASS",
        "support_policy": GUARDED_POLICY,
        "event_sets": {
            "records_compared": len(primary_events),
            "mismatches": 0,
            "canonical_projection_sha256": event_hash,
        },
        "pair_records": {
            "records_compared": len(primary_pairs),
            "mismatches": 0,
            "canonical_projection_sha256": pair_hash,
        },
        "summaries": {
            "mismatches": 0,
            "canonical_projection_sha256": summary_hash,
            **summary_projection,
        },
        "primary_generator": primary_manifest.get("generator"),
        "independent_generator": independent_manifest.get("generator"),
        "interpretation": (
            "Two independently written implementations agree exactly after "
            "projection onto the frozen scientific event-set, support-context, "
            "pair-metric, and summary contracts."
        ),
    }
    return result, inputs


def write_outputs(output_dir: Path, result: dict[str, Any], inputs: dict[str, str]) -> None:
    output_dir = prepare_empty_output_directory(output_dir)
    result_bytes = _pretty_json_bytes(result)
    write_new_bytes(output_dir / "summary.json", result_bytes)
    manifest = {
        "schema_version": 1,
        "generator": {
            "path": "validation/compare_guarded_phase_implementations.py",
            "sha256": _sha256(Path(__file__)),
        },
        "input_checksums": inputs,
        "output_checksums": {
            "summary.json": hashlib.sha256(result_bytes).hexdigest(),
        },
        "reproduction_command": (
            "uv run python validation/compare_guarded_phase_implementations.py --check"
        ),
    }
    write_new_bytes(output_dir / "manifest.json", _pretty_json_bytes(manifest))


def check_outputs(output_dir: Path, result: dict[str, Any], inputs: dict[str, str]) -> None:
    output_dir = output_dir.resolve(strict=True)
    expected = _pretty_json_bytes(result)
    if (output_dir / "summary.json").read_bytes() != expected:
        raise CrossImplementationError("archived cross-check summary differs")
    manifest = _load_json(output_dir / "manifest.json")
    if manifest.get("input_checksums") != inputs:
        raise CrossImplementationError("archived cross-check inputs differ")
    if manifest.get("generator", {}).get("sha256") != _sha256(Path(__file__)):
        raise CrossImplementationError("archived cross-check generator differs")
    if manifest.get("output_checksums", {}).get("summary.json") != hashlib.sha256(
        expected
    ).hexdigest():
        raise CrossImplementationError("archived cross-check checksum differs")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--primary-dir", type=Path, default=PRIMARY_DIR)
    parser.add_argument("--independent-dir", type=Path, default=INDEPENDENT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    if args.write and args.check:
        parser.error("--write and --check are mutually exclusive")
    result, inputs = compare(args.primary_dir, args.independent_dir)
    if args.write:
        write_outputs(args.output_dir, result, inputs)
    if args.check:
        check_outputs(args.output_dir, result, inputs)
    print(json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False))


if __name__ == "__main__":
    main()
