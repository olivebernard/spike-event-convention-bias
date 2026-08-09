"""Independent post-hoc analysis-window edge-censor sensitivity.

This script is intentionally separate from the production and confirmatory
analysis code.  It validates the frozen raw and derived checksums, replays the
recorded sampled-pair classifications, and then asks an exploratory question:
what changes if unmatched match-ledger operations within 0.25 reference ISI of
an analysis-window edge are ignored without rematching the remaining events?

The result is a partial-cycle boundary stress test, not a preregistered
estimand and not a replacement for the frozen primary analysis.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from spikebias.path_safety import (
    prepare_empty_output_directory,
    resolve_inside,
    write_new_bytes,
)

ROOT = Path(__file__).resolve().parents[1]
ARCHIVED_RUN_ID = "confirmatory-20260729T231645.375807Z"
ARCHIVED_RAW_DIR = ROOT / "results" / "raw" / ARCHIVED_RUN_ID
ARCHIVED_DERIVED_DIR = ROOT / "results" / "derived" / ARCHIVED_RUN_ID
ARCHIVED_OUTPUT_DIR = ROOT / "results" / "exploratory" / "edge-censor-confirmatory"

ARCHIVED_RAW_MANIFEST = ARCHIVED_RAW_DIR / "manifest.json"
ARCHIVED_ANALYSIS_MANIFEST = ARCHIVED_DERIVED_DIR / "analysis_manifest.json"

CLASSIFICATIONS = ("safe", "timing_sensitive", "unsafe", "non_evaluable")
PRIORITY = {
    "safe": 0,
    "timing_sensitive": 1,
    "non_evaluable": 2,
    "unsafe": 3,
}
EDGE_FRACTION_OF_REFERENCE_ISI = 0.25
METRIC_TIME_SCALE_FRACTION_OF_ISI = 0.05
ISI_MATERIALITY_FRACTION = 0.01
METRIC_MATERIALITY_FRACTION = 0.10

PAIRWISE_COLUMNS = (
    "artifact_status",
    "post_hoc",
    "scope",
    "cell_id",
    "model",
    "regime",
    "stratum_id",
    "sample_mode",
    "sample_interval",
    "pair_id",
    "left_convention",
    "right_convention",
    "analysis_window_start",
    "analysis_window_end",
    "reference_median_isi",
    "edge_band_width",
    "primary_classification",
    "exploratory_classification",
    "classification_changed",
    "q95_absolute_shift",
    "unmatched_operations_before",
    "unmatched_operations_censored",
    "unmatched_operations_after",
    "censored_edges",
    "censored_ledger_operations",
)


class SensitivityError(RuntimeError):
    """Raised when frozen inputs or the exploratory replay are inconsistent."""


@dataclass(frozen=True)
class SensitivityPaths:
    """Resolved raw, derived, and output locations for one replay."""

    repository_root: Path
    raw_manifest: Path
    analysis_manifest: Path
    derived_dir: Path
    output_dir: Path

    @property
    def raw_dir(self) -> Path:
        return self.raw_manifest.parent

    @property
    def derived_pairwise(self) -> Path:
        return self.derived_dir / "pairwise_comparisons.csv"

    @property
    def derived_strata(self) -> Path:
        return self.derived_dir / "stratum_classifications.csv"


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise SensitivityError(f"{path} must contain a JSON object")
    return value


def _load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _normalize_classification(value: Any) -> str:
    normalized = str(value).strip().lower().replace("-", "_")
    if normalized not in PRIORITY:
        raise SensitivityError(f"unknown classification {value!r}")
    return normalized


def _stable_json_bytes(value: Any) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")


def _csv_bytes(rows: list[dict[str, Any]]) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(
        stream,
        fieldnames=PAIRWISE_COLUMNS,
        extrasaction="raise",
        lineterminator="\n",
    )
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def _resolve_checksummed_config(
    paths: SensitivityPaths,
    raw_manifest: dict[str, Any],
) -> Path:
    configured = Path(str(raw_manifest["config_path"]))
    if configured.is_absolute():
        candidates = [configured]
    else:
        candidates = [paths.repository_root / configured]
        if len(paths.raw_manifest.parents) > 3:
            candidates.append(paths.raw_manifest.parents[3] / configured)
    expected = str(raw_manifest["config_sha256"])
    checked: set[Path] = set()
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved in checked:
            continue
        checked.add(resolved)
        if resolved.is_file() and _sha256_file(resolved) == expected:
            return resolved
    raise SensitivityError("cannot resolve a confirmatory configuration with the manifest checksum")


def _validate_sources(
    paths: SensitivityPaths,
) -> tuple[dict[str, Any], dict[str, Any], str]:
    raw_manifest = _load_json(paths.raw_manifest)
    derived_manifest = _load_json(paths.analysis_manifest)

    run_id = str(raw_manifest.get("run_id", ""))
    if not run_id:
        raise SensitivityError("raw manifest has no run_id")
    if derived_manifest.get("run_id") != run_id:
        raise SensitivityError("raw and derived manifest run_id values disagree")

    actual_raw_manifest_sha = _sha256_file(paths.raw_manifest)
    if derived_manifest.get("source_manifest_sha256") != actual_raw_manifest_sha:
        raise SensitivityError("derived source-manifest checksum does not match raw manifest")

    for relative_path, expected in raw_manifest["artifact_checksums"].items():
        artifact = resolve_inside(paths.raw_dir, relative_path, "raw artifact path")
        actual = _sha256_file(artifact)
        if actual != expected:
            raise SensitivityError(
                f"raw checksum mismatch for {relative_path}: {actual} != {expected}"
            )

    for relative_path, expected in derived_manifest["output_checksums"].items():
        artifact = resolve_inside(paths.derived_dir, relative_path, "derived artifact path")
        actual = _sha256_file(artifact)
        if actual != expected:
            raise SensitivityError(
                f"derived checksum mismatch for {relative_path}: {actual} != {expected}"
            )

    _resolve_checksummed_config(paths, raw_manifest)

    return raw_manifest, derived_manifest, run_id


def _classify_without_remaining_gaps(
    q95_absolute_shift: float | None,
    reference_median_isi: float,
) -> str:
    if q95_absolute_shift is None:
        return "non_evaluable"
    threshold = min(
        ISI_MATERIALITY_FRACTION * reference_median_isi,
        METRIC_MATERIALITY_FRACTION * METRIC_TIME_SCALE_FRACTION_OF_ISI * reference_median_isi,
    )
    return "timing_sensitive" if q95_absolute_shift > threshold else "safe"


def _worst(values: Iterable[str]) -> str:
    normalized = [_normalize_classification(value) for value in values]
    if not normalized:
        raise SensitivityError("cannot aggregate an empty classification group")
    return max(normalized, key=PRIORITY.__getitem__)


def _float_or_none(value: str) -> float | None:
    return None if value == "" else float(value)


def _validate_raw_against_derived(
    raw_record: dict[str, Any],
    derived_record: dict[str, str],
    *,
    label: str,
) -> None:
    raw_classification = _normalize_classification(raw_record["classification"])
    derived_classification = _normalize_classification(derived_record["classification"])
    if raw_classification != derived_classification:
        raise SensitivityError(
            f"{label}: raw/derived classification mismatch "
            f"{raw_classification} != {derived_classification}"
        )

    for field in ("left_convention", "right_convention"):
        if str(raw_record[field]) != derived_record[field]:
            raise SensitivityError(f"{label}: raw/derived {field} mismatch")

    q95_raw = raw_record["timing"]["percentile95_absolute_shift"]
    q95_derived = _float_or_none(derived_record["q95_absolute_shift"])
    if q95_raw is None or q95_derived is None:
        if q95_raw is not None or q95_derived is not None:
            raise SensitivityError(f"{label}: raw/derived q95 missingness mismatch")
    elif not math.isclose(float(q95_raw), q95_derived, rel_tol=1e-12, abs_tol=1e-12):
        raise SensitivityError(f"{label}: raw/derived q95 mismatch")

    raw_unmatched = float(raw_record["timing"]["unmatched_fraction"])
    derived_unmatched = float(derived_record["unmatched_fraction"])
    if not math.isclose(raw_unmatched, derived_unmatched, rel_tol=0.0, abs_tol=1e-12):
        raise SensitivityError(f"{label}: raw/derived unmatched fraction mismatch")


def _censored_operation(
    operation: dict[str, Any],
    *,
    window_start: float,
    window_end: float,
    edge_band_width: float,
) -> dict[str, Any] | None:
    left_time = operation.get("left_time")
    right_time = operation.get("right_time")
    event_time = left_time if left_time is not None else right_time
    if event_time is None:
        raise SensitivityError("unmatched operation has no event time")
    event_time = float(event_time)
    start_distance = abs(event_time - window_start)
    end_distance = abs(event_time - window_end)
    nearest_distance = min(start_distance, end_distance)
    if nearest_distance > edge_band_width + 1e-12:
        return None
    edge = "start" if start_distance <= end_distance else "end"
    return {
        "edge": edge,
        "event_time": event_time,
        "left_convention_index": operation.get("left_index"),
        "right_convention_index": operation.get("right_index"),
        "distance_from_edge": nearest_distance,
        "reason": operation.get("reason"),
    }


def _record_key(record: dict[str, str]) -> tuple[str, str, str]:
    return (
        record["cell_id"],
        record["stratum_id"],
        record["pair_id"],
    )


def _derive_pairwise_rows(
    raw_manifest: dict[str, Any],
    paths: SensitivityPaths,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    derived_rows = [
        row for row in _load_csv(paths.derived_pairwise) if row["stratum_type"] == "sampled"
    ]
    derived_by_key = {_record_key(row): row for row in derived_rows}
    if len(derived_by_key) != len(derived_rows):
        raise SensitivityError("derived sampled pair key is not unique")

    exploratory_rows: list[dict[str, Any]] = []
    visited_keys: set[tuple[str, str, str]] = set()

    for cell_entry in raw_manifest["cell_ledger"]:
        if cell_entry.get("status") != "complete":
            continue
        cell_path = resolve_inside(
            paths.raw_dir, cell_entry.get("artifact_path"), "cell artifact path"
        )
        cell = _load_json(cell_path)
        sampling_strata = cell.get("sampling_strata")
        if not isinstance(sampling_strata, dict):
            continue

        model = str(cell["model"])
        scope = "analytic" if model == "analytic" else "canonical"
        reference_isi = float(cell["reference_median_isi"])
        edge_band_width = EDGE_FRACTION_OF_REFERENCE_ISI * reference_isi

        for stratum_id, stratum in sampling_strata.items():
            window_start, window_end = map(float, stratum["analysis_window"])
            mode, interval_text = str(stratum_id).split(":", maxsplit=1)
            pair_records = stratum["pairwise_comparisons"]
            for pair_id, raw_record in pair_records.items():
                key = (str(cell["cell_id"]), str(stratum_id), str(pair_id))
                if key not in derived_by_key:
                    raise SensitivityError(f"raw pair is absent from derived table: {key}")
                if key in visited_keys:
                    raise SensitivityError(f"duplicate raw pair key: {key}")
                visited_keys.add(key)
                derived_record = derived_by_key[key]
                label = "/".join(key)
                _validate_raw_against_derived(raw_record, derived_record, label=label)

                unmatched = [
                    operation
                    for operation in raw_record["match_ledger"]
                    if operation["status"] != "matched"
                ]
                censored = [
                    detail
                    for operation in unmatched
                    if (
                        detail := _censored_operation(
                            operation,
                            window_start=window_start,
                            window_end=window_end,
                            edge_band_width=edge_band_width,
                        )
                    )
                    is not None
                ]
                unmatched_after = len(unmatched) - len(censored)
                primary = _normalize_classification(raw_record["classification"])
                q95_value = raw_record["timing"]["percentile95_absolute_shift"]
                exploratory = (
                    "unsafe"
                    if unmatched_after > 0
                    else _classify_without_remaining_gaps(
                        None if q95_value is None else float(q95_value),
                        reference_isi,
                    )
                )

                exploratory_rows.append(
                    {
                        "artifact_status": "POST_HOC_EXPLORATORY",
                        "post_hoc": "true",
                        "scope": scope,
                        "cell_id": str(cell["cell_id"]),
                        "model": model,
                        "regime": str(cell["regime"]),
                        "stratum_id": str(stratum_id),
                        "sample_mode": mode,
                        "sample_interval": interval_text,
                        "pair_id": str(pair_id),
                        "left_convention": str(raw_record["left_convention"]),
                        "right_convention": str(raw_record["right_convention"]),
                        "analysis_window_start": repr(window_start),
                        "analysis_window_end": repr(window_end),
                        "reference_median_isi": repr(reference_isi),
                        "edge_band_width": repr(edge_band_width),
                        "primary_classification": primary,
                        "exploratory_classification": exploratory,
                        "classification_changed": str(primary != exploratory).lower(),
                        "q95_absolute_shift": ("" if q95_value is None else repr(float(q95_value))),
                        "unmatched_operations_before": len(unmatched),
                        "unmatched_operations_censored": len(censored),
                        "unmatched_operations_after": unmatched_after,
                        "censored_edges": ",".join(sorted({detail["edge"] for detail in censored})),
                        "censored_ledger_operations": json.dumps(
                            censored,
                            sort_keys=True,
                            separators=(",", ":"),
                        ),
                    }
                )

    if visited_keys != set(derived_by_key):
        missing = sorted(set(derived_by_key) - visited_keys)
        raise SensitivityError(f"{len(missing)} derived sampled pairs are absent from raw replay")

    exploratory_rows.sort(
        key=lambda row: (
            row["scope"],
            row["cell_id"],
            row["sample_mode"],
            float(row["sample_interval"]),
            row["pair_id"],
        )
    )
    return exploratory_rows, derived_rows


def _classification_counts(
    records: Iterable[dict[str, Any]],
    field: str,
) -> dict[str, int]:
    counts = Counter(_normalize_classification(record[field]) for record in records)
    return {name: counts[name] for name in CLASSIFICATIONS}


def _transitions(
    records: Iterable[dict[str, Any]],
    before_field: str,
    after_field: str,
) -> dict[str, int]:
    counts = Counter(
        (
            _normalize_classification(record[before_field]),
            _normalize_classification(record[after_field]),
        )
        for record in records
    )
    return {f"{before}->{after}": count for (before, after), count in sorted(counts.items())}


def _aggregate_records(
    pair_rows: list[dict[str, Any]],
    *,
    grain: str,
) -> list[dict[str, str]]:
    if grain == "stratum":
        key_fields = ("scope", "cell_id", "stratum_id")
    elif grain == "cell":
        key_fields = ("scope", "cell_id")
    else:
        raise SensitivityError(f"unknown aggregation grain {grain}")

    grouped: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in pair_rows:
        grouped[tuple(str(row[field]) for field in key_fields)].append(row)

    aggregate: list[dict[str, str]] = []
    for key, records in sorted(grouped.items()):
        aggregate.append(
            {
                **dict(zip(key_fields, key, strict=True)),
                "primary_classification": _worst(
                    record["primary_classification"] for record in records
                ),
                "exploratory_classification": _worst(
                    record["exploratory_classification"] for record in records
                ),
            }
        )
    return aggregate


def _validate_primary_strata(
    stratum_records: list[dict[str, str]],
    paths: SensitivityPaths,
) -> None:
    derived = [row for row in _load_csv(paths.derived_strata) if row["stratum_type"] == "sampled"]
    by_key = {
        (row["cell_id"], row["stratum_id"]): _normalize_classification(row["classification"])
        for row in derived
    }
    if len(by_key) != len(derived):
        raise SensitivityError("derived sampled stratum key is not unique")
    for record in stratum_records:
        key = (record["cell_id"], record["stratum_id"])
        if by_key.get(key) != record["primary_classification"]:
            raise SensitivityError(f"primary sampled-stratum replay mismatch for {key}")


def _grain_summary(
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "denominator": len(records),
        "classification_before": _classification_counts(records, "primary_classification"),
        "classification_after": _classification_counts(records, "exploratory_classification"),
        "transitions": _transitions(
            records,
            "primary_classification",
            "exploratory_classification",
        ),
    }


def _scope_summary(
    pair_rows: list[dict[str, Any]],
    stratum_rows: list[dict[str, str]],
    cell_rows: list[dict[str, str]],
    scope: str,
) -> dict[str, Any]:
    if scope == "all":
        selected_pairs = pair_rows
        selected_strata = stratum_rows
        selected_cells = cell_rows
    else:
        selected_pairs = [row for row in pair_rows if row["scope"] == scope]
        selected_strata = [row for row in stratum_rows if row["scope"] == scope]
        selected_cells = [row for row in cell_rows if row["scope"] == scope]
    return {
        "pairs": _grain_summary(selected_pairs),
        "strata": _grain_summary(selected_strata),
        "cells": _grain_summary(selected_cells),
    }


def _build_summary(
    pair_rows: list[dict[str, Any]],
    derived_rows: list[dict[str, str]],
    *,
    paths: SensitivityPaths,
    run_id: str,
) -> dict[str, Any]:
    stratum_rows = _aggregate_records(pair_rows, grain="stratum")
    cell_rows = _aggregate_records(pair_rows, grain="cell")
    _validate_primary_strata(stratum_rows, paths)

    changed_rows = [
        row
        for row in pair_rows
        if row["primary_classification"] != row["exploratory_classification"]
    ]
    censored_rows = [row for row in pair_rows if int(row["unmatched_operations_censored"]) > 0]

    derived_scope_counts = Counter(
        "analytic" if row["model"] == "analytic" else "canonical" for row in derived_rows
    )
    replay_scope_counts = Counter(row["scope"] for row in pair_rows)
    if derived_scope_counts != replay_scope_counts:
        raise SensitivityError("raw/derived sampled-pair scope counts disagree")

    return {
        "artifact_status": "POST_HOC_EXPLORATORY",
        "claim_use_boundary": (
            "This stress test may qualify boundary-policy robustness; it must "
            "not replace or be pooled with the frozen confirmatory estimand."
        ),
        "run_id": run_id,
        "rule": {
            "action": (
                "Ignore recorded unmatched primary-match-ledger operations "
                "whose sole event time is within the inclusive edge band; "
                "do not rematch, alter matched shifts, or alter event records."
            ),
            "analysis_window_edges": ["start", "end"],
            "edge_band_fraction_of_reference_median_isi": (EDGE_FRACTION_OF_REFERENCE_ISI),
            "inclusive_boundary": True,
            "primary_matcher_cost_scale_fraction_of_isi": 0.25,
            "post_hoc": True,
            "classification_priority": [
                "unsafe",
                "non_evaluable",
                "timing_sensitive",
                "safe",
            ],
            "materiality_rule": {
                "timing_sensitive_if_q95_exceeds_either": [
                    {
                        "fraction": ISI_MATERIALITY_FRACTION,
                        "reference": "reference_median_isi",
                    },
                    {
                        "fraction": METRIC_MATERIALITY_FRACTION,
                        "reference": "primary_metric_time_scale",
                    },
                ],
                "primary_metric_time_scale_fraction_of_isi": (METRIC_TIME_SCALE_FRACTION_OF_ISI),
            },
        },
        "scope": (
            "Sampled strata only; cell results are sampled-only worst-pair "
            "envelopes, not the frozen all-strata cell endpoint."
        ),
        "denominators_and_classifications": {
            scope: _scope_summary(pair_rows, stratum_rows, cell_rows, scope)
            for scope in ("all", "canonical", "analytic")
        },
        "censor_diagnostics": {
            "rows_with_one_or_more_censored_operations": len(censored_rows),
            "classification_changed_rows": len(changed_rows),
            "censored_operations": sum(
                int(row["unmatched_operations_censored"]) for row in pair_rows
            ),
            "changed_rows_by_scope": dict(
                sorted(Counter(row["scope"] for row in changed_rows).items())
            ),
            "changed_rows_by_cell": dict(
                sorted(Counter(row["cell_id"] for row in changed_rows).items())
            ),
            "changed_rows_by_mode": dict(
                sorted(Counter(row["sample_mode"] for row in changed_rows).items())
            ),
            "censored_operations_by_edge": dict(
                sorted(
                    Counter(
                        detail["edge"]
                        for row in pair_rows
                        for detail in json.loads(row["censored_ledger_operations"])
                    ).items()
                )
            ),
        },
    }


def _display_path(path: Path) -> str:
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def _reproduction_command(paths: SensitivityPaths, action: str) -> str:
    arguments = (
        f'--repository-root "{_display_path(paths.repository_root)}" '
        f'--raw-manifest "{_display_path(paths.raw_manifest)}" '
        f'--analysis-manifest "{_display_path(paths.analysis_manifest)}" '
        f'--derived-dir "{_display_path(paths.derived_dir)}" '
        f'--output-dir "{_display_path(paths.output_dir)}"'
    )
    return f"python validation/edge_censor_sensitivity.py --{action} {arguments}"


def _build_outputs(paths: SensitivityPaths) -> dict[str, bytes]:
    raw_manifest, derived_manifest, run_id = _validate_sources(paths)
    pair_rows, derived_rows = _derive_pairwise_rows(raw_manifest, paths)
    summary = _build_summary(
        pair_rows,
        derived_rows,
        paths=paths,
        run_id=run_id,
    )

    pairwise_payload = _csv_bytes(pair_rows)
    summary_payload = _stable_json_bytes(summary)
    output_payloads = {
        "edge_censor_pairwise.csv": pairwise_payload,
        "summary.json": summary_payload,
    }
    manifest = {
        "artifact_status": "POST_HOC_EXPLORATORY",
        "deterministic": True,
        "generator": {
            "path": "validation/edge_censor_sensitivity.py",
            "sha256": _sha256_file(Path(__file__).resolve()),
        },
        "input_checksums": {
            "raw_manifest.json": _sha256_file(paths.raw_manifest),
            "derived_analysis_manifest.json": _sha256_file(paths.analysis_manifest),
            "derived_pairwise_comparisons.csv": _sha256_file(paths.derived_pairwise),
            "derived_stratum_classifications.csv": _sha256_file(paths.derived_strata),
            "frozen_confirmatory_config": str(raw_manifest["config_sha256"]),
        },
        "input_run_id": run_id,
        "output_checksums": {
            name: _sha256_bytes(payload) for name, payload in sorted(output_payloads.items())
        },
        "post_hoc": True,
        "reproduction_commands": {
            "write": _reproduction_command(paths, "write"),
            "check": _reproduction_command(paths, "check"),
        },
        "source_commits": {
            "confirmatory_run": raw_manifest["code_commit"],
            "confirmatory_analysis": derived_manifest["analysis_code_commit"],
        },
    }
    return {
        **output_payloads,
        "manifest.json": _stable_json_bytes(manifest),
    }


def _write_outputs(outputs: dict[str, bytes], output_dir: Path) -> None:
    output_dir = prepare_empty_output_directory(output_dir)
    for name, payload in sorted(outputs.items()):
        write_new_bytes(output_dir / name, payload)


def _check_outputs(outputs: dict[str, bytes], output_dir: Path) -> None:
    missing = [name for name in outputs if not (output_dir / name).is_file()]
    if missing:
        raise SensitivityError("exploratory artifacts are missing: " + ", ".join(sorted(missing)))
    for name, expected in outputs.items():
        actual = (output_dir / name).read_bytes()
        if actual != expected:
            raise SensitivityError(f"exploratory artifact is stale or modified: {name}")

    manifest = json.loads(outputs["manifest.json"])
    for name, expected_sha in manifest["output_checksums"].items():
        actual_sha = _sha256_file(output_dir / name)
        if actual_sha != expected_sha:
            raise SensitivityError(f"exploratory output checksum mismatch for {name}")


def _print_hashes(outputs: dict[str, bytes], output_dir: Path) -> None:
    for name, payload in sorted(outputs.items()):
        print(f"{_sha256_bytes(payload)}  {output_dir / name}")


def _resolved(path: Path) -> Path:
    return path.expanduser().resolve()


def _paths_from_args(args: argparse.Namespace) -> SensitivityPaths:
    raw_manifest = _resolved(args.raw_manifest)
    if args.analysis_manifest is None and args.derived_dir is None:
        analysis_manifest = ARCHIVED_ANALYSIS_MANIFEST.resolve()
        derived_dir = ARCHIVED_DERIVED_DIR.resolve()
    elif args.analysis_manifest is None:
        derived_dir = _resolved(args.derived_dir)
        analysis_manifest = derived_dir / "analysis_manifest.json"
    elif args.derived_dir is None:
        analysis_manifest = _resolved(args.analysis_manifest)
        derived_dir = analysis_manifest.parent
    else:
        analysis_manifest = _resolved(args.analysis_manifest)
        derived_dir = _resolved(args.derived_dir)

    return SensitivityPaths(
        repository_root=_resolved(args.repository_root),
        raw_manifest=raw_manifest,
        analysis_manifest=analysis_manifest,
        derived_dir=derived_dir,
        output_dir=_resolved(args.output_dir),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument(
        "--write",
        action="store_true",
        help="write deterministic exploratory artifacts",
    )
    action.add_argument(
        "--check",
        action="store_true",
        help="validate sources and exact generated artifact bytes",
    )
    parser.add_argument(
        "--repository-root",
        type=Path,
        default=ROOT,
        help="repository root used to resolve the run configuration",
    )
    parser.add_argument(
        "--raw-manifest",
        type=Path,
        default=ARCHIVED_RAW_MANIFEST,
        help="raw run manifest (defaults to the archived confirmatory run)",
    )
    parser.add_argument(
        "--analysis-manifest",
        type=Path,
        help=("derived analysis manifest; defaults to analysis_manifest.json inside --derived-dir"),
    )
    parser.add_argument(
        "--derived-dir",
        type=Path,
        help=("directory containing pairwise_comparisons.csv and stratum_classifications.csv"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ARCHIVED_OUTPUT_DIR,
        help="directory to write or check exploratory artifacts",
    )
    args = parser.parse_args()

    paths = _paths_from_args(args)
    outputs = _build_outputs(paths)
    if args.write:
        _write_outputs(outputs, paths.output_dir)
        _check_outputs(outputs, paths.output_dir)
    else:
        _check_outputs(outputs, paths.output_dir)
    _print_hashes(outputs, paths.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
