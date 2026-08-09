"""Independent coverage audit for the frozen burst-label endpoint.

The confirmatory pair metric compares burst labels only for matched events.
This audit reconstructs burst calls for every primary event set and exposes
whether the endpoint ever entered a positive state, plus how many otherwise
evaluable pair rows contained unmatched events outside that label comparison.
It does not alter the immutable confirmatory ledger.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from spikebias.path_safety import (
    prepare_empty_output_directory,
    resolve_inside,
    write_new_bytes,
)

ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "confirmatory-20260729T231645.375807Z"
DEFAULT_RAW_MANIFEST = ROOT / "results" / "raw" / RUN_ID / "manifest.json"
DEFAULT_ANALYSIS_MANIFEST = (
    ROOT / "results" / "derived" / RUN_ID / "analysis_manifest.json"
)
DEFAULT_OUTPUT_DIR = ROOT / "results" / "validation" / "endpoint-coverage-confirmatory"

EVENT_SET_COLUMNS = (
    "run_id",
    "cell_id",
    "model",
    "regime",
    "stratum_id",
    "stratum_type",
    "sample_mode",
    "sample_interval",
    "convention_id",
    "event_count",
    "burst_cutoff",
    "minimum_isi",
    "short_edge_count",
    "positive_burst",
)


class EndpointCoverageError(RuntimeError):
    """Raised when a frozen input or coverage invariant fails."""


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise EndpointCoverageError(f"{path} must contain a JSON object")
    return value


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _canonical_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        + "\n"
    ).encode("utf-8")


def _csv_bytes(rows: list[dict[str, Any]]) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(
        stream,
        fieldnames=EVENT_SET_COLUMNS,
        extrasaction="raise",
        lineterminator="\n",
    )
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def _positive_burst(
    times: list[float],
    *,
    cutoff: float,
    minimum_spikes: int,
) -> tuple[bool, int, float | None]:
    events = np.asarray(times, dtype=float)
    if len(events) < 2:
        return False, 0, None
    intervals = np.diff(events)
    if np.any(intervals <= 0):
        raise EndpointCoverageError("event times are not strictly increasing")
    short = intervals <= cutoff
    run = 0
    positive = False
    for is_short in short:
        run = run + 1 if bool(is_short) else 0
        if run + 1 >= minimum_spikes:
            positive = True
    return positive, int(short.sum()), float(np.min(intervals))


def _validate_inputs(
    raw_manifest_path: Path,
    analysis_manifest_path: Path,
) -> tuple[dict[str, Any], dict[str, Any], Path, Path, str]:
    raw = _read_json(raw_manifest_path)
    analysis = _read_json(analysis_manifest_path)
    run_id = str(raw.get("run_id", ""))
    if not run_id or raw.get("status") != "complete":
        raise EndpointCoverageError("selected raw manifest is not a completed run")
    raw_sha = _sha256_file(raw_manifest_path)
    if (
        analysis.get("run_id") != run_id
        or analysis.get("source_manifest_sha256") != raw_sha
    ):
        raise EndpointCoverageError("analysis manifest does not bind the raw run")
    raw_dir = raw_manifest_path.parent
    derived_dir = analysis_manifest_path.parent
    for name, expected in sorted(raw["artifact_checksums"].items()):
        artifact = resolve_inside(raw_dir, name, "raw artifact path")
        if _sha256_file(artifact) != expected:
            raise EndpointCoverageError(f"raw artifact checksum mismatch: {name}")
    for name, expected in sorted(analysis["output_checksums"].items()):
        artifact = resolve_inside(derived_dir, name, "derived artifact path")
        if _sha256_file(artifact) != expected:
            raise EndpointCoverageError(f"derived artifact checksum mismatch: {name}")
    return raw, analysis, raw_dir, derived_dir, run_id


def _event_set_rows(
    raw_manifest: dict[str, Any],
    raw_dir: Path,
    run_id: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for entry in raw_manifest["cell_ledger"]:
        if entry.get("status") != "complete":
            continue
        cell_path = resolve_inside(raw_dir, entry.get("artifact_path"), "cell artifact path")
        cell = _read_json(cell_path)
        if "pairwise_comparisons" not in cell:
            continue
        burst_rule = cell["burst_rule"]
        cutoff = float(burst_rule["max_within_burst_isi"])
        minimum_spikes = int(burst_rule["min_spikes"])
        strata: list[tuple[str, str, str, Any, dict[str, Any]]] = [
            ("dense_reference", "dense", "", "", cell["conventions"])
        ]
        strata.extend(
            (
                str(stratum_id),
                "sampled",
                str(stratum_id).split(":", maxsplit=1)[0],
                str(stratum_id).split(":", maxsplit=1)[1],
                stratum["conventions"],
            )
            for stratum_id, stratum in cell["sampling_strata"].items()
        )
        for stratum_id, stratum_type, sample_mode, sample_interval, conventions in strata:
            for convention_id, convention in conventions.items():
                times = [float(event["time"]) for event in convention["events"]]
                positive, short_edges, minimum_isi = _positive_burst(
                    times,
                    cutoff=cutoff,
                    minimum_spikes=minimum_spikes,
                )
                rows.append(
                    {
                        "run_id": run_id,
                        "cell_id": cell["cell_id"],
                        "model": cell["model"],
                        "regime": cell["regime"],
                        "stratum_id": stratum_id,
                        "stratum_type": stratum_type,
                        "sample_mode": sample_mode,
                        "sample_interval": sample_interval,
                        "convention_id": convention_id,
                        "event_count": len(times),
                        "burst_cutoff": format(cutoff, ".17g"),
                        "minimum_isi": (
                            "" if minimum_isi is None else format(minimum_isi, ".17g")
                        ),
                        "short_edge_count": short_edges,
                        "positive_burst": str(positive).lower(),
                    }
                )
    rows.sort(
        key=lambda row: (
            row["cell_id"],
            row["stratum_type"],
            row["sample_mode"],
            float(row["sample_interval"]) if row["sample_interval"] != "" else -1.0,
            row["convention_id"],
        )
    )
    return rows


def _build_summary(
    event_sets: list[dict[str, Any]],
    pair_rows: list[dict[str, str]],
    *,
    run_id: str,
    raw_manifest_path: Path,
    analysis_manifest_path: Path,
    derived_dir: Path,
) -> dict[str, Any]:
    positive = sum(row["positive_burst"] == "true" for row in event_sets)
    any_short = sum(int(row["short_edge_count"]) > 0 for row in event_sets)
    burst_values = [row["burst_label_change_fraction"] for row in pair_rows]
    evaluable = [row for row in pair_rows if row["burst_label_change_fraction"] != ""]
    unavailable = [row for row in pair_rows if row["burst_label_change_fraction"] == ""]
    changed = [
        row
        for row in evaluable
        if float(row["burst_label_change_fraction"]) != 0.0
    ]
    evaluable_with_unmatched = [
        row for row in evaluable if float(row["unmatched_fraction"]) > 0.0
    ]
    classifications = Counter(row["classification"] for row in evaluable_with_unmatched)

    if len(event_sets) != 1200:
        raise EndpointCoverageError(f"expected 1,200 event sets, observed {len(event_sets)}")
    if (positive, any_short) != (0, 0):
        raise EndpointCoverageError(
            "the frozen coverage audit no longer has the recorded all-negative design"
        )
    if (len(pair_rows), len(evaluable), len(unavailable), len(changed)) != (
        4200,
        3595,
        605,
        0,
    ):
        raise EndpointCoverageError("burst pair denominator or outcome drift")
    if len(evaluable_with_unmatched) != 188:
        raise EndpointCoverageError("matched-label comparison limitation count drift")
    if any(value not in {"", "0", "0.0"} for value in burst_values):
        raise EndpointCoverageError("unexpected nonzero burst-label value")

    return {
        "schema_version": 1,
        "artifact_status": "POST_CONFIRMATORY_ENDPOINT_COVERAGE_AUDIT",
        "input_run_id": run_id,
        "burst_rule": {
            "minimum_events": 3,
            "maximum_within_burst_isi_fraction": 0.5,
            "boundary": "inclusive",
        },
        "event_set_coverage": {
            "total_primary_event_sets": len(event_sets),
            "positive_burst_event_sets": positive,
            "event_sets_with_any_within_cutoff_isi": any_short,
        },
        "pair_metric_coverage": {
            "total_pair_rows": len(pair_rows),
            "evaluable_matched_label_rows": len(evaluable),
            "unavailable_rows": len(unavailable),
            "changed_rows": len(changed),
            "evaluable_rows_with_unmatched_events_excluded_from_label_fraction": len(
                evaluable_with_unmatched
            ),
            "classification_of_evaluable_rows_with_unmatched_events": {
                key: classifications.get(key, 0)
                for key in ("safe", "timing_sensitive", "unsafe", "non_evaluable")
            },
        },
        "interpretation": (
            "The 0/3595 matched-label result reflects zero positive burst-state "
            "coverage and is noninformative about burst-classification robustness."
        ),
        "input_checksums": {
            "raw_manifest.json": _sha256_file(raw_manifest_path),
            "analysis_manifest.json": _sha256_file(analysis_manifest_path),
            "pairwise_comparisons.csv": _sha256_file(
                derived_dir / "pairwise_comparisons.csv"
            ),
        },
    }


def _output_payloads(
    raw_manifest_path: Path,
    analysis_manifest_path: Path,
) -> dict[str, bytes]:
    raw, _, raw_dir, derived_dir, run_id = _validate_inputs(
        raw_manifest_path, analysis_manifest_path
    )
    event_sets = _event_set_rows(raw, raw_dir, run_id)
    pair_rows = _read_csv(derived_dir / "pairwise_comparisons.csv")
    summary = _build_summary(
        event_sets,
        pair_rows,
        run_id=run_id,
        raw_manifest_path=raw_manifest_path,
        analysis_manifest_path=analysis_manifest_path,
        derived_dir=derived_dir,
    )
    table_payload = _csv_bytes(event_sets)
    summary_payload = _canonical_json_bytes(summary)
    generator_path = Path(__file__).resolve()
    manifest = {
        "schema_version": 1,
        "artifact_status": "POST_CONFIRMATORY_ENDPOINT_COVERAGE_AUDIT",
        "deterministic": True,
        "input_run_id": run_id,
        "generator": {
            "path": "validation/endpoint_coverage_audit.py",
            "sha256": _sha256_file(generator_path),
        },
        "input_checksums": summary["input_checksums"],
        "output_checksums": {
            "burst_event_sets.csv": _sha256_bytes(table_payload),
            "summary.json": _sha256_bytes(summary_payload),
        },
    }
    return {
        "burst_event_sets.csv": table_payload,
        "summary.json": summary_payload,
        "manifest.json": _canonical_json_bytes(manifest),
    }


def _write_payloads(output_dir: Path, payloads: dict[str, bytes]) -> None:
    output_dir = prepare_empty_output_directory(output_dir)
    for name, payload in payloads.items():
        write_new_bytes(output_dir / name, payload)


def _check_payloads(output_dir: Path, payloads: dict[str, bytes]) -> None:
    for name, expected in payloads.items():
        path = output_dir / name
        if not path.is_file() or path.read_bytes() != expected:
            raise EndpointCoverageError(
                f"generated output is missing or not byte-identical: {path}"
            )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Audit whether the frozen burst endpoint entered a positive state."
    )
    parser.add_argument("--repository-root", type=Path, default=ROOT)
    parser.add_argument("--raw-manifest", type=Path)
    parser.add_argument("--analysis-manifest", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--check", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    repository_root = args.repository_root.resolve()
    raw_manifest = (
        args.raw_manifest.resolve()
        if args.raw_manifest
        else repository_root / "results" / "raw" / RUN_ID / "manifest.json"
    )
    analysis_manifest = (
        args.analysis_manifest.resolve()
        if args.analysis_manifest
        else repository_root
        / "results"
        / "derived"
        / RUN_ID
        / "analysis_manifest.json"
    )
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir
        else repository_root
        / "results"
        / "validation"
        / "endpoint-coverage-confirmatory"
    )
    try:
        payloads = _output_payloads(raw_manifest, analysis_manifest)
        if args.check:
            _check_payloads(output_dir, payloads)
            print("Endpoint coverage audit: PASS (all outputs byte-identical)")
        else:
            _write_payloads(output_dir, payloads)
            print(output_dir / "manifest.json")
    except (EndpointCoverageError, KeyError, OSError, ValueError) as error:
        print(
            f"endpoint_coverage_audit: {type(error).__name__}: {error}",
            file=__import__("sys").stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
