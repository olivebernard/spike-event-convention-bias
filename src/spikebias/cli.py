"""Command-line entry points for smoke, bounded runs, and reproduction."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .controls import (
    analytic_controls,
    exact_upcrossing,
    shape_only_prc_control,
    synthetic_pair_event_times,
)
from .events import CONVENTION_IDS, calibrate_derivative_threshold, detect_events
from .metrics import (
    classify_prc,
    synchrony_ranking_reversal,
    van_rossum_distance,
)
from .rerun import read_rerun_report, validate_confirmatory_rerun
from .runner import run_bounded


def smoke_checks() -> dict[str, Any]:
    controls = analytic_controls()
    transverse = controls["transverse"].trajectory
    derivative_threshold = calibrate_derivative_threshold(transverse)
    counts = {
        convention: len(
            detect_events(
                transverse,
                convention,
                derivative_threshold=derivative_threshold,
                merge_window=0.0,
            ).events
        )
        for convention in CONVENTION_IDS
    }
    if set(counts.values()) != {3}:
        raise RuntimeError(f"transverse control event counts differ: {counts}")
    expected_mid = exact_upcrossing(8.0, 2.0, 0.0)
    observed_mid = detect_events(transverse, "vth_mid_root").times[0]
    if abs(observed_mid - expected_mid) > 1e-8:
        raise RuntimeError("dense root detector missed analytic middle-threshold truth")
    grazing = controls["grazing"].trajectory
    if len(detect_events(grazing, "vth_mid_root").events) != 0:
        raise RuntimeError("grazing tangency was incorrectly counted as an upward crossing")
    if len(detect_events(grazing, "vpeak_quadratic").events) != 1:
        raise RuntimeError("grazing voltage maximum was not retained")
    doublet = controls["close_doublet"].trajectory
    if len(detect_events(doublet, "vpeak_quadratic", merge_window=0.0).events) != 2:
        raise RuntimeError("close doublet was not resolved without merging")
    if len(detect_events(doublet, "vpeak_quadratic", merge_window=1.0).events) != 1:
        raise RuntimeError("primary merge window did not merge close doublet")

    prc = shape_only_prc_control()
    peak_class = classify_prc(prc["peak_shift"], error_budget=1e-6)
    middle_class = classify_prc(prc["middle_threshold_shift"], error_budget=1e-6)
    if (peak_class, middle_class) != ("type_i", "type_ii"):
        raise RuntimeError("shape-only PRC positive-control reversal was not recovered")

    pairs = synthetic_pair_event_times()
    tau = 1.0
    distances = {
        key: van_rossum_distance(*trains, tau=tau) for key, trains in pairs.items()
    }
    reversal = synchrony_ranking_reversal(
        (distances["peak_condition_a"], distances["peak_condition_b"]),
        (distances["mid_condition_a"], distances["mid_condition_b"]),
        tie_budget=0.0,
    )
    if not reversal:
        raise RuntimeError("synthetic-pair synchrony ranking reversal was not recovered")
    return {
        "status": "ok",
        "transverse_counts": counts,
        "analytic_mid_error": abs(observed_mid - expected_mid),
        "grazing_mid_count": 0,
        "doublet_primary_count": 1,
        "prc_classes": [peak_class, middle_class],
        "synthetic_pair_ranking_reversal": reversal,
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="spikebias")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("smoke", help="run deterministic analytic controls")
    for name in ("run", "reproduce"):
        command = subparsers.add_parser(name, help=f"{name} a bounded frozen configuration")
        command.add_argument("--config", required=True, type=Path)
        command.add_argument("--output-root", type=Path, default=Path("results/raw"))
        command.add_argument(
            "--max-cells",
            type=int,
            default=None,
            help="optional explicit development bound; omitted means the complete matrix",
        )
        command.add_argument("--max-reference-points", type=int, default=5_000_000)
    rerun = subparsers.add_parser(
        "validate-rerun",
        help="execute or compare an immutable governed confirmatory rerun",
    )
    rerun.add_argument("--baseline-manifest", required=True, type=Path)
    rerun.add_argument(
        "--candidate-manifest",
        type=Path,
        help="existing immutable rerun manifest; omitted executes the frozen config",
    )
    rerun.add_argument("--config", type=Path)
    rerun.add_argument("--repository", type=Path, default=Path("."))
    rerun.add_argument("--output-root", type=Path, default=Path("results/reruns"))
    rerun.add_argument("--report", type=Path)
    rerun.add_argument("--failure-ledger", type=Path)
    rerun.add_argument("--retry-of")
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    try:
        if arguments.command == "smoke":
            print(json.dumps(smoke_checks(), sort_keys=True))
            return 0
        if arguments.command == "validate-rerun":
            report_path = validate_confirmatory_rerun(
                arguments.baseline_manifest,
                candidate_manifest_path=arguments.candidate_manifest,
                config_path=arguments.config,
                repository=arguments.repository,
                output_root=arguments.output_root,
                report_path=arguments.report,
                failure_ledger=arguments.failure_ledger,
                retry_of=arguments.retry_of,
            )
            report = read_rerun_report(report_path)
            print(report_path)
            return 0 if report["gate"]["passed"] else 3
        manifest = run_bounded(
            arguments.config,
            output_root=arguments.output_root,
            max_cells=arguments.max_cells,
            max_reference_points=arguments.max_reference_points,
        )
        print(manifest)
        return 0
    except (OSError, RuntimeError, ValueError) as error:
        print(f"spikebias: {type(error).__name__}: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
