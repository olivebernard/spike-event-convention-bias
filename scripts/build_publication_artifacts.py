"""Build checksum-gated, deterministic manuscript figures, tables, and result macros.

The command consumes one immutable confirmatory run, its governed derived analysis, and
its governed rerun report.  Frozen publication inputs are the defaults and retain exact
top-level digest gates.  Explicit replacement inputs are accepted for clean-room
reproduction and are validated through their internal checksum maps, cross-manifest
provenance, central denominators, and classification partitions.

Examples
--------
Build the publication artifacts:

    uv run python scripts/build_publication_artifacts.py --repository-root .

Build twice in isolated temporary roots, require byte-identical outputs, then publish:

    uv run python scripts/build_publication_artifacts.py --repository-root . \
        --verify-determinism

Recompute in isolation and byte-compare with the checked-in publication artifacts:

    uv run python scripts/build_publication_artifacts.py --repository-root . --check
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

plt.switch_backend("Agg")


GENERATOR_SCHEMA_VERSION = 2
BASELINE_RUN_ID = "confirmatory-20260729T231645.375807Z"
BASELINE_MANIFEST_REL = Path("results/raw") / BASELINE_RUN_ID / "manifest.json"
ANALYSIS_DIR_REL = Path("results/derived") / BASELINE_RUN_ID
ANALYSIS_MANIFEST_REL = ANALYSIS_DIR_REL / "analysis_manifest.json"
ANALYSIS_TABLES_REL = ANALYSIS_DIR_REL / "analysis_tables.json"
RERUN_REPORT_REL = Path(
    "results/raw/"
    "rerun-validation-20260729T232446.026974Z__"
    "confirmatory-20260729T232446.136534Z.json"
)
EDGE_SENSITIVITY_MANIFEST_REL = Path(
    "results/exploratory/edge-censor-confirmatory/manifest.json"
)
ENDPOINT_COVERAGE_MANIFEST_REL = Path(
    "results/validation/endpoint-coverage-confirmatory/manifest.json"
)
REFERENCE_CHARACTERIZATION_MANIFEST_REL = Path(
    "results/validation/reference-characterization-confirmatory/manifest.json"
)
NUMERICAL_BOUNDARY_MANIFEST_REL = Path(
    "results/exploratory/numerical-boundary-confirmatory/manifest.json"
)
GRID_PHASE_MANIFEST_REL = Path(
    "results/exploratory/grid-phase-confirmatory/manifest.json"
)

FROZEN_SHA256 = {
    BASELINE_MANIFEST_REL.as_posix(): (
        "5723be1cdc22f813cd595de64e50eb056143daf66b6649b840cfd3ebe2110304"
    ),
    ANALYSIS_MANIFEST_REL.as_posix(): (
        "dd326442e57df2d4f2785ae8ba64dd4e97efbb13e039e5466cea217886144eb2"
    ),
    RERUN_REPORT_REL.as_posix(): (
        "9ec76b8d540141d2231bf3fe09ad218f78456adb33df6cd00d235105c55c1b86"
    ),
    EDGE_SENSITIVITY_MANIFEST_REL.as_posix(): (
        "51dcd8d52e90fb56a015ec7faf12117e30a432c6275bc4695990a22b38eff275"
    ),
    ENDPOINT_COVERAGE_MANIFEST_REL.as_posix(): (
        "cebde7c7d9f9e095217cdcc8dab47dacdf36950c26786a980d8e3d89c795a067"
    ),
    REFERENCE_CHARACTERIZATION_MANIFEST_REL.as_posix(): (
        "24185eb239e171c16130b26eefeb977afff06d96ccc2e73ec2202d2c11b158d6"
    ),
    NUMERICAL_BOUNDARY_MANIFEST_REL.as_posix(): (
        "72f42b1e6c3664f45ce93f9560eacf2e0ad36642fed0bda6e9363fabe28ea4a4"
    ),
    GRID_PHASE_MANIFEST_REL.as_posix(): (
        "69adf492cdb3a55236932df27d9be71e640a0548c990db321377ea42bbec0ac0"
    ),
}

CLASS_ORDER = ("safe", "timing_sensitive", "unsafe", "non_evaluable")
CLASS_GLYPHS = {
    "safe": "W",
    "timing_sensitive": "T",
    "unsafe": "E",
    "non_evaluable": "NE",
}
CLASS_LABELS = {
    "safe": "Within tolerance",
    "timing_sensitive": "Timing-discordant",
    "unsafe": "Event-set-discordant",
    "non_evaluable": "Non-evaluable",
}
CLASS_COLORS = {
    "safe": "#3978A8",
    "timing_sensitive": "#E3B341",
    "unsafe": "#D55E2A",
    "non_evaluable": "#B8BEC7",
}
INK = "#252A31"
MUTED = "#626B75"
GRID = "#D9DDE2"
BLUE = "#3978A8"
ORANGE = "#D55E2A"
GOLD = "#E3B341"

CELL_ORDER = (
    "hindmarsh_rose:bursting",
    "hodgkin_huxley:near_threshold",
    "hodgkin_huxley:tonic",
    "izhikevich:regular_spiking",
    "morris_lecar:near_threshold",
    "morris_lecar:tonic",
    "analytic:transverse",
    "analytic:asymmetric",
    "analytic:grazing",
    "analytic:close_doublet",
)
CELL_LABELS = {
    "hindmarsh_rose:bursting": "Hindmarsh–Rose — I=3.25",
    "hodgkin_huxley:near_threshold": "Hodgkin–Huxley — I=6.5",
    "hodgkin_huxley:tonic": "Hodgkin–Huxley — I=10",
    "izhikevich:regular_spiking": "Izhikevich — RS parameters, I=10",
    "morris_lecar:near_threshold": "Morris–Lecar — I=90",
    "morris_lecar:tonic": "Morris–Lecar — I=110",
    "analytic:transverse": "Analytic — transverse",
    "analytic:asymmetric": "Analytic — asymmetric",
    "analytic:grazing": "Analytic — grazing",
    "analytic:close_doublet": "Analytic — close doublet",
}
CELL_SHORT_LABELS = {
    "hindmarsh_rose:bursting": "HR I=3.25",
    "hodgkin_huxley:near_threshold": "HH I=6.5",
    "hodgkin_huxley:tonic": "HH I=10",
    "izhikevich:regular_spiking": "IZH RS",
    "morris_lecar:near_threshold": "ML I=90",
    "morris_lecar:tonic": "ML I=110",
    "analytic:transverse": "A transverse",
    "analytic:asymmetric": "A asymmetric",
    "analytic:grazing": "A grazing",
    "analytic:close_doublet": "A doublet",
}
CELL_POINT_COLORS = {
    cell_id: color
    for cell_id, color in zip(
        CELL_ORDER,
        (
            "#6A3D9A",
            "#1F78B4",
            "#A6CEE3",
            "#33A02C",
            "#E31A1C",
            "#FB9A99",
            "#FF7F00",
            "#FDBF6F",
            "#B15928",
            "#666666",
        ),
        strict=True,
    )
}
INTERVALS = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0)
LOCALIZATION_PAIR_IDS = (
    "vth_mid_root__vs__vth_mid_grid",
    "vth_mid_root__vs__vth_mid_linear",
    "vth_mid_grid__vs__vth_mid_linear",
)
THRESHOLD_PAIR_IDS = (
    "vth_low_root__vs__vth_mid_root",
    "vth_low_root__vs__vth_high_root",
    "vth_mid_root__vs__vth_high_root",
)
CONVENTION_ORDER = (
    "vth_low_root",
    "vth_mid_root",
    "vth_high_root",
    "vth_mid_grid",
    "vth_mid_linear",
    "vpeak_quadratic",
    "dvdt_peak_quadratic",
    "dvdt_threshold_linear",
)

PUBLICATION_FILES = (
    "manuscript/result_macros.tex",
    "manuscript/figures/figure1_operating_map.pdf",
    "manuscript/figures/figure1_operating_map.png",
    "manuscript/figures/figure2_timing_sampling.pdf",
    "manuscript/figures/figure2_timing_sampling.png",
    "manuscript/figures/figure3_controls.pdf",
    "manuscript/figures/figure3_controls.png",
    "manuscript/figures/figure4_event_rasters.pdf",
    "manuscript/figures/figure4_event_rasters.png",
    "manuscript/figures/figure_s1_worst_pair_envelope.pdf",
    "manuscript/figures/figure_s1_worst_pair_envelope.png",
    "manuscript/figures/figure_s2_timing_sampling.pdf",
    "manuscript/figures/figure_s2_timing_sampling.png",
    "manuscript/generated/figure1_operating_map_source.csv",
    "manuscript/generated/figure2_timing_sampling_source.csv",
    "manuscript/generated/figure3_prc_source.csv",
    "manuscript/generated/figure3_synchrony_source.csv",
    "manuscript/generated/figure4_event_rasters_source.csv",
    "manuscript/generated/figure_s1_worst_pair_envelope_source.csv",
    "manuscript/generated/figure_s2_timing_sampling_source.csv",
    "manuscript/generated/table_model_summary_source.csv",
    "manuscript/generated/table_sampling_map_source.csv",
    "manuscript/generated/table_full_design_source.csv",
    "manuscript/generated/table_rerun_source.csv",
    "manuscript/generated/table_edge_sensitivity_source.csv",
    "manuscript/generated/table_contrast_decomposition_source.csv",
    "manuscript/generated/table_refinement_source.csv",
    "manuscript/generated/table_derivative_thresholds_source.csv",
    "manuscript/generated/table_reference_characterization_source.csv",
    "manuscript/generated/table_burst_coverage_source.csv",
    "manuscript/generated/table_numerical_boundary_source.csv",
    "manuscript/generated/table_model_summary.tex",
    "manuscript/generated/table_sampling_map.tex",
    "manuscript/generated/table_full_design.tex",
    "manuscript/generated/table_rerun.tex",
    "manuscript/generated/table_edge_sensitivity.tex",
    "manuscript/generated/table_contrast_decomposition.tex",
    "manuscript/generated/table_refinement.tex",
    "manuscript/generated/table_derivative_thresholds.tex",
    "manuscript/generated/table_reference_characterization.tex",
    "manuscript/generated/table_burst_coverage.tex",
    "manuscript/generated/table_numerical_boundary.tex",
    "manuscript/generated/artifact_manifest.json",
)


class PublicationBuildError(RuntimeError):
    """Raised when a frozen input or publication invariant is violated."""


@dataclass(frozen=True)
class ValidatedSources:
    """In-memory view of checksum-validated publication inputs."""

    analysis_manifest: dict[str, Any]
    analysis_tables_document: dict[str, Any]
    raw_manifest: dict[str, Any]
    rerun_report: dict[str, Any]
    prc_artifact: dict[str, Any]
    edge_sensitivity_manifest: dict[str, Any]
    edge_sensitivity_summary: dict[str, Any]
    endpoint_coverage_manifest: dict[str, Any]
    endpoint_coverage_summary: dict[str, Any]
    reference_characterization_manifest: dict[str, Any]
    reference_characterization_rows: list[dict[str, Any]]
    numerical_boundary_manifest: dict[str, Any]
    numerical_boundary_summary: dict[str, Any]
    numerical_boundary_timing_rows: list[dict[str, Any]]
    numerical_boundary_matcher_rows: list[dict[str, Any]]
    grid_phase_manifest: dict[str, Any]
    grid_phase_summary: dict[str, Any]
    grid_phase_rows: list[dict[str, Any]]
    raw_dir: Path
    selected_sources: dict[str, dict[str, Any]]
    verification_counts: dict[str, int]

    @property
    def tables(self) -> dict[str, list[dict[str, Any]]]:
        return self.analysis_tables_document["tables"]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PublicationBuildError(f"Cannot read canonical JSON {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise PublicationBuildError(f"Expected a JSON object at {path}")
    return value


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise PublicationBuildError(message)


def _validate_digest(path: Path, expected: str, label: str) -> None:
    _require(path.is_file(), f"Missing {label}: {path}")
    observed = _sha256(path)
    _require(
        observed == expected,
        f"{label} checksum mismatch: expected {expected}, observed {observed} ({path})",
    )


def _resolve_inside(root: Path, relative: Any, label: str) -> Path:
    """Resolve an untrusted manifest path without permitting root escape."""

    if not isinstance(relative, str) or not relative:
        raise PublicationBuildError(f"{label} must be a non-empty relative path")
    relative_path = Path(relative)
    if relative_path.is_absolute():
        raise PublicationBuildError(f"{label} must be relative")
    resolved_root = root.resolve()
    candidate = (resolved_root / relative_path).resolve()
    try:
        candidate.relative_to(resolved_root)
    except ValueError as exc:
        raise PublicationBuildError(f"{label} escapes its declared root") from exc
    return candidate


def _selected_source(
    repository_root: Path,
    path: Path,
    default_relative: Path,
) -> dict[str, Any]:
    """Describe a selected source without leaking host-specific paths."""

    resolved = path.resolve()
    try:
        display_path = resolved.relative_to(repository_root).as_posix()
    except ValueError:
        display_path = resolved.as_posix()
    return {
        "path": display_path,
        "sha256": _sha256(resolved),
        "frozen_default": resolved == (repository_root / default_relative).resolve(),
    }


def _validate_frozen_default(
    repository_root: Path,
    path: Path,
    default_relative: Path,
    label: str,
) -> None:
    """Apply the archived top-level digest gate only to the frozen default path."""

    if path.resolve() == (repository_root / default_relative).resolve():
        _validate_digest(
            path,
            FROZEN_SHA256[default_relative.as_posix()],
            f"frozen {label}",
        )


def validate_sources(
    repository_root: Path,
    raw_manifest_path: Path | None = None,
    analysis_manifest_path: Path | None = None,
    derived_dir: Path | None = None,
    rerun_report_path: Path | None = None,
    edge_sensitivity_manifest_path: Path | None = None,
    endpoint_coverage_manifest_path: Path | None = None,
    reference_characterization_manifest_path: Path | None = None,
    numerical_boundary_manifest_path: Path | None = None,
    grid_phase_manifest_path: Path | None = None,
) -> ValidatedSources:
    """Validate selected source hashes and return parsed canonical inputs."""

    repository_root = repository_root.resolve()
    raw_manifest_path = (
        repository_root / BASELINE_MANIFEST_REL
        if raw_manifest_path is None
        else raw_manifest_path.resolve()
    )
    if derived_dir is None:
        analysis_dir = (
            repository_root / ANALYSIS_DIR_REL
            if analysis_manifest_path is None
            else analysis_manifest_path.resolve().parent
        )
    else:
        analysis_dir = derived_dir.resolve()
    analysis_manifest_path = (
        analysis_dir / "analysis_manifest.json"
        if analysis_manifest_path is None
        else analysis_manifest_path.resolve()
    )
    analysis_tables_path = analysis_dir / "analysis_tables.json"
    rerun_report_path = (
        repository_root / RERUN_REPORT_REL
        if rerun_report_path is None
        else rerun_report_path.resolve()
    )
    edge_manifest_path = (
        repository_root / EDGE_SENSITIVITY_MANIFEST_REL
        if edge_sensitivity_manifest_path is None
        else edge_sensitivity_manifest_path.resolve()
    )
    endpoint_manifest_path = (
        repository_root / ENDPOINT_COVERAGE_MANIFEST_REL
        if endpoint_coverage_manifest_path is None
        else endpoint_coverage_manifest_path.resolve()
    )
    reference_manifest_path = (
        repository_root / REFERENCE_CHARACTERIZATION_MANIFEST_REL
        if reference_characterization_manifest_path is None
        else reference_characterization_manifest_path.resolve()
    )
    numerical_boundary_manifest_path = (
        repository_root / NUMERICAL_BOUNDARY_MANIFEST_REL
        if numerical_boundary_manifest_path is None
        else numerical_boundary_manifest_path.resolve()
    )
    grid_phase_manifest_path = (
        repository_root / GRID_PHASE_MANIFEST_REL
        if grid_phase_manifest_path is None
        else grid_phase_manifest_path.resolve()
    )

    _validate_frozen_default(
        repository_root,
        raw_manifest_path,
        BASELINE_MANIFEST_REL,
        "raw manifest",
    )
    _validate_frozen_default(
        repository_root,
        analysis_manifest_path,
        ANALYSIS_MANIFEST_REL,
        "analysis manifest",
    )
    _validate_frozen_default(
        repository_root,
        rerun_report_path,
        RERUN_REPORT_REL,
        "rerun report",
    )
    _validate_frozen_default(
        repository_root,
        edge_manifest_path,
        EDGE_SENSITIVITY_MANIFEST_REL,
        "post-hoc exploratory edge-sensitivity manifest",
    )
    _validate_frozen_default(
        repository_root,
        endpoint_manifest_path,
        ENDPOINT_COVERAGE_MANIFEST_REL,
        "endpoint-coverage manifest",
    )
    _validate_frozen_default(
        repository_root,
        reference_manifest_path,
        REFERENCE_CHARACTERIZATION_MANIFEST_REL,
        "reference-characterization manifest",
    )
    _validate_frozen_default(
        repository_root,
        numerical_boundary_manifest_path,
        NUMERICAL_BOUNDARY_MANIFEST_REL,
        "post-hoc numerical-boundary manifest",
    )
    _validate_frozen_default(
        repository_root,
        grid_phase_manifest_path,
        GRID_PHASE_MANIFEST_REL,
        "post-confirmatory grid-phase manifest",
    )

    _require(raw_manifest_path.is_file(), f"Missing raw manifest: {raw_manifest_path}")
    _require(
        analysis_manifest_path.is_file(),
        f"Missing analysis manifest: {analysis_manifest_path}",
    )
    _require(rerun_report_path.is_file(), f"Missing rerun report: {rerun_report_path}")
    _require(
        edge_manifest_path.is_file(),
        f"Missing edge-sensitivity manifest: {edge_manifest_path}",
    )
    _require(
        endpoint_manifest_path.is_file(),
        f"Missing endpoint-coverage manifest: {endpoint_manifest_path}",
    )
    _require(
        reference_manifest_path.is_file(),
        f"Missing reference-characterization manifest: {reference_manifest_path}",
    )
    _require(
        numerical_boundary_manifest_path.is_file(),
        f"Missing numerical-boundary manifest: {numerical_boundary_manifest_path}",
    )
    _require(
        grid_phase_manifest_path.is_file(),
        f"Missing grid-phase manifest: {grid_phase_manifest_path}",
    )

    analysis_manifest = _read_json(analysis_manifest_path)
    raw_manifest = _read_json(raw_manifest_path)
    analysis_tables_document = _read_json(analysis_tables_path)
    rerun_report = _read_json(rerun_report_path)
    edge_manifest = _read_json(edge_manifest_path)
    endpoint_manifest = _read_json(endpoint_manifest_path)
    reference_manifest = _read_json(reference_manifest_path)
    numerical_boundary_manifest = _read_json(numerical_boundary_manifest_path)
    grid_phase_manifest = _read_json(grid_phase_manifest_path)

    run_id = raw_manifest.get("run_id")
    _require(isinstance(run_id, str) and bool(run_id), "Raw run ID is absent")
    _require(analysis_manifest.get("run_id") == run_id, "Analysis/raw run ID mismatch")
    _require(raw_manifest.get("status") == "complete", "Baseline raw run is not complete")
    raw_manifest_sha256 = _sha256(raw_manifest_path)
    _require(
        analysis_manifest.get("source_manifest_sha256") == raw_manifest_sha256,
        "Analysis manifest does not point to the selected raw manifest",
    )
    _require(
        analysis_tables_document.get("source_manifest_sha256") == raw_manifest_sha256,
        "Analysis tables do not point to the selected raw manifest",
    )
    _require(
        analysis_tables_document.get("run_id") == run_id,
        "Analysis table/raw run ID mismatch",
    )

    raw_dir = raw_manifest_path.parent
    raw_checksums = raw_manifest.get("artifact_checksums", {})
    _require(
        isinstance(raw_checksums, dict) and raw_checksums,
        "Raw artifact checksum map is absent",
    )
    for name, expected in sorted(raw_checksums.items()):
        _validate_digest(
            _resolve_inside(raw_dir, name, "baseline artifact path"),
            expected,
            f"baseline artifact {name}",
        )
    config_path = _resolve_inside(
        repository_root, raw_manifest["config_path"], "raw-run configuration path"
    )
    _validate_digest(
        config_path,
        raw_manifest["config_sha256"],
        "selected raw-run configuration",
    )

    derived_checksums = analysis_manifest.get("output_checksums", {})
    _require(isinstance(derived_checksums, dict), "Derived output checksum map is absent")
    for name, expected in sorted(derived_checksums.items()):
        _validate_digest(
            _resolve_inside(analysis_dir, name, "derived analysis output path"),
            expected,
            f"derived analysis output {name}",
        )
    _require(
        derived_checksums.get("analysis_tables.json")
        == _sha256(analysis_tables_path),
        "analysis_tables.json is not bound by the analysis manifest",
    )

    baseline_report_path = _resolve_inside(
        repository_root, rerun_report["baseline_manifest"], "rerun baseline manifest path"
    )
    candidate_report_path = _resolve_inside(
        repository_root, rerun_report["candidate_manifest"], "rerun candidate manifest path"
    )
    _validate_digest(
        baseline_report_path,
        rerun_report["baseline_manifest_sha256"],
        "rerun baseline manifest",
    )
    _validate_digest(
        candidate_report_path,
        rerun_report["candidate_manifest_sha256"],
        "rerun candidate manifest",
    )
    _require(
        baseline_report_path.resolve() == raw_manifest_path.resolve(),
        "Rerun report baseline is not the frozen publication baseline",
    )

    candidate_manifest = _read_json(candidate_report_path)
    _require(candidate_manifest.get("status") == "complete", "Rerun candidate is incomplete")
    candidate_checksums = candidate_manifest.get("artifact_checksums", {})
    _require(isinstance(candidate_checksums, dict), "Candidate artifact checksum map is absent")
    for name, expected in sorted(candidate_checksums.items()):
        _validate_digest(
            _resolve_inside(candidate_report_path.parent, name, "rerun candidate artifact path"),
            expected,
            f"rerun candidate artifact {name}",
        )

    provenance_checks = rerun_report.get("provenance", {}).get("checks", [])
    _require(rerun_report.get("provenance", {}).get("passed") is True, "Rerun provenance failed")
    _require(
        provenance_checks and all(item.get("passed") is True for item in provenance_checks),
        "At least one rerun provenance check failed",
    )
    _require(rerun_report.get("gate", {}).get("passed") is True, "Rerun gate failed")

    prc_name = next(
        (
            entry["artifact_path"]
            for entry in raw_manifest["cell_ledger"]
            if entry["cell_id"] == "analytic:shape_only_prc"
        ),
        None,
    )
    _require(prc_name is not None, "PRC artifact is absent from the raw cell ledger")
    prc_path = raw_dir / prc_name
    _validate_digest(prc_path, raw_checksums[prc_name], "exact PRC artifact")
    prc_artifact = _read_json(prc_path)
    _require(prc_artifact.get("phase_count") == 16, "Exact PRC phase count drift")

    _require(edge_manifest.get("post_hoc") is True, "Edge sensitivity is not labelled post-hoc")
    _require(
        edge_manifest.get("artifact_status") == "POST_HOC_EXPLORATORY",
        "Edge sensitivity is not labelled exploratory",
    )
    _require(
        edge_manifest.get("deterministic") is True
        and edge_manifest.get("input_run_id") == run_id,
        "Edge-sensitivity manifest determinism or selected source run ID mismatch",
    )
    edge_generator = edge_manifest.get("generator", {})
    edge_generator_path = repository_root / edge_generator.get("path", "")
    _validate_digest(
        edge_generator_path,
        edge_generator.get("sha256", ""),
        "edge-sensitivity generator",
    )
    expected_edge_inputs = {
        "derived_analysis_manifest.json": _sha256(analysis_manifest_path),
        "derived_pairwise_comparisons.csv": _sha256(
            analysis_dir / "pairwise_comparisons.csv"
        ),
        "derived_stratum_classifications.csv": _sha256(
            analysis_dir / "stratum_classifications.csv"
        ),
        "frozen_confirmatory_config": _sha256(config_path),
        "raw_manifest.json": raw_manifest_sha256,
    }
    _require(
        edge_manifest.get("input_checksums") == expected_edge_inputs,
        "Edge-sensitivity input checksum map drift",
    )
    edge_output_checksums = edge_manifest.get("output_checksums", {})
    _require(
        isinstance(edge_output_checksums, dict) and edge_output_checksums,
        "Edge-sensitivity output checksum map is absent",
    )
    for name, expected in sorted(edge_output_checksums.items()):
        _validate_digest(
            _resolve_inside(edge_manifest_path.parent, name, "edge-sensitivity output path"),
            expected,
            f"edge-sensitivity output {name}",
        )
    edge_summary = _read_json(edge_manifest_path.parent / "summary.json")
    _require(
        edge_summary.get("rule", {}).get("post_hoc") is True,
        "Edge-sensitivity summary rule is not labelled post-hoc",
    )
    _require(
        edge_summary.get("artifact_status") == "POST_HOC_EXPLORATORY",
        "Edge-sensitivity summary is not labelled exploratory",
    )

    _require(
        endpoint_manifest.get("artifact_status")
        == "POST_CONFIRMATORY_ENDPOINT_COVERAGE_AUDIT"
        and endpoint_manifest.get("deterministic") is True
        and endpoint_manifest.get("input_run_id") == run_id,
        "Endpoint-coverage manifest status, determinism, or run ID mismatch",
    )
    endpoint_generator = endpoint_manifest.get("generator", {})
    endpoint_generator_path = repository_root / endpoint_generator.get("path", "")
    _validate_digest(
        endpoint_generator_path,
        endpoint_generator.get("sha256", ""),
        "endpoint-coverage generator",
    )
    expected_endpoint_inputs = {
        "analysis_manifest.json": _sha256(analysis_manifest_path),
        "pairwise_comparisons.csv": _sha256(
            analysis_dir / "pairwise_comparisons.csv"
        ),
        "raw_manifest.json": raw_manifest_sha256,
    }
    _require(
        endpoint_manifest.get("input_checksums") == expected_endpoint_inputs,
        "Endpoint-coverage input checksum map drift",
    )
    endpoint_output_checksums = endpoint_manifest.get("output_checksums", {})
    _require(
        isinstance(endpoint_output_checksums, dict)
        and endpoint_output_checksums,
        "Endpoint-coverage output checksum map is absent",
    )
    for name, expected in sorted(endpoint_output_checksums.items()):
        _validate_digest(
            _resolve_inside(endpoint_manifest_path.parent, name, "endpoint-coverage output path"),
            expected,
            f"endpoint-coverage output {name}",
        )
    endpoint_summary = _read_json(endpoint_manifest_path.parent / "summary.json")
    _require(
        endpoint_summary.get("artifact_status")
        == "POST_CONFIRMATORY_ENDPOINT_COVERAGE_AUDIT"
        and endpoint_summary.get("input_run_id") == run_id,
        "Endpoint-coverage summary status or run ID mismatch",
    )

    _require(
        reference_manifest.get("artifact_status")
        == "POST_CONFIRMATORY_REPORTING_VALIDATION"
        and reference_manifest.get("deterministic") is True
        and reference_manifest.get("input_run_id") == run_id,
        "Reference-characterization manifest status, determinism, or run ID mismatch",
    )
    reference_generator = reference_manifest.get("generator", {})
    reference_generator_path = repository_root / reference_generator.get("path", "")
    _validate_digest(
        reference_generator_path,
        reference_generator.get("sha256", ""),
        "reference-characterization generator",
    )
    models_config_path = repository_root / "configs" / "models.yaml"
    _validate_digest(
        models_config_path,
        raw_manifest["input_checksums"]["models_config"],
        "frozen models configuration",
    )
    _require(
        reference_manifest.get("raw_manifest_sha256") == raw_manifest_sha256
        and reference_manifest.get("models_config_sha256")
        == _sha256(models_config_path)
        and reference_manifest.get("source_code_commit")
        == raw_manifest.get("code_commit"),
        "Reference-characterization provenance drift",
    )
    reference_output_checksums = reference_manifest.get("output_checksums", {})
    _require(
        isinstance(reference_output_checksums, dict)
        and reference_output_checksums,
        "Reference-characterization output checksum map is absent",
    )
    for name, expected in sorted(reference_output_checksums.items()):
        _validate_digest(
            _resolve_inside(
                reference_manifest_path.parent,
                name,
                "reference-characterization output path",
            ),
            expected,
            f"reference-characterization output {name}",
        )
    reference_characterization_path = (
        reference_manifest_path.parent / "reference_characterization.csv"
    )
    reference_characterization_rows = pd.read_csv(
        reference_characterization_path
    ).to_dict(orient="records")
    _require(
        len(reference_characterization_rows) == 6
        and reference_manifest.get("trajectory_count") == 6
        and reference_manifest.get("invariants", {}).get(
            "all_rebuilt_trajectory_checksums_match"
        )
        is True,
        "Reference-characterization coverage or checksum replay drift",
    )

    _require(
        numerical_boundary_manifest.get("artifact_status")
        == "POST_HOC_NUMERICAL_AUDIT"
        and numerical_boundary_manifest.get("post_hoc") is True
        and numerical_boundary_manifest.get("deterministic") is True
        and numerical_boundary_manifest.get("input_run_id") == run_id,
        "Numerical-boundary manifest status, determinism, or run ID mismatch",
    )
    numerical_boundary_generator = numerical_boundary_manifest.get("generator", {})
    numerical_boundary_generator_path = (
        repository_root / numerical_boundary_generator.get("path", "")
    )
    _validate_digest(
        numerical_boundary_generator_path,
        numerical_boundary_generator.get("sha256", ""),
        "numerical-boundary generator",
    )
    expected_numerical_boundary_inputs = {
        "raw_manifest.json": raw_manifest_sha256,
        "analysis_manifest.json": _sha256(analysis_manifest_path),
        "pairwise_comparisons.csv": _sha256(
            analysis_dir / "pairwise_comparisons.csv"
        ),
        "matching_sensitivity.csv": _sha256(
            analysis_dir / "matching_sensitivity.csv"
        ),
    }
    _require(
        numerical_boundary_manifest.get("input_checksums")
        == expected_numerical_boundary_inputs,
        "Numerical-boundary input checksum map drift",
    )
    numerical_boundary_output_checksums = numerical_boundary_manifest.get(
        "output_checksums", {}
    )
    _require(
        isinstance(numerical_boundary_output_checksums, dict)
        and numerical_boundary_output_checksums,
        "Numerical-boundary output checksum map is absent",
    )
    for name, expected in sorted(numerical_boundary_output_checksums.items()):
        _validate_digest(
            _resolve_inside(
                numerical_boundary_manifest_path.parent,
                name,
                "numerical-boundary output path",
            ),
            expected,
            f"numerical-boundary output {name}",
        )
    numerical_boundary_summary = _read_json(
        numerical_boundary_manifest_path.parent / "summary.json"
    )
    _require(
        numerical_boundary_summary.get("artifact_status")
        == "POST_HOC_NUMERICAL_AUDIT"
        and numerical_boundary_summary.get("post_hoc") is True
        and numerical_boundary_summary.get("input_run_id") == run_id,
        "Numerical-boundary summary status or run ID mismatch",
    )
    numerical_boundary_timing_rows = pd.read_csv(
        numerical_boundary_manifest_path.parent / "timing_boundary_rows.csv"
    ).to_dict(orient="records")
    numerical_boundary_matcher_rows = pd.read_csv(
        numerical_boundary_manifest_path.parent / "matcher_boundary_rows.csv"
    ).to_dict(orient="records")

    _require(
        grid_phase_manifest.get("artifact_status")
        == "POST_CONFIRMATORY_SENSITIVITY"
        and grid_phase_manifest.get("input_run_id") == run_id,
        "Grid-phase manifest status or run ID mismatch",
    )
    grid_phase_generator = grid_phase_manifest.get("generator", {})
    _validate_digest(
        repository_root / grid_phase_generator.get("path", ""),
        grid_phase_generator.get("sha256", ""),
        "grid-phase generator",
    )
    expected_grid_phase_inputs = {
        "configs/confirmatory.yaml": _sha256(config_path),
        "configs/models.yaml": _sha256(models_config_path),
        raw_manifest_path.relative_to(repository_root).as_posix(): raw_manifest_sha256,
    }
    _require(
        grid_phase_manifest.get("input_checksums") == expected_grid_phase_inputs,
        "Grid-phase input checksum map drift",
    )
    grid_phase_output_checksums = grid_phase_manifest.get("output_checksums", {})
    _require(
        isinstance(grid_phase_output_checksums, dict) and grid_phase_output_checksums,
        "Grid-phase output checksum map is absent",
    )
    for name, expected in sorted(grid_phase_output_checksums.items()):
        _validate_digest(
            _resolve_inside(
                grid_phase_manifest_path.parent,
                name,
                "grid-phase output path",
            ),
            expected,
            f"grid-phase output {name}",
        )
    grid_phase_summary = _read_json(grid_phase_manifest_path.parent / "summary.json")
    _require(
        grid_phase_summary.get("artifact_status")
        == "POST_CONFIRMATORY_SENSITIVITY"
        and grid_phase_summary.get("post_hoc") is True
        and grid_phase_summary.get("input_run_id") == run_id
        and grid_phase_summary.get("zero_phase_reproduction", {}).get("passed") is True,
        "Grid-phase summary status, source, or phase-zero replay failed",
    )
    grid_phase_rows = pd.read_csv(
        grid_phase_manifest_path.parent / "grid_phase_pairwise.csv"
    ).to_dict(orient="records")
    _require(len(grid_phase_rows) == 31_360, "Grid-phase pair-row denominator drift")

    expected_rows = analysis_manifest.get("table_row_counts", {})
    tables = analysis_tables_document.get("tables", {})
    _require(isinstance(tables, dict), "Analysis table collection is absent")
    for table_name, expected_count in sorted(expected_rows.items()):
        _require(table_name in tables, f"Missing analysis table {table_name}")
        _require(
            len(tables[table_name]) == expected_count,
            f"{table_name} row count drift: {len(tables[table_name])} != {expected_count}",
        )

    return ValidatedSources(
        analysis_manifest=analysis_manifest,
        analysis_tables_document=analysis_tables_document,
        raw_manifest=raw_manifest,
        rerun_report=rerun_report,
        prc_artifact=prc_artifact,
        edge_sensitivity_manifest=edge_manifest,
        edge_sensitivity_summary=edge_summary,
        endpoint_coverage_manifest=endpoint_manifest,
        endpoint_coverage_summary=endpoint_summary,
        reference_characterization_manifest=reference_manifest,
        reference_characterization_rows=reference_characterization_rows,
        numerical_boundary_manifest=numerical_boundary_manifest,
        numerical_boundary_summary=numerical_boundary_summary,
        numerical_boundary_timing_rows=numerical_boundary_timing_rows,
        numerical_boundary_matcher_rows=numerical_boundary_matcher_rows,
        grid_phase_manifest=grid_phase_manifest,
        grid_phase_summary=grid_phase_summary,
        grid_phase_rows=grid_phase_rows,
        raw_dir=raw_dir,
        selected_sources={
            "raw_manifest": _selected_source(
                repository_root, raw_manifest_path, BASELINE_MANIFEST_REL
            ),
            "analysis_manifest": _selected_source(
                repository_root, analysis_manifest_path, ANALYSIS_MANIFEST_REL
            ),
            "rerun_report": _selected_source(
                repository_root, rerun_report_path, RERUN_REPORT_REL
            ),
            "edge_sensitivity_manifest": _selected_source(
                repository_root,
                edge_manifest_path,
                EDGE_SENSITIVITY_MANIFEST_REL,
            ),
            "endpoint_coverage_manifest": _selected_source(
                repository_root,
                endpoint_manifest_path,
                ENDPOINT_COVERAGE_MANIFEST_REL,
            ),
            "reference_characterization_manifest": _selected_source(
                repository_root,
                reference_manifest_path,
                REFERENCE_CHARACTERIZATION_MANIFEST_REL,
            ),
            "numerical_boundary_manifest": _selected_source(
                repository_root,
                numerical_boundary_manifest_path,
                NUMERICAL_BOUNDARY_MANIFEST_REL,
            ),
            "grid_phase_manifest": _selected_source(
                repository_root,
                grid_phase_manifest_path,
                GRID_PHASE_MANIFEST_REL,
            ),
        },
        verification_counts={
            "baseline_artifacts": len(raw_checksums),
            "derived_outputs": len(derived_checksums),
            "candidate_artifacts": len(candidate_checksums),
            "rerun_provenance_checks": len(provenance_checks),
            "edge_sensitivity_inputs": len(expected_edge_inputs),
            "edge_sensitivity_outputs": len(edge_output_checksums),
            "edge_sensitivity_generators": 1,
            "endpoint_coverage_inputs": len(expected_endpoint_inputs),
            "endpoint_coverage_outputs": len(endpoint_output_checksums),
            "endpoint_coverage_generators": 1,
            "reference_characterization_inputs": 2,
            "reference_characterization_outputs": len(
                reference_output_checksums
            ),
            "reference_characterization_generators": 1,
            "numerical_boundary_inputs": len(
                expected_numerical_boundary_inputs
            ),
            "numerical_boundary_outputs": len(
                numerical_boundary_output_checksums
            ),
            "numerical_boundary_generators": 1,
            "grid_phase_inputs": len(expected_grid_phase_inputs),
            "grid_phase_outputs": len(grid_phase_output_checksums),
            "grid_phase_generators": 1,
        },
    )


def _frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame.from_records(rows)


def _classification_counts(frame: pd.DataFrame) -> dict[str, int]:
    counts = frame["classification"].value_counts(dropna=False).to_dict()
    return {name: int(counts.get(name, 0)) for name in CLASS_ORDER}


def _contrast_decomposition(pair: pd.DataFrame) -> pd.DataFrame:
    observed_ids = set(pair["pair_id"])
    _require(
        set(LOCALIZATION_PAIR_IDS) <= observed_ids,
        "One or more prespecified same-middle-threshold localization pair IDs are absent",
    )
    _require(
        set(THRESHOLD_PAIR_IDS) <= observed_ids,
        "One or more prespecified root threshold-level pair IDs are absent",
    )
    rows: list[dict[str, Any]] = []
    all_pair_ids = tuple(dict.fromkeys(pair["pair_id"].tolist()))
    residual_pair_ids = tuple(
        pair_id
        for pair_id in all_pair_ids
        if pair_id not in set(LOCALIZATION_PAIR_IDS) | set(THRESHOLD_PAIR_IDS)
    )
    _require(len(residual_pair_ids) == 22, "Residual predicate/feature pair inventory drift")
    for contrast, pair_ids in (
        ("localization_only", LOCALIZATION_PAIR_IDS),
        ("threshold_level_definition", THRESHOLD_PAIR_IDS),
        ("predicate_or_feature", residual_pair_ids),
    ):
        canonical = pair[(pair["model"] != "analytic") & pair["pair_id"].isin(pair_ids)]
        _require(
            set(canonical["pair_id"]) == set(pair_ids),
            f"Canonical {contrast} pair-ID inventory drift",
        )
        for stratum_scope in ("dense", "sampled"):
            subset = canonical[canonical["stratum_type"] == stratum_scope]
            counts = _classification_counts(subset)
            rows.append(
                {
                    "contrast": contrast,
                    "explicit_pair_ids": ";".join(pair_ids),
                    "scope": "canonical",
                    "stratum_scope": stratum_scope,
                    "pair_rows": len(subset),
                    "safe": counts["safe"],
                    "timing_sensitive": counts["timing_sensitive"],
                    "unsafe": counts["unsafe"],
                    "non_evaluable": counts["non_evaluable"],
                }
            )
    frame = pd.DataFrame(rows)
    expected = {
        ("localization_only", "dense"): (18, 18, 0, 0, 0),
        ("localization_only", "sampled"): (252, 177, 57, 0, 18),
        ("threshold_level_definition", "dense"): (18, 2, 16, 0, 0),
        ("threshold_level_definition", "sampled"): (252, 11, 183, 48, 10),
        ("predicate_or_feature", "dense"): (132, 24, 108, 0, 0),
        ("predicate_or_feature", "sampled"): (1848, 177, 1345, 260, 66),
    }
    for row in frame.itertuples(index=False):
        observed = (
            row.pair_rows,
            row.safe,
            row.timing_sensitive,
            row.unsafe,
            row.non_evaluable,
        )
        _require(
            observed == expected[(row.contrast, row.stratum_scope)],
            f"Contrast decomposition drift for {row.contrast}/{row.stratum_scope}: "
            f"{observed}",
        )
    return frame


def _priority_diagnostics(strata: pd.DataFrame) -> dict[str, int]:
    with_ne = strata[strata["non_evaluable_pair_count"] > 0]
    unsafe_with_ne = with_ne[with_ne["classification"] == "unsafe"]
    diagnostics = {
        "strata_with_any_non_evaluable": len(with_ne),
        "unsafe_strata_with_non_evaluable": len(unsafe_with_ne),
        "non_evaluable_pairs_masked_by_unsafe": int(
            unsafe_with_ne["non_evaluable_pair_count"].sum()
        ),
    }
    _require(
        diagnostics
        == {
            "strata_with_any_non_evaluable": 25,
            "unsafe_strata_with_non_evaluable": 20,
            "non_evaluable_pairs_masked_by_unsafe": 72,
        },
        f"Stratum-priority missingness diagnostic drift: {diagnostics}",
    )
    return diagnostics


def _assert_publication_invariants(sources: ValidatedSources) -> dict[str, int]:
    """Recompute and freeze central denominators used in the manuscript."""

    tables = sources.tables
    pair = _frame(tables["pairwise_comparisons"])
    strata = _frame(tables["stratum_classifications"])
    matcher = _frame(tables["matching_sensitivity"])
    merge = _frame(tables["dense_merge_sensitivity"])
    refinement = _frame(tables["calibration_refinement"])
    contrast_decomposition = _contrast_decomposition(pair)
    priority_diagnostics = _priority_diagnostics(strata)

    _require(len(pair) == 4200, "Pair-row denominator must be 4,200")
    pair_counts = _classification_counts(pair)
    _require(
        pair_counts == {
            "safe": 571,
            "timing_sensitive": 2836,
            "unsafe": 581,
            "non_evaluable": 212,
        },
        f"Pair classification partition drift: {pair_counts}",
    )
    boundary = sources.numerical_boundary_summary
    boundary_complete = boundary["complete_design"]
    boundary_tighter = boundary["tighter_matcher"]
    boundary_canonical = boundary["canonical_primary_invariance"]
    _require(
        boundary_complete["denominator"] == 4200
        and boundary_complete["executed_primary_partition"]
        == {
            "safe": 571,
            "timing_sensitive": 2836,
            "unsafe": 581,
            "non_evaluable": 212,
        }
        and boundary_complete["interval_primary_partition"]
        == {
            "safe": 575,
            "timing_sensitive": 2832,
            "unsafe": 581,
            "non_evaluable": 212,
        }
        and boundary_complete["executed_to_interval_transitions"]
        == {"timing_sensitive->safe": 4}
        and boundary_complete["timing_affected_rows"] == 4,
        "Outward-interval primary classification correction drift",
    )
    _require(
        boundary_tighter["executed_partition"]
        == {
            "safe": 571,
            "timing_sensitive": 2571,
            "unsafe": 846,
            "non_evaluable": 212,
        }
        and boundary_tighter["interval_partition"]
        == {
            "safe": 575,
            "timing_sensitive": 2566,
            "unsafe": 847,
            "non_evaluable": 212,
        }
        and boundary_tighter["executed_to_interval_transitions"]
        == {"timing_sensitive->safe": 4, "timing_sensitive->unsafe": 1}
        and boundary_tighter["matcher_boundary_rows"] == 1
        and boundary_tighter["interval_primary_vs_tighter_changed_rows"] == 266
        and boundary_tighter["interval_primary_vs_tighter_transitions"]
        == {"timing_sensitive->unsafe": 266},
        "Outward-interval tighter-matcher correction drift",
    )
    _require(
        boundary_canonical["denominator"] == 2520
        and boundary_canonical["changed_rows"] == 0
        and boundary_canonical["unchanged"] is True
        and len(sources.numerical_boundary_timing_rows) == 4
        and len(sources.numerical_boundary_matcher_rows) == 1,
        "Numerical-boundary canonical invariance or affected-row coverage drift",
    )

    _require(len(strata) == 150, "Stratum denominator must be 150")
    stratum_counts = _classification_counts(strata)
    _require(
        stratum_counts
        == {"safe": 0, "timing_sensitive": 95, "unsafe": 50, "non_evaluable": 5},
        f"Stratum classification partition drift: {stratum_counts}",
    )
    _require(
        set(strata["cell_id"]) == set(CELL_ORDER),
        "Publication operating-map cell inventory drift",
    )

    dense = pair[pair["stratum_type"] == "dense"]
    sampled = pair[pair["stratum_type"] == "sampled"]
    dense_counts = _classification_counts(dense)
    sampled_counts = _classification_counts(sampled)
    _require(
        (len(dense), dense_counts)
        == (
            280,
            {"safe": 60, "timing_sensitive": 207, "unsafe": 12, "non_evaluable": 1},
        ),
        f"Dense pair partition drift: n={len(dense)}, counts={dense_counts}",
    )
    _require(
        (len(sampled), sampled_counts)
        == (
            3920,
            {"safe": 511, "timing_sensitive": 2629, "unsafe": 569, "non_evaluable": 211},
        ),
        f"Sampled pair partition drift: n={len(sampled)}, counts={sampled_counts}",
    )

    canonical_dense = pair[(pair["model"] != "analytic") & (pair["stratum_type"] == "dense")]
    canonical_sampled = pair[
        (pair["model"] != "analytic") & (pair["stratum_type"] == "sampled")
    ]
    _require(
        (len(canonical_dense), _classification_counts(canonical_dense))
        == (
            168,
            {"safe": 44, "timing_sensitive": 124, "unsafe": 0, "non_evaluable": 0},
        ),
        "Canonical dense pair partition drift",
    )
    canonical_dense_q95 = canonical_dense["q95_normalized_isi"].dropna().to_numpy(dtype=float)
    canonical_dense_quantiles = np.quantile(
        canonical_dense_q95, [0.5, 0.95, 1.0], method="linear"
    )
    _require(
        np.allclose(
            canonical_dense_quantiles,
            [0.015459664319522254, 0.10665652191576906, 0.17857343872022566],
            rtol=0,
            atol=5e-16,
        ),
        f"Canonical dense q95 summaries drift: {canonical_dense_quantiles.tolist()}",
    )
    _require(
        (len(canonical_sampled), _classification_counts(canonical_sampled))
        == (
            2352,
            {"safe": 365, "timing_sensitive": 1585, "unsafe": 308, "non_evaluable": 94},
        ),
        "Canonical sampled pair partition drift",
    )
    sampled_unsafe_cells = strata[
        (strata["model"] != "analytic")
        & (strata["stratum_type"] == "sampled")
        & (strata["classification"] == "unsafe")
    ]["cell_id"].nunique()
    _require(sampled_unsafe_cells == 6, "Not all six canonical cells have sampled unsafe strata")

    point = sampled[sampled["sample_mode"] == "point"]
    antialias = sampled[sampled["sample_mode"] == "antialias"]
    _require(
        (len(point), _classification_counts(point)["unsafe"], _classification_counts(point)[
            "non_evaluable"
        ])
        == (1960, 282, 9),
        "Point-sampled pair partition drift",
    )
    _require(
        (
            len(antialias),
            _classification_counts(antialias)["unsafe"],
            _classification_counts(antialias)["non_evaluable"],
        )
        == (1960, 287, 202),
        "Anti-aliased pair partition drift",
    )

    dense_lookup = dense.set_index(["cell_id", "pair_id"])["classification"]
    sampled_with_dense = sampled.copy()
    sampled_with_dense["dense_classification"] = [
        dense_lookup.loc[(cell_id, pair_id)]
        for cell_id, pair_id in zip(
            sampled_with_dense["cell_id"], sampled_with_dense["pair_id"], strict=True
        )
    ]
    sampled_new_unsafe = int(
        (
            (sampled_with_dense["classification"] == "unsafe")
            & (sampled_with_dense["dense_classification"] != "unsafe")
        ).sum()
    )
    _require(sampled_new_unsafe == 423, "Sampled-new-unsafe pair count drift")

    burst = pair["burst_label_change_fraction"]
    burst_evaluable = int(burst.notna().sum())
    burst_changed = int((burst.dropna() != 0).sum())
    burst_unavailable = int(burst.isna().sum())
    _require(
        (burst_changed, burst_evaluable, burst_unavailable) == (0, 3595, 605),
        "Burst-label availability or change count drift",
    )
    burst_coverage = sources.endpoint_coverage_summary
    event_set_coverage = burst_coverage["event_set_coverage"]
    pair_metric_coverage = burst_coverage["pair_metric_coverage"]
    _require(
        event_set_coverage
        == {
            "event_sets_with_any_within_cutoff_isi": 0,
            "positive_burst_event_sets": 0,
            "total_primary_event_sets": 1200,
        },
        "Burst event-set coverage drift",
    )
    _require(
        pair_metric_coverage["evaluable_matched_label_rows"] == 3595
        and pair_metric_coverage["unavailable_rows"] == 605
        and pair_metric_coverage["changed_rows"] == 0
        and pair_metric_coverage[
            "evaluable_rows_with_unmatched_events_excluded_from_label_fraction"
        ]
        == 188,
        "Burst matched-label coverage limitation drift",
    )

    matcher_changed = matcher[matcher["classification_changed"]]
    matcher_timing_to_unsafe = matcher_changed[
        (matcher_changed["primary_classification"] == "timing_sensitive")
        & (matcher_changed["sensitivity_classification"] == "unsafe")
    ]
    _require(
        len(matcher_changed) == len(matcher_timing_to_unsafe) == 265,
        "Tighter-matcher transition partition drift",
    )
    canonical_dense_tighter_unsafe = matcher[
        (matcher["model"] != "analytic")
        & (matcher["stratum_type"] == "dense")
        & (matcher["sensitivity_classification"] == "unsafe")
    ]
    _require(
        len(canonical_dense_tighter_unsafe) == 9,
        "Canonical dense tighter-matcher unsafe count drift",
    )

    merge_changed = merge[merge["primary_count_change_from_zero"] != 0]
    _require(len(merge) == 80 and len(merge_changed) == 8, "Merge sensitivity count drift")
    _require(
        set(merge_changed["cell_id"]) == {"analytic:close_doublet"}
        and set(merge_changed["primary_count_change_from_zero"]) == {-1},
        "Merge change is no longer confined to close-doublet zero-to-primary",
    )
    _require(
        int((merge["double_count_change_from_primary"] != 0).sum()) == 0,
        "Doubled merge window now changes an event count",
    )

    refinement_ok = refinement[
        refinement["refinement_accepted"] & refinement["stable_decrease"]
    ]
    _require(len(refinement) == len(refinement_ok) == 10, "Refinement acceptance drift")

    bootstrap = _frame(tables["bootstrap_intervals"])
    bootstrap_q95 = bootstrap[bootstrap["metric"] == "max_q95_normalized_isi"].iloc[0]
    _require(
        np.allclose(
            [
                bootstrap_q95["point_estimate"],
                bootstrap_q95["lower"],
                bootstrap_q95["upper"],
            ],
            [0.14575272395379268, 0.14570101886180903, 0.15717386908219938],
            rtol=0,
            atol=5e-16,
        ),
        "Bootstrap median max-q95 summary drift",
    )
    lomo = _frame(tables["leave_one_model_out"])
    lomo_q95 = lomo[lomo["metric"] == "max_q95_normalized_isi"]["estimate"]
    _require(
        math.isclose(float(lomo_q95.min()), 0.1155501905790106, rel_tol=0, abs_tol=5e-16)
        and math.isclose(
            float(lomo_q95.max()), 0.1506029574392314, rel_tol=0, abs_tol=5e-16
        ),
        "Leave-one-model-out median max-q95 range drift",
    )

    mid_linear = pair[pair["pair_id"] == "vth_mid_root__vs__vth_mid_linear"]
    high_dvdt = pair[pair["pair_id"] == "vth_high_root__vs__dvdt_peak_quadratic"]
    low_high = pair[pair["pair_id"] == "vth_low_root__vs__vth_high_root"]
    _require(
        (len(mid_linear), _classification_counts(mid_linear))
        == (
            150,
            {"safe": 119, "timing_sensitive": 8, "unsafe": 10, "non_evaluable": 13},
        ),
        "Middle-root versus middle-linear partition drift",
    )
    _require(
        len(high_dvdt) == 150 and _classification_counts(high_dvdt)["unsafe"] == 40,
        "High-threshold versus derivative-peak unsafe count drift",
    )
    _require(
        (len(low_high), _classification_counts(low_high))
        == (
            150,
            {"safe": 0, "timing_sensitive": 106, "unsafe": 39, "non_evaluable": 5},
        ),
        "Low-threshold versus high-threshold partition drift",
    )

    rerun = sources.rerun_report
    _require(
        rerun["selection"]["selected_cell_count"] == 12
        and rerun["exact_agreement"]["numerator"] == 12
        and rerun["exact_agreement"]["denominator"] == 12
        and rerun["accepted_agreement"]["numerator"] == 12
        and rerun["accepted_agreement"]["denominator"] == 12,
        "Governed rerun is no longer 12/12 exact",
    )

    edge = sources.edge_sensitivity_summary["denominators_and_classifications"][
        "canonical"
    ]
    _require(
        edge["pairs"]["denominator"] == 2352
        and edge["pairs"]["classification_before"]
        == {"safe": 365, "timing_sensitive": 1585, "unsafe": 308, "non_evaluable": 94}
        and edge["pairs"]["classification_after"]
        == {"safe": 365, "timing_sensitive": 1650, "unsafe": 243, "non_evaluable": 94},
        "Exploratory canonical sampled-pair edge sensitivity drift",
    )
    _require(
        edge["strata"]["denominator"] == 84
        and edge["strata"]["classification_before"]
        == {"safe": 0, "timing_sensitive": 59, "unsafe": 23, "non_evaluable": 2}
        and edge["strata"]["classification_after"]
        == {"safe": 0, "timing_sensitive": 64, "unsafe": 18, "non_evaluable": 2},
        "Exploratory canonical sampled-stratum edge sensitivity drift",
    )
    _require(
        edge["cells"]["denominator"] == 6
        and edge["cells"]["classification_before"]
        == {"safe": 0, "timing_sensitive": 0, "unsafe": 6, "non_evaluable": 0}
        and edge["cells"]["classification_after"]
        == {"safe": 0, "timing_sensitive": 2, "unsafe": 4, "non_evaluable": 0},
        "Exploratory canonical sampled-only cell-envelope edge sensitivity drift",
    )

    return {
        "pair_rows": len(pair),
        "boundary_primary_safe": boundary_complete[
            "interval_primary_partition"
        ]["safe"],
        "boundary_primary_timing_sensitive": boundary_complete[
            "interval_primary_partition"
        ]["timing_sensitive"],
        "boundary_primary_changed": boundary_complete[
            "timing_affected_rows"
        ],
        "boundary_tighter_changed": boundary_tighter[
            "interval_primary_vs_tighter_changed_rows"
        ],
        "boundary_matcher_rows": boundary_tighter["matcher_boundary_rows"],
        "boundary_canonical_changed": boundary_canonical["changed_rows"],
        "strata": len(strata),
        "canonical_cells": 6,
        "canonical_dense_pairs": len(canonical_dense),
        "canonical_sampled_pairs": len(canonical_sampled),
        "sampled_new_unsafe": sampled_new_unsafe,
        "burst_changed": burst_changed,
        "burst_evaluable": burst_evaluable,
        "burst_unavailable": burst_unavailable,
        "burst_event_sets": event_set_coverage["total_primary_event_sets"],
        "burst_positive_event_sets": event_set_coverage[
            "positive_burst_event_sets"
        ],
        "burst_event_sets_with_short_isi": event_set_coverage[
            "event_sets_with_any_within_cutoff_isi"
        ],
        "burst_evaluable_with_unmatched": pair_metric_coverage[
            "evaluable_rows_with_unmatched_events_excluded_from_label_fraction"
        ],
        "matcher_changed": len(matcher_changed),
        "canonical_dense_tighter_matcher_unsafe": len(canonical_dense_tighter_unsafe),
        "merge_rows": len(merge),
        "merge_changed": len(merge_changed),
        "refinement_accepted": len(refinement_ok),
        "edge_censor_canonical_sampled_unsafe": edge["pairs"]["classification_after"][
            "unsafe"
        ],
        "edge_censor_canonical_sampled_strata_unsafe": edge["strata"][
            "classification_after"
        ]["unsafe"],
        "edge_censor_canonical_cells_unsafe": edge["cells"]["classification_after"][
            "unsafe"
        ],
        "localization_dense_pairs": int(
            contrast_decomposition[
                (contrast_decomposition["contrast"] == "localization_only")
                & (contrast_decomposition["stratum_scope"] == "dense")
            ]["pair_rows"].iloc[0]
        ),
        "localization_sampled_pairs": int(
            contrast_decomposition[
                (contrast_decomposition["contrast"] == "localization_only")
                & (contrast_decomposition["stratum_scope"] == "sampled")
            ]["pair_rows"].iloc[0]
        ),
        "threshold_dense_pairs": int(
            contrast_decomposition[
                (contrast_decomposition["contrast"] == "threshold_level_definition")
                & (contrast_decomposition["stratum_scope"] == "dense")
            ]["pair_rows"].iloc[0]
        ),
        "threshold_sampled_pairs": int(
            contrast_decomposition[
                (contrast_decomposition["contrast"] == "threshold_level_definition")
                & (contrast_decomposition["stratum_scope"] == "sampled")
            ]["pair_rows"].iloc[0]
        ),
        **priority_diagnostics,
    }


def _canonical_json(path: Path, value: dict[str, Any]) -> None:
    _write_text(
        path,
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n",
    )


def _write_csv(path: Path, frame: pd.DataFrame) -> None:
    with _atomic_output_path(path) as temporary:
        frame.to_csv(
            temporary,
            index=False,
            encoding="utf-8",
            lineterminator="\n",
            float_format="%.17g",
            quoting=csv.QUOTE_MINIMAL,
            na_rep="",
        )


def _stratum_sort_key(row: pd.Series) -> int:
    if row["stratum_type"] == "dense":
        return 0
    mode_offset = 1 if row["sample_mode"] == "point" else 8
    interval_index = min(
        range(len(INTERVALS)),
        key=lambda index: abs(float(row["sample_interval"]) - INTERVALS[index]),
    )
    return mode_offset + interval_index


def _raw_standard_cells(sources: ValidatedSources) -> dict[str, dict[str, Any]]:
    artifacts: dict[str, dict[str, Any]] = {}
    for entry in sources.raw_manifest["cell_ledger"]:
        if entry.get("status") != "complete":
            continue
        path = _resolve_inside(
            sources.raw_dir,
            entry.get("artifact_path"),
            "raw cell-ledger artifact path",
        )
        cell = _read_json(path)
        if "pairwise_comparisons" in cell:
            artifacts[str(cell["cell_id"])] = cell
    _require(len(artifacts) == 10, "Expected ten standard raw cell artifacts")
    return artifacts


def _representative_event_rasters(
    sources: ValidatedSources,
    pair: pd.DataFrame,
) -> pd.DataFrame:
    """Select and expose one dense timing case and one sampled count-loss case."""

    dense_candidates = pair[
        (pair["model"] != "analytic")
        & (pair["stratum_type"] == "dense")
        & pair["q95_normalized_isi"].notna()
    ].sort_values(
        ["q95_normalized_isi", "cell_id", "pair_id"],
        ascending=[False, True, True],
        kind="mergesort",
    )
    sampled_candidates = pair[
        (pair["model"] != "analytic")
        & (pair["stratum_type"] == "sampled")
        & (pair["classification"] == "unsafe")
        & (pair["unmatched_fraction"] > 0)
    ].sort_values(
        ["unmatched_fraction", "cell_id", "stratum_id", "pair_id"],
        ascending=[False, True, True, True],
        kind="mergesort",
    )
    _require(
        not dense_candidates.empty and not sampled_candidates.empty,
        "Representative event-raster candidates are absent",
    )
    selections = (
        (
            "dense_max_q95",
            (
                "maximum q95/median-ISI among canonical dense pair rows; "
                "lexical tie order"
            ),
            dense_candidates.iloc[0],
        ),
        (
            "sampled_max_unmatched",
            (
                "maximum unmatched fraction among canonical sampled unsafe rows; "
                "lexical tie order"
            ),
            sampled_candidates.iloc[0],
        ),
    )
    _require(
        (
            selections[0][2]["cell_id"],
            selections[0][2]["stratum_id"],
            selections[0][2]["pair_id"],
        )
        == (
            "morris_lecar:near_threshold",
            "dense_reference",
            "vth_low_root__vs__vpeak_quadratic",
        ),
        "Dense representative selection drift",
    )
    _require(
        (
            selections[1][2]["cell_id"],
            selections[1][2]["stratum_id"],
            selections[1][2]["pair_id"],
        )
        == (
            "hindmarsh_rose:bursting",
            "antialias:1",
            "vth_high_root__vs__dvdt_peak_quadratic",
        ),
        "Sampled representative selection drift",
    )

    cells = _raw_standard_cells(sources)
    rows: list[dict[str, Any]] = []
    for case_id, selection_rule, selected in selections:
        cell = cells[str(selected["cell_id"])]
        stratum_id = str(selected["stratum_id"])
        if stratum_id == "dense_reference":
            conventions = cell["conventions"]
            comparisons = cell["pairwise_comparisons"]
            analysis_window = [
                min(
                    float(event["time"])
                    for convention in conventions.values()
                    for event in convention["events"]
                ),
                max(
                    float(event["time"])
                    for convention in conventions.values()
                    for event in convention["events"]
                ),
            ]
        else:
            stratum = cell["sampling_strata"][stratum_id]
            conventions = stratum["conventions"]
            comparisons = stratum["pairwise_comparisons"]
            analysis_window = [float(value) for value in stratum["analysis_window"]]
        comparison = comparisons[str(selected["pair_id"])]
        ledger = comparison["match_ledger"]
        if case_id == "dense_max_q95":
            matched = [
                operation for operation in ledger if operation["status"] == "matched"
            ]
            _require(bool(matched), "Dense representative has no matched operation")
            focal_operation = max(
                matched,
                key=lambda operation: (
                    abs(
                        float(operation["right_time"])
                        - float(operation["left_time"])
                    ),
                    -int(operation["left_index"]),
                ),
            )
            focal_time = 0.5 * (
                float(focal_operation["left_time"])
                + float(focal_operation["right_time"])
            )
        else:
            unmatched = [
                operation for operation in ledger if operation["status"] != "matched"
            ]
            _require(bool(unmatched), "Sampled representative has no unmatched operation")
            event_times = [
                float(
                    operation["left_time"]
                    if operation["left_time"] is not None
                    else operation["right_time"]
                )
                for operation in unmatched
            ]
            focal_time = min(event_times)
        reference_isi = float(cell["reference_median_isi"])
        window_start = max(float(analysis_window[0]), focal_time - 0.75 * reference_isi)
        window_end = min(float(analysis_window[1]), focal_time + 0.75 * reference_isi)
        left_id, right_id = str(selected["pair_id"]).split("__vs__", maxsplit=1)
        for convention_id in CONVENTION_ORDER:
            event_times = [
                float(event["time"])
                for event in conventions[convention_id]["events"]
                if window_start <= float(event["time"]) <= window_end
            ]
            if not event_times:
                rows.append(
                    {
                        "case_id": case_id,
                        "selection_rule": selection_rule,
                        "cell_id": selected["cell_id"],
                        "stratum_id": stratum_id,
                        "pair_id": selected["pair_id"],
                        "pair_classification": selected["classification"],
                        "unmatched_fraction": selected["unmatched_fraction"],
                        "q95_normalized_isi": selected["q95_normalized_isi"],
                        "reference_median_isi": reference_isi,
                        "focal_time": focal_time,
                        "window_start": window_start,
                        "window_end": window_end,
                        "convention_id": convention_id,
                        "selected_pair_member": convention_id in {left_id, right_id},
                        "event_present": False,
                        "event_time": np.nan,
                        "event_time_from_focal_isi": np.nan,
                    }
                )
                continue
            for event_time in event_times:
                rows.append(
                    {
                        "case_id": case_id,
                        "selection_rule": selection_rule,
                        "cell_id": selected["cell_id"],
                        "stratum_id": stratum_id,
                        "pair_id": selected["pair_id"],
                        "pair_classification": selected["classification"],
                        "unmatched_fraction": selected["unmatched_fraction"],
                        "q95_normalized_isi": selected["q95_normalized_isi"],
                        "reference_median_isi": reference_isi,
                        "focal_time": focal_time,
                        "window_start": window_start,
                        "window_end": window_end,
                        "convention_id": convention_id,
                        "selected_pair_member": convention_id in {left_id, right_id},
                        "event_present": True,
                        "event_time": event_time,
                        "event_time_from_focal_isi": (
                            event_time - focal_time
                        )
                        / reference_isi,
                    }
                )
    return pd.DataFrame(rows)


def _prepare_frames(
    sources: ValidatedSources,
) -> dict[str, pd.DataFrame]:
    tables = sources.tables
    strata = _frame(tables["stratum_classifications"]).copy()
    pair = _frame(tables["pairwise_comparisons"]).copy()
    contrast_decomposition = _contrast_decomposition(pair)

    cell_rank = {cell_id: index for index, cell_id in enumerate(CELL_ORDER)}
    strata["_cell_rank"] = strata["cell_id"].map(cell_rank)
    strata["_stratum_rank"] = strata.apply(_stratum_sort_key, axis=1)
    strata = strata.sort_values(["_cell_rank", "_stratum_rank"], kind="mergesort").reset_index(
        drop=True
    )

    operating_columns = [
        "run_id",
        "cell_id",
        "model",
        "regime",
        "stratum_id",
        "stratum_type",
        "sample_mode",
        "sample_interval",
        "classification",
        "pair_count",
        "safe_pair_count",
        "timing_sensitive_pair_count",
        "unsafe_pair_count",
        "non_evaluable_pair_count",
    ]
    operating = strata[operating_columns].copy()

    timing_columns = operating_columns[:8] + [
        "classification",
        "non_evaluable_pair_count",
        "max_q95_normalized_isi",
        "max_unmatched_fraction",
    ]
    timing = strata[timing_columns].copy()

    model_rows: list[dict[str, Any]] = []
    for cell_id in CELL_ORDER:
        cell = strata[strata["cell_id"] == cell_id]
        dense = cell[cell["stratum_type"] == "dense"].iloc[0]
        sampled = cell[cell["stratum_type"] == "sampled"]
        sampled_counts = _classification_counts(sampled)
        model_rows.append(
            {
                "cell_id": cell_id,
                "domain": (
                    "analytic control"
                    if cell_id.startswith("analytic:")
                    else "canonical model"
                ),
                "dense_classification": dense["classification"],
                "sampled_strata": len(sampled),
                "sampled_safe": sampled_counts["safe"],
                "sampled_timing_sensitive": sampled_counts["timing_sensitive"],
                "sampled_unsafe": sampled_counts["unsafe"],
                "sampled_non_evaluable": sampled_counts["non_evaluable"],
                "max_q95_normalized_isi": cell["max_q95_normalized_isi"].max(),
                "max_unmatched_fraction": cell["max_unmatched_fraction"].max(),
            }
        )
    model_summary = pd.DataFrame(model_rows)

    sampling_rows: list[dict[str, Any]] = []
    for rank in range(15):
        group = strata[strata["_stratum_rank"] == rank]
        _require(len(group) == 10, f"Operating-map stratum rank {rank} does not contain 10 cells")
        counts = _classification_counts(group)
        first = group.iloc[0]
        sampling_rows.append(
            {
                "stratum_id": first["stratum_id"],
                "sampling_mode": "dense" if rank == 0 else first["sample_mode"],
                "output_interval": np.nan if rank == 0 else first["sample_interval"],
                "cells": len(group),
                "safe": counts["safe"],
                "timing_sensitive": counts["timing_sensitive"],
                "unsafe": counts["unsafe"],
                "non_evaluable": counts["non_evaluable"],
            }
        )
    sampling_map = pd.DataFrame(sampling_rows)

    full_design = strata[
        [
            "run_id",
            "cell_id",
            "model",
            "regime",
            "stratum_id",
            "stratum_type",
            "sample_mode",
            "sample_interval",
            "classification",
            "pair_count",
            "safe_pair_count",
            "timing_sensitive_pair_count",
            "unsafe_pair_count",
            "non_evaluable_pair_count",
            "max_q95_normalized_isi",
            "max_unmatched_fraction",
            "max_absolute_count_change",
            "max_burst_label_change_fraction",
        ]
    ].copy()

    prc = sources.prc_artifact
    prc_frame = pd.DataFrame(
        {
            "run_id": sources.raw_manifest["run_id"],
            "phase": prc["phase"],
            "peak_shift": prc["peak_shift"],
            "middle_threshold_shift": prc["middle_threshold_shift"],
            "difference": prc["comparison"]["difference"],
            "error_budget": prc["error_budget"],
        }
    )
    synchrony = _frame(tables["synthetic_synchrony_controls"]).sort_values(
        "tau", kind="mergesort"
    )

    report = sources.rerun_report
    checks = report["provenance"]["checks"]
    rerun_rows = [
        {
            "item": "baseline_manifest_sha256",
            "value": report["baseline_manifest_sha256"],
            "numerator": "",
            "denominator": "",
            "passed": True,
        },
        {
            "item": "candidate_manifest_sha256",
            "value": report["candidate_manifest_sha256"],
            "numerator": "",
            "denominator": "",
            "passed": True,
        },
        {
            "item": "selected_cells",
            "value": "",
            "numerator": report["selection"]["selected_cell_count"],
            "denominator": report["selection"]["eligible_cell_count"],
            "passed": True,
        },
        {
            "item": "exact_hash_agreement",
            "value": "",
            "numerator": report["exact_agreement"]["numerator"],
            "denominator": report["exact_agreement"]["denominator"],
            "passed": report["exact_agreement"]["numerator"]
            == report["exact_agreement"]["denominator"],
        },
        {
            "item": "tolerance_fallbacks",
            "value": "",
            "numerator": report["event_time_fallback"]["required_cells"],
            "denominator": report["selection"]["selected_cell_count"],
            "passed": report["event_time_fallback"]["all_required_passed"],
        },
        {
            "item": "provenance_checks",
            "value": "",
            "numerator": sum(bool(item["passed"]) for item in checks),
            "denominator": len(checks),
            "passed": report["provenance"]["passed"],
        },
        {
            "item": "rerun_gate",
            "value": "PASS" if report["gate"]["passed"] else "FAIL",
            "numerator": report["accepted_agreement"]["numerator"],
            "denominator": report["accepted_agreement"]["denominator"],
            "passed": report["gate"]["passed"],
        },
    ]
    rerun = pd.DataFrame(rerun_rows)

    edge_canonical = sources.edge_sensitivity_summary[
        "denominators_and_classifications"
    ]["canonical"]
    edge_rows: list[dict[str, Any]] = []
    for key, label in (
        ("pairs", "sampled convention-pair rows"),
        ("strata", "sampled stratum envelopes"),
        ("cells", "sampled-only cell envelopes"),
    ):
        record = edge_canonical[key]
        before = record["classification_before"]
        after = record["classification_after"]
        edge_rows.append(
            {
                "artifact_status": "POST_HOC_EXPLORATORY",
                "scope": "canonical",
                "endpoint": label,
                "denominator": record["denominator"],
                "before_safe": before["safe"],
                "before_timing_sensitive": before["timing_sensitive"],
                "before_unsafe": before["unsafe"],
                "before_non_evaluable": before["non_evaluable"],
                "after_safe": after["safe"],
                "after_timing_sensitive": after["timing_sensitive"],
                "after_unsafe": after["unsafe"],
                "after_non_evaluable": after["non_evaluable"],
            }
        )
    edge_sensitivity = pd.DataFrame(edge_rows)

    refinement = _frame(tables["calibration_refinement"]).copy()
    derivative_thresholds = refinement[
        [
            "cell_id",
            "model",
            "regime",
            "derivative_threshold",
            "upstroke_peak_derivative_proxy",
            "derivative_calibration",
            "trajectory_checksum",
        ]
    ].copy()
    derivative_thresholds["derivative_unit"] = derivative_thresholds["model"].map(
        {
            "analytic": "model-voltage / model-time",
            "hodgkin_huxley": "mV / ms",
            "morris_lecar": "mV / ms",
            "izhikevich": "mV / ms",
            "hindmarsh_rose": "model-voltage / model-time",
        }
    )
    derivative_thresholds["calibration_formula"] = (
        "0.20 x median positive derivative maximum, one maximum per "
        "reference-event cycle"
    )
    derivative_thresholds["sampling_policy"] = (
        "same frozen physical level for dense, point, and zero-phase low-pass strata"
    )

    reference_characterization = pd.DataFrame.from_records(
        sources.reference_characterization_rows
    )
    _require(
        set(reference_characterization["cell_id"]) == set(CELL_ORDER[:6]),
        "Reference-characterization cell inventory drift",
    )
    burst_summary = sources.endpoint_coverage_summary
    burst_coverage = pd.DataFrame(
        [
            {
                "artifact_status": burst_summary["artifact_status"],
                "event_sets": burst_summary["event_set_coverage"][
                    "total_primary_event_sets"
                ],
                "positive_event_sets": burst_summary["event_set_coverage"][
                    "positive_burst_event_sets"
                ],
                "event_sets_with_any_short_isi": burst_summary[
                    "event_set_coverage"
                ]["event_sets_with_any_within_cutoff_isi"],
                "pair_rows": burst_summary["pair_metric_coverage"][
                    "total_pair_rows"
                ],
                "evaluable_matched_label_rows": burst_summary[
                    "pair_metric_coverage"
                ]["evaluable_matched_label_rows"],
                "changed_matched_label_rows": burst_summary[
                    "pair_metric_coverage"
                ]["changed_rows"],
                "unavailable_rows": burst_summary["pair_metric_coverage"][
                    "unavailable_rows"
                ],
                "evaluable_rows_with_unmatched_events": burst_summary[
                    "pair_metric_coverage"
                ][
                    "evaluable_rows_with_unmatched_events_excluded_from_label_fraction"
                ],
            }
        ]
    )
    boundary_summary = sources.numerical_boundary_summary
    boundary_rows: list[dict[str, Any]] = []
    for rule_name, rule_label, before_key, after_key, summary_section in (
        (
            "primary",
            "Primary materiality rule",
            "executed_primary_partition",
            "interval_primary_partition",
            boundary_summary["complete_design"],
        ),
        (
            "tighter_matcher",
            "Tighter 0.10-ISI matcher",
            "executed_partition",
            "interval_partition",
            boundary_summary["tighter_matcher"],
        ),
    ):
        for arithmetic_view, partition_key in (
            ("executed scalar binary64", before_key),
            ("outward-interval reporting view", after_key),
        ):
            partition = summary_section[partition_key]
            boundary_rows.append(
                {
                    "record_type": "partition",
                    "artifact_status": boundary_summary["artifact_status"],
                    "post_hoc": True,
                    "rule": rule_name,
                    "rule_label": rule_label,
                    "arithmetic_view": arithmetic_view,
                    "safe": partition["safe"],
                    "timing_sensitive": partition["timing_sensitive"],
                    "unsafe": partition["unsafe"],
                    "non_evaluable": partition["non_evaluable"],
                    "denominator": sum(partition.values()),
                }
            )
    for row in sources.numerical_boundary_timing_rows:
        boundary_rows.append({"record_type": "timing_affected", **row})
    for row in sources.numerical_boundary_matcher_rows:
        boundary_rows.append({"record_type": "matcher_affected", **row})
    numerical_boundary = pd.DataFrame.from_records(boundary_rows)
    grid_phase_rows: list[dict[str, Any]] = []
    phase_summary = sources.grid_phase_summary
    for phase, scopes in phase_summary[
        "classification_counts_by_phase_and_scope"
    ].items():
        for scope, counts in scopes.items():
            base = phase_summary["base_rows_changing_category"][scope]
            grid_phase_rows.append(
                {
                    "artifact_status": "POST_CONFIRMATORY_SENSITIVITY",
                    "post_hoc": True,
                    "grid_phase_fraction": float(phase),
                    "scope": scope,
                    "base_pair_strata": int(base["total"]),
                    "base_rows_changing_category": int(base["changed"]),
                    "safe": int(counts["safe"]),
                    "timing_sensitive": int(counts["timing_sensitive"]),
                    "unsafe": int(counts["unsafe"]),
                    "non_evaluable": int(counts["non_evaluable"]),
                }
            )
    grid_phase = pd.DataFrame.from_records(grid_phase_rows).sort_values(
        ["scope", "grid_phase_fraction"], kind="mergesort"
    )
    event_rasters = _representative_event_rasters(sources, pair)

    return {
        "operating_map": operating,
        "timing_sampling": timing,
        "model_summary": model_summary,
        "sampling_map": sampling_map,
        "full_design": full_design,
        "prc": prc_frame,
        "synchrony": synchrony,
        "rerun": rerun,
        "edge_sensitivity": edge_sensitivity,
        "contrast_decomposition": contrast_decomposition,
        "refinement": refinement,
        "derivative_thresholds": derivative_thresholds,
        "reference_characterization": reference_characterization,
        "burst_coverage": burst_coverage,
        "numerical_boundary": numerical_boundary,
        "grid_phase": grid_phase,
        "event_rasters": event_rasters,
        "pairwise": pair,
    }


def _configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 11,
            "axes.labelsize": 9,
            "axes.edgecolor": INK,
            "axes.labelcolor": INK,
            "axes.linewidth": 0.8,
            "xtick.color": INK,
            "ytick.color": INK,
            "text.color": INK,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.compression": 9,
        }
    )


def _save_figure(fig: plt.Figure, stem: Path, title: str, description: str) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fixed_date = datetime(2000, 1, 1, tzinfo=UTC)
    with _atomic_output_path(stem.with_suffix(".pdf")) as temporary:
        fig.savefig(
            temporary,
            format="pdf",
            bbox_inches="tight",
            metadata={
                "Title": title,
                "Author": "Spike-event convention benchmark",
                "Subject": description,
                "Creator": "scripts/build_publication_artifacts.py",
                "CreationDate": fixed_date,
                "ModDate": fixed_date,
            },
        )
    with _atomic_output_path(stem.with_suffix(".png")) as temporary:
        fig.savefig(
            temporary,
            format="png",
            dpi=300,
            bbox_inches="tight",
            metadata={
                "Title": title,
                "Author": "Spike-event convention benchmark",
                "Description": description,
                "Software": "scripts/build_publication_artifacts.py",
            },
        )
    plt.close(fig)


def _figure_contrast_families(frame: pd.DataFrame, output_stem: Path) -> None:
    """Lead with pairwise contrast families instead of a worst-pair envelope."""

    family_order = (
        "localization_only",
        "threshold_level_definition",
        "predicate_or_feature",
    )
    labels = {
        "localization_only": "Shared predicate\nlocalization only",
        "threshold_level_definition": "Threshold level\n(root localized)",
        "predicate_or_feature": "Other predicate or\nfeature contrasts",
    }
    _configure_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.25), sharey=True)
    for ax, stratum_scope, title in zip(
        axes,
        ("dense", "sampled"),
        ("Dense references", "Sampled representations"),
        strict=True,
    ):
        subset = frame[frame["stratum_scope"] == stratum_scope].set_index("contrast")
        left = np.zeros(len(family_order), dtype=float)
        for classification in CLASS_ORDER:
            counts = np.asarray(
                [float(subset.loc[family, classification]) for family in family_order]
            )
            totals = np.asarray(
                [float(subset.loc[family, "pair_rows"]) for family in family_order]
            )
            widths = 100.0 * counts / totals
            bars = ax.barh(
                np.arange(len(family_order)),
                widths,
                left=left,
                color=CLASS_COLORS[classification],
                edgecolor="white",
                linewidth=0.7,
                label=CLASS_LABELS[classification],
            )
            for index, (bar, count, width) in enumerate(
                zip(bars, counts.astype(int), widths, strict=True)
            ):
                if width >= 7.0:
                    color = "white" if classification in {"safe", "unsafe"} else INK
                    ax.text(
                        left[index] + width / 2.0,
                        bar.get_y() + bar.get_height() / 2.0,
                        str(count),
                        ha="center",
                        va="center",
                        fontsize=8,
                        fontweight="bold",
                        color=color,
                    )
            left += widths
        ax.set_title(title, loc="left", pad=9)
        ax.set_xlim(0, 100)
        ax.set_xlabel("Percentage of canonical pair-strata")
        ax.set_yticks(
            np.arange(len(family_order)),
            labels=[labels[family] for family in family_order],
        )
        ax.grid(axis="x", color=GRID, linewidth=0.7)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        for index, family in enumerate(family_order):
            ax.text(
                101.0,
                index,
                f"n={int(subset.loc[family, 'pair_rows'])}",
                va="center",
                fontsize=7.5,
                color=MUTED,
                clip_on=False,
            )
    axes[0].invert_yaxis()
    fig.suptitle(
        "Agreement categories depend on what differs between event definitions",
        x=0.08,
        ha="left",
        y=0.985,
        fontsize=12,
    )
    fig.text(
        0.08,
        0.905,
        "Counts are finite-design canonical comparisons under the primary 0.25-ISI matcher. "
        "Labels show row counts within each segment; widths show within-family percentages.",
        ha="left",
        va="top",
        fontsize=8.5,
        color=MUTED,
    )
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        legend_labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.005),
        ncol=4,
        frameon=False,
        fontsize=8.5,
    )
    fig.subplots_adjust(left=0.20, right=0.94, top=0.82, bottom=0.18, wspace=0.16)
    _save_figure(
        fig,
        output_stem,
        "Canonical event-definition contrast families",
        "Dense and sampled category distributions for localization-only, threshold-level, "
        "and other predicate or feature contrasts.",
    )


def _figure_grid_phase(frame: pd.DataFrame, output_stem: Path) -> None:
    """Show classification partitions across eight sampling-grid phases."""

    _configure_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.45), sharey=True)
    for ax, scope, title in zip(
        axes,
        ("canonical", "analytic_control"),
        ("Six canonical model-current cells", "Four analytic stress controls"),
        strict=True,
    ):
        subset = frame[frame["scope"] == scope].sort_values("grid_phase_fraction")
        x = np.arange(len(subset), dtype=float)
        totals = subset["base_pair_strata"].to_numpy(dtype=float)
        bottom = np.zeros(len(subset), dtype=float)
        for classification in CLASS_ORDER:
            counts = subset[classification].to_numpy(dtype=float)
            heights = 100.0 * counts / totals
            ax.bar(
                x,
                heights,
                bottom=bottom,
                width=0.76,
                color=CLASS_COLORS[classification],
                edgecolor="white",
                linewidth=0.65,
                label=CLASS_LABELS[classification],
            )
            bottom += heights
        discordant = subset["unsafe"].to_numpy(dtype=int)
        for index, count in enumerate(discordant):
            ax.text(
                index,
                101.4,
                str(count),
                ha="center",
                va="bottom",
                fontsize=7.2,
                color=ORANGE,
                fontweight="bold",
            )
        phase_labels = [f"{float(value):g}" for value in subset["grid_phase_fraction"]]
        changed = int(subset["base_rows_changing_category"].iloc[0])
        denominator = int(subset["base_pair_strata"].iloc[0])
        ax.set_title(title, loc="left", pad=9)
        ax.text(
            0.0,
            1.09,
            f"{changed}/{denominator} pair-strata changed category across phases",
            transform=ax.transAxes,
            fontsize=8.3,
            color=MUTED,
        )
        ax.set_xticks(x, labels=phase_labels)
        ax.set_xlabel("Grid-origin offset / sampling interval")
        ax.set_ylim(0, 108)
        ax.grid(axis="y", color=GRID, linewidth=0.7)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Percentage of pair-strata at each phase")
    fig.suptitle(
        "Sampling-grid alignment changes some categories but not the bounded headline",
        x=0.08,
        ha="left",
        y=0.99,
        fontsize=12,
    )
    fig.text(
        0.08,
        0.925,
        "Numbers above bars are event-set-discordant rows. All six canonical cells had at "
        "least one such row at every tested phase; the sweep is post-confirmatory.",
        ha="left",
        va="top",
        fontsize=8.5,
        color=MUTED,
    )
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        legend_labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.005),
        ncol=4,
        frameon=False,
        fontsize=8.5,
    )
    fig.subplots_adjust(left=0.08, right=0.985, top=0.80, bottom=0.18, wspace=0.12)
    _save_figure(
        fig,
        output_stem,
        "Sampling-grid phase sensitivity",
        "Classification distributions at eight grid phases for canonical models and "
        "analytic stress controls.",
    )


def _figure_operating_map(frame: pd.DataFrame, output_stem: Path) -> None:
    matrix = np.empty((len(CELL_ORDER), 15), dtype=int)
    contains_ne = np.zeros((len(CELL_ORDER), 15), dtype=bool)
    class_index = {name: index for index, name in enumerate(CLASS_ORDER)}
    for row_index, cell_id in enumerate(CELL_ORDER):
        rows = frame[frame["cell_id"] == cell_id].reset_index(drop=True)
        _require(len(rows) == 15, f"{cell_id} does not have exactly 15 operating strata")
        matrix[row_index] = [class_index[value] for value in rows["classification"]]
        contains_ne[row_index] = rows["non_evaluable_pair_count"].to_numpy(dtype=int) > 0

    _configure_matplotlib()
    fig, ax = plt.subplots(figsize=(12.2, 6.5), constrained_layout=False)
    cmap = ListedColormap([CLASS_COLORS[name] for name in CLASS_ORDER])
    norm = BoundaryNorm(np.arange(-0.5, 4.5, 1), cmap.N)
    ax.imshow(matrix, cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")

    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            classification = CLASS_ORDER[matrix[row, column]]
            text_color = "white" if classification in {"safe", "unsafe"} else INK
            ax.text(
                column,
                row,
                CLASS_GLYPHS[classification],
                ha="center",
                va="center",
                color=text_color,
                fontsize=8.3 if classification != "non_evaluable" else 7.1,
                fontweight="bold",
            )
            if contains_ne[row, column] and classification != "non_evaluable":
                ax.scatter(
                    column + 0.33,
                    row - 0.31,
                    marker="x",
                    s=15,
                    color=INK,
                    linewidths=1.0,
                    zorder=5,
                )

    column_labels = ["Dense"]
    column_labels.extend(f"P\n{value:g}" for value in INTERVALS)
    column_labels.extend(f"AA\n{value:g}" for value in INTERVALS)
    ax.set_xticks(np.arange(15), labels=column_labels)
    ax.set_yticks(np.arange(len(CELL_ORDER)), labels=[CELL_LABELS[cell] for cell in CELL_ORDER])
    ax.tick_params(axis="x", length=0, pad=7)
    ax.tick_params(axis="y", length=0, pad=6)
    ax.set_xlabel(
        "P = point sampled; AA = anti-aliased; output interval in ms "
        "(same numeric unit for Hindmarsh–Rose)"
    )
    fig.suptitle(
        "Supplementary conservative worst-pair envelope",
        x=0.245,
        ha="left",
        y=0.975,
        fontsize=12,
    )
    fig.text(
        0.245,
        0.925,
        "Each cell is the intentionally conservative worst-case envelope over 28 pairs "
        "under the primary 0.25-ISI matcher.\n"
        "An x marks a stratum containing at least one "
        "NE pair row hidden by a higher-priority envelope.",
        color=MUTED,
        fontsize=8.5,
        va="top",
    )

    ax.axhline(5.5, color=INK, linewidth=2.0)
    ax.set_xticks(np.arange(-0.5, 15, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 10, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.2)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.spines[:].set_visible(False)

    handles = [
        Patch(
            facecolor=CLASS_COLORS[name],
            edgecolor=INK,
            linewidth=0.4,
            label=(
                "NE  Non-evaluable"
                if name == "non_evaluable"
                else f"{CLASS_GLYPHS[name]}  {CLASS_LABELS[name]}"
            ),
        )
        for name in CLASS_ORDER
    ]
    handles.append(
        Line2D(
            [0],
            [0],
            marker="x",
            color=INK,
            linewidth=0,
            markersize=5,
            label="Contains masked NE pair row",
        )
    )
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        ncol=5,
        frameon=False,
        fontsize=8.5,
    )
    fig.subplots_adjust(left=0.245, right=0.985, top=0.86, bottom=0.23)
    _save_figure(
        fig,
        output_stem,
        "Supplementary conservative worst-pair envelope",
        "Ten trajectory-regime cells by fifteen dense and sampled strata; "
        "glyphs and color encode within-tolerance, timing-discordant, "
        "event-set-discordant, and non-evaluable; "
        "x marks hidden pair-level non-evaluability.",
    )


def _plot_raw_summary(
    ax: plt.Axes,
    group: pd.DataFrame,
    metric: str,
    x: float,
    *,
    summary_color: str,
    marker: str,
    filled: bool,
    jitter_width: float = 0.09,
) -> tuple[float, float, float]:
    ordered = group.copy()
    ordered["_cell_rank"] = ordered["cell_id"].map(
        {cell_id: index for index, cell_id in enumerate(CELL_ORDER)}
    )
    ordered = ordered.sort_values("_cell_rank", kind="mergesort").reset_index(drop=True)
    values = ordered[metric].to_numpy(dtype=float)
    finite_mask = np.isfinite(values)
    finite = values[finite_mask]
    _require(
        0 < len(finite) <= 10,
        "Figure 2 requires at least one and at most ten finite values per group",
    )
    all_jitter = np.linspace(-jitter_width, jitter_width, len(ordered))
    for index, row in ordered.iterrows():
        value = float(row[metric])
        if not np.isfinite(value):
            continue
        cell_color = CELL_POINT_COLORS[str(row["cell_id"])]
        ax.scatter(
            x + all_jitter[index],
            value,
            s=21,
            marker=marker,
            facecolors=cell_color if filled else "white",
            edgecolors=cell_color,
            linewidths=0.9,
            alpha=0.78,
            zorder=2,
        )
    ne_rows = ordered["non_evaluable_pair_count"].to_numpy(dtype=int) > 0
    if np.any(ne_rows):
        ax.scatter(
            np.full(int(ne_rows.sum()), x) + all_jitter[ne_rows],
            np.full(int(ne_rows.sum()), 0.985),
            transform=ax.get_xaxis_transform(),
            s=16,
            marker="x",
            color=INK,
            linewidths=0.9,
            clip_on=False,
            zorder=6,
        )
    q1, median, q3 = np.quantile(finite, [0.25, 0.5, 0.75], method="linear")
    face = summary_color if filled else "white"
    ax.errorbar(
        x,
        median,
        yerr=np.array([[median - q1], [q3 - median]]),
        color=summary_color,
        linewidth=1.8,
        capsize=3,
        marker=marker,
        markersize=6.2,
        markerfacecolor=face,
        markeredgewidth=1.2,
        zorder=4,
    )
    if len(finite) < 10:
        ax.text(
            x,
            0.965,
            f"NA (n={10 - len(finite)})",
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            rotation=90,
            fontsize=6.5,
            color=summary_color,
        )
    return float(q1), float(median), float(q3)


def _figure_timing_sampling(frame: pd.DataFrame, output_stem: Path) -> None:
    _configure_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 6.35), sharex=True)
    metrics = (
        (
            "max_q95_normalized_isi",
            "Maximum matched-event q95 shift",
            "(fraction of reference median ISI; matched events only)",
        ),
        ("max_unmatched_fraction", "Maximum unmatched-event fraction", "(fraction of events)"),
    )

    x_positions = np.arange(8, dtype=float)
    dense = frame[frame["stratum_type"] == "dense"]
    for ax, (metric, title, unit_note) in zip(axes, metrics, strict=True):
        dense_summary = _plot_raw_summary(
            ax,
            dense,
            metric,
            0.0,
            summary_color=MUTED,
            marker="D",
            filled=True,
            jitter_width=0.09,
        )
        point_medians = [dense_summary[1]]
        antialias_medians = [dense_summary[1]]

        for index, interval in enumerate(INTERVALS, start=1):
            point = frame[
                (frame["sample_mode"] == "point")
                & np.isclose(frame["sample_interval"].astype(float), interval)
            ]
            antialias = frame[
                (frame["sample_mode"] == "antialias")
                & np.isclose(frame["sample_interval"].astype(float), interval)
            ]
            point_summary = _plot_raw_summary(
                ax,
                point,
                metric,
                index - 0.16,
                summary_color=BLUE,
                marker="o",
                filled=False,
                jitter_width=0.055,
            )
            antialias_summary = _plot_raw_summary(
                ax,
                antialias,
                metric,
                index + 0.16,
                summary_color=ORANGE,
                marker="^",
                filled=True,
                jitter_width=0.055,
            )
            point_medians.append(point_summary[1])
            antialias_medians.append(antialias_summary[1])

        ax.plot(
            x_positions,
            point_medians,
            color=BLUE,
            linewidth=1.2,
            marker="o",
            markersize=3.5,
            markerfacecolor="white",
            zorder=3,
        )
        ax.plot(
            x_positions,
            antialias_medians,
            color=ORANGE,
            linewidth=1.2,
            linestyle="--",
            marker="^",
            markersize=3.8,
            zorder=3,
        )
        ax.set_title(title, loc="left", pad=10)
        ax.text(0, 1.005, unit_note, transform=ax.transAxes, color=MUTED, fontsize=8)
        ax.set_xticks(x_positions, labels=["Dense", *[f"{value:g}" for value in INTERVALS]])
        ax.set_xlabel("Output interval (dense is ungridded)")
        ax.grid(axis="y", color=GRID, linewidth=0.75)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)

    axes[0].set_ylim(bottom=0)
    axes[1].set_ylim(-0.025, 1.05)
    fig.suptitle(
        "Matched timing and unmatched-event summaries by output sampling",
        x=0.07,
        ha="left",
        y=0.98,
        fontsize=12,
    )
    fig.text(
        0.07,
        0.925,
        "Raw points are ten cell-level maxima over 28 pairs; large markers and bars are "
        "finite-design medians and linearly interpolated IQRs.\n"
        "Summaries are descriptive, not population uncertainty. q95 is conditional on "
        "matched events under the primary matcher, which forbids substitutions at "
        "separations >=0.25 ISI; unmatched events are summarized separately in panel B. "
        "Point color identifies the trajectory and current/parameter setting. "
        "\nAn x above a group marks each stratum containing one or more NE pair rows; "
        "unavailable metric counts are labelled NA.",
        ha="left",
        va="top",
        fontsize=8.5,
        color=MUTED,
    )
    handles = [
        Line2D(
            [0],
            [0],
            marker="D",
            color=MUTED,
            markerfacecolor=MUTED,
            linewidth=0,
            label="Dense reference",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color=BLUE,
            markerfacecolor="white",
            label="Point sampled",
        ),
        Line2D(
            [0],
            [0],
            marker="^",
            color=ORANGE,
            linestyle="--",
            label="Anti-aliased",
        ),
        Line2D([0], [0], marker="|", color=INK, linewidth=1.8, label="Median + IQR"),
        Line2D(
            [0],
            [0],
            marker="x",
            color=INK,
            linewidth=0,
            label="Contains NE pair row",
        ),
    ]
    mode_legend = fig.legend(
        handles=handles,
        loc="lower center",
        ncol=5,
        frameon=False,
        bbox_to_anchor=(0.5, 0.09),
        fontsize=8.5,
    )
    cell_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color=CELL_POINT_COLORS[cell_id],
            markerfacecolor=CELL_POINT_COLORS[cell_id],
            linewidth=0,
            markersize=5,
            label=CELL_SHORT_LABELS[cell_id],
        )
        for cell_id in CELL_ORDER
    ]
    cell_legend = fig.legend(
        handles=cell_handles,
        loc="lower center",
        ncol=5,
        frameon=False,
        bbox_to_anchor=(0.5, 0.005),
        fontsize=7.7,
        title="Raw-point identity",
        title_fontsize=8,
    )
    fig.add_artist(mode_legend)
    fig.add_artist(cell_legend)
    fig.subplots_adjust(left=0.07, right=0.985, top=0.82, bottom=0.27, wspace=0.22)
    _save_figure(
        fig,
        output_stem,
        "Matched timing and unmatched-event summaries by output sampling",
        "All ten cell-level worst-pair stratum envelopes with matched-event q95, visible "
        "cell identity, "
        "non-evaluability markers, and descriptive medians and IQRs across dense, "
        "point-sampled, and zero-phase low-pass grids.",
    )


def _figure_controls(
    prc: pd.DataFrame, synchrony: pd.DataFrame, output_stem: Path
) -> None:
    _configure_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.25))

    ax = axes[0]
    phase = prc["phase"].to_numpy(dtype=float)
    closed_phase = np.append(phase, 1.0)
    peak = np.append(prc["peak_shift"].to_numpy(dtype=float), prc["peak_shift"].iloc[0])
    middle = np.append(
        prc["middle_threshold_shift"].to_numpy(dtype=float),
        prc["middle_threshold_shift"].iloc[0],
    )
    error_budget = float(prc["error_budget"].iloc[0])
    ax.axhspan(-error_budget, error_budget, color=GRID, alpha=0.7, zorder=0)
    ax.axhline(0, color=INK, linewidth=0.9, zorder=1)
    ax.plot(
        closed_phase,
        peak,
        color=BLUE,
        marker="o",
        markersize=4,
        linewidth=1.7,
        label="Voltage peak (Type I)",
    )
    ax.plot(
        closed_phase,
        middle,
        color=ORANGE,
        marker="s",
        markerfacecolor="white",
        markersize=4,
        linewidth=1.7,
        linestyle="--",
        label="Middle threshold (Type II)",
    )
    ax.set_xlim(0, 1)
    ax.set_xticks(np.linspace(0, 1, 5))
    ax.set_xlabel("Unperturbed phase")
    ax.set_ylabel("Exact event-time shift (ms)")
    ax.set_title("A  Analytic 16-phase shift control", loc="left")
    ax.grid(axis="y", color=GRID, linewidth=0.75)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    ax.text(
        0.02,
        0.02,
        f"Frozen sign budget: ±{error_budget:.0e} ms",
        transform=ax.transAxes,
        fontsize=8,
        color=MUTED,
        va="bottom",
    )

    ax = axes[1]
    sync = synchrony.sort_values("tau", kind="mergesort").reset_index(drop=True)
    x = np.arange(len(sync))
    width = 0.18
    series = (
        ("peak_condition_a", "Peak — condition A", BLUE, "", -1.5),
        ("peak_condition_b", "Peak — condition B", BLUE, "//", -0.5),
        ("mid_condition_a", "Middle threshold — condition A", ORANGE, "", 0.5),
        ("mid_condition_b", "Middle threshold — condition B", ORANGE, "//", 1.5),
    )
    for field, label, color, hatch, offset in series:
        ax.bar(
            x + offset * width,
            sync[field].to_numpy(dtype=float),
            width=width,
            label=label,
            color=color if not hatch else "white",
            edgecolor=color,
            linewidth=1.0,
            hatch=hatch,
            zorder=3,
        )
    peak_b_x = x - 0.5 * width
    ax.scatter(
        peak_b_x,
        np.zeros(len(sync)),
        s=24,
        marker="o",
        facecolors="white",
        edgecolors=BLUE,
        linewidths=1.1,
        clip_on=False,
        zorder=5,
    )
    ax.set_xticks(x, labels=[value.replace("_isi", "") for value in sync["tau_label"]])
    ax.set_xlabel(r"Kernel scale, $\tau/\widetilde{\mathrm{ISI}}$")
    ax.set_ylabel("Exact van Rossum distance")
    ax.set_title("B  Synthetic synchrony-ranking control", loc="left")
    ax.grid(axis="y", color=GRID, linewidth=0.75)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=7.5, ncol=2, loc="upper right")
    ax.set_ylim(0, 4.45)

    fig.suptitle("Exact conclusion-level positive controls", x=0.07, ha="left", y=0.98, fontsize=12)
    fig.text(
        0.07,
        0.925,
        "Constructed waveform and spike-train controls demonstrate existence under frozen "
        "rules.\nIn B, A is a 0.25-ms peak lag with equal rise times; B has aligned peaks "
        "and 2-versus-3-ms rise times. Neither panel estimates biological prevalence.",
        ha="left",
        va="top",
        fontsize=8.5,
        color=MUTED,
    )
    fig.subplots_adjust(left=0.075, right=0.985, top=0.82, bottom=0.17, wspace=0.24)
    _save_figure(
        fig,
        output_stem,
        "Exact conclusion-level positive controls",
        "Exact 16-phase event-time-shift curves and all three frozen synthetic synchrony "
        "kernel scales.",
    )


def _figure_event_rasters(frame: pd.DataFrame, output_stem: Path) -> None:
    """Render reproducibly selected dense and sampled event-timestamp examples."""

    _configure_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 6.1), sharey=True)
    case_order = ("dense_max_q95", "sampled_max_unmatched")
    case_titles = {
        "dense_max_q95": "A  Dense maximum-q95 canonical pair",
        "sampled_max_unmatched": "B  Sampled maximum-unmatched canonical pair",
    }
    convention_colors = {
        convention_id: CELL_POINT_COLORS[CELL_ORDER[index % len(CELL_ORDER)]]
        for index, convention_id in enumerate(CONVENTION_ORDER)
    }
    y_positions = {
        convention_id: len(CONVENTION_ORDER) - 1 - index
        for index, convention_id in enumerate(CONVENTION_ORDER)
    }
    for ax, case_id in zip(axes, case_order, strict=True):
        subset = frame[frame["case_id"] == case_id].copy()
        _require(not subset.empty, f"Missing event-raster case {case_id}")
        first = subset.iloc[0]
        for convention_id in CONVENTION_ORDER:
            rows = subset[
                (subset["convention_id"] == convention_id)
                & subset["event_present"].astype(bool)
            ]
            if not rows.empty:
                values = rows["event_time_from_focal_isi"].to_numpy(dtype=float)
                ax.scatter(
                    values,
                    np.full(len(values), y_positions[convention_id]),
                    marker="|",
                    s=190,
                    linewidths=2.1,
                    color=convention_colors[convention_id],
                    zorder=4,
                )
            else:
                ax.text(
                    0.73,
                    y_positions[convention_id],
                    "none",
                    fontsize=7,
                    color=MUTED,
                    ha="right",
                    va="center",
                )
        ax.axvline(0, color=INK, linewidth=0.85, linestyle=":", zorder=1)
        ax.set_xlim(-0.78, 0.78)
        ax.set_xticks(np.arange(-0.75, 0.76, 0.25))
        ax.set_xlabel(
            r"Event time relative to selected operation "
            r"($\widetilde{\mathrm{ISI}}$ units)"
        )
        pair_label = str(first["pair_id"]).replace("__vs__", " vs ")
        ax.text(
            0,
            1.20,
            case_titles[case_id],
            transform=ax.transAxes,
            fontsize=10.2,
            color=INK,
            va="bottom",
        )
        ax.text(
            0,
            1.055,
            f"{CELL_LABELS[str(first['cell_id'])]}; {first['stratum_id']}\n"
            f"{pair_label}; class {CLASS_GLYPHS[str(first['pair_classification'])]}",
            transform=ax.transAxes,
            fontsize=7.7,
            color=MUTED,
            va="bottom",
        )
        ax.grid(axis="x", color=GRID, linewidth=0.65)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_axisbelow(True)
    axes[0].set_yticks(
        [y_positions[convention_id] for convention_id in CONVENTION_ORDER],
        labels=[convention_id.replace("_", " ") for convention_id in CONVENTION_ORDER],
    )
    for tick, convention_id in zip(
        axes[0].get_yticklabels(), CONVENTION_ORDER, strict=True
    ):
        tick.set_color(convention_colors[convention_id])
        tick.set_fontsize(7.6)

    fig.suptitle(
        "Eight-convention event timestamps in reproducibly selected cases",
        x=0.24,
        ha="left",
        y=0.985,
        fontsize=12,
    )
    fig.text(
        0.24,
        0.935,
        "Selection used frozen pair rows only: the largest canonical dense normalized q95 "
        "and the largest canonical sampled unmatched fraction,\n"
        "each with lexical tie order. "
        "The vertical dotted line is the selected matched midpoint (A) or unmatched event (B).",
        ha="left",
        va="top",
        fontsize=8.2,
        color=MUTED,
    )
    fig.subplots_adjust(left=0.24, right=0.985, top=0.74, bottom=0.15, wspace=0.16)
    _save_figure(
        fig,
        output_stem,
        "Eight-convention event timestamps in selected dense and sampled cases",
        "Reproducibly selected canonical dense timing and sampled count-loss event rasters "
        "show all eight convention event sets in a local reference-ISI window.",
    )


def _latex_escape(value: Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "--"
    text = str(value)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
        "–": "--",
        "—": "---",
    }
    return "".join(replacements.get(character, character) for character in text)


def _breakable_monospace(value: Any, group_size: int = 8) -> str:
    text = str(value)
    groups = [text[index : index + group_size] for index in range(0, len(text), group_size)]
    return r"\texttt{" + r"\allowbreak{}".join(groups) + "}"


def _class_tex(value: str) -> str:
    return {
        "safe": "W",
        "timing_sensitive": "T",
        "unsafe": "E",
        "non_evaluable": "NE",
    }[value]


@contextmanager
def _atomic_output_path(path: Path) -> Iterator[Path]:
    """Yield a same-directory temporary path and atomically publish it on success."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
    try:
        yield temporary
        _require(
            temporary.is_file() and temporary.stat().st_size > 0,
            f"Generated output is empty: {path}",
        )
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_text(path: Path, content: str) -> None:
    with _atomic_output_path(path) as temporary:
        temporary.write_text(content, encoding="utf-8", newline="\n")


def _table_model_summary(frame: pd.DataFrame, path: Path) -> None:
    lines = [
        "% GENERATED by scripts/build_publication_artifacts.py; do not edit.",
        r"\begin{table}[ht]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Trajectory--regime operating summaries under the primary 0.25-ISI "
        r"matcher. Sampled counts are exact counts of 14 sampled strata per cell; maxima "
        r"are over all 15 strata. q95 is conditional on matcher-retained events; unmatched "
        r"events are reported in the adjacent column.}",
        r"\label{tab:model-summary}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{@{}llcrrrrrr@{}}",
        r"\toprule",
        r"Trajectory--regime & Domain & Dense & \multicolumn{4}{c}{Sampled strata} & "
        r"Max. $q_{.95}/\widetilde{\mathrm{ISI}}$ & Max. unmatched \\",
        r"\cmidrule(lr){4-7}",
        r" & & class & W & T & E & NE & & fraction \\",
        r"\midrule",
    ]
    for row in frame.itertuples(index=False):
        lines.append(
            " & ".join(
                [
                    _latex_escape(CELL_LABELS[row.cell_id]),
                    _latex_escape(row.domain),
                    _class_tex(row.dense_classification),
                    str(row.sampled_safe),
                    str(row.sampled_timing_sensitive),
                    str(row.sampled_unsafe),
                    str(row.sampled_non_evaluable),
                    f"{row.max_q95_normalized_isi:.4f}",
                    f"{row.max_unmatched_fraction:.3f}",
                ]
            )
            + r" \\"
        )
        if row.cell_id == "morris_lecar:tonic":
            lines.append(r"\midrule")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\end{table}",
            "",
        ]
    )
    _write_text(path, "\n".join(lines))


def _interval_label(mode: str, value: Any) -> str:
    if mode == "dense":
        return "--"
    return f"{float(value):g}"


def _table_sampling_map(frame: pd.DataFrame, path: Path) -> None:
    lines = [
        "% GENERATED by scripts/build_publication_artifacts.py; do not edit.",
        r"\begin{table}[ht]",
        r"\centering",
        r"\small",
        r"\caption{Finite-design stratum classifications under the primary 0.25-ISI "
        r"matcher, by sampling mode and output interval. Each row contains all ten "
        r"trajectory--regime cells.}",
        r"\label{tab:sampling-map}",
        r"\begin{tabular}{@{}llrrrrr@{}}",
        r"\toprule",
        r"Mode & Interval & Cells & W & T & E & NE \\",
        r"\midrule",
    ]
    for row in frame.itertuples(index=False):
        lines.append(
            f"{_latex_escape(row.sampling_mode)} & "
            f"{_interval_label(row.sampling_mode, row.output_interval)} & "
            f"{row.cells} & {row.safe} & {row.timing_sensitive} & "
            f"{row.unsafe} & {row.non_evaluable} \\\\"
        )
        if row.sampling_mode == "dense":
            lines.append(r"\midrule")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    _write_text(path, "\n".join(lines))


def _stratum_display(row: Any) -> str:
    if row.stratum_type == "dense":
        return "dense"
    prefix = "point" if row.sample_mode == "point" else "AA"
    return f"{prefix} {float(row.sample_interval):g}"


def _table_full_design(frame: pd.DataFrame, path: Path) -> None:
    lines = [
        "% GENERATED by scripts/build_publication_artifacts.py; do not edit.",
        r"\begingroup",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.5pt}",
        r"\begin{longtable}{@{}p{0.25\linewidth}llrrrr@{}}",
        r"\caption{Complete 150-stratum confirmatory operating inventory under the primary "
        r"0.25-ISI matcher. Pair counts are reported as W/T/E/NE and sum to 28 in every row.}"
        r"\label{tab:full-design}\\",
        r"\toprule",
        r"Trajectory--regime & Stratum & Class & W/T/E/NE & "
        r"$q_{.95}/\widetilde{\mathrm{ISI}}$ & Unmatched & $|\Delta n|$ \\",
        r"\midrule",
        r"\endfirsthead",
        r"\multicolumn{7}{c}{\tablename\ \thetable\ (continued)}\\",
        r"\toprule",
        r"Trajectory--regime & Stratum & Class & W/T/E/NE & "
        r"$q_{.95}/\widetilde{\mathrm{ISI}}$ & Unmatched & $|\Delta n|$ \\",
        r"\midrule",
        r"\endhead",
        r"\midrule",
        r"\multicolumn{7}{r}{Continued on next page}\\",
        r"\endfoot",
        r"\bottomrule",
        r"\endlastfoot",
    ]
    previous_cell = None
    for row in frame.itertuples(index=False):
        if previous_cell is not None and row.cell_id != previous_cell:
            lines.append(r"\addlinespace[2pt]")
        pair_partition = (
            f"{row.safe_pair_count}/{row.timing_sensitive_pair_count}/"
            f"{row.unsafe_pair_count}/{row.non_evaluable_pair_count}"
        )
        q95_value = (
            "--"
            if pd.isna(row.max_q95_normalized_isi)
            else f"{row.max_q95_normalized_isi:.4f}"
        )
        lines.append(
            f"{_latex_escape(CELL_LABELS[row.cell_id])} & "
            f"{_latex_escape(_stratum_display(row))} & "
            f"{_class_tex(row.classification)} & {pair_partition} & "
            f"{q95_value} & "
            f"{row.max_unmatched_fraction:.3f} & "
            f"{int(row.max_absolute_count_change)} \\\\"
        )
        previous_cell = row.cell_id
    lines.extend([r"\end{longtable}", r"\endgroup", ""])
    _write_text(path, "\n".join(lines))


def _table_rerun(frame: pd.DataFrame, path: Path) -> None:
    labels = {
        "baseline_manifest_sha256": "Baseline manifest SHA-256",
        "candidate_manifest_sha256": "Candidate manifest SHA-256",
        "selected_cells": "Selected / eligible cells",
        "exact_hash_agreement": "Canonical hash agreement",
        "tolerance_fallbacks": "Tolerance fallbacks required",
        "provenance_checks": "Passed provenance checks",
        "rerun_gate": "Governed rerun gate",
    }
    lines = [
        "% GENERATED by scripts/build_publication_artifacts.py; do not edit.",
        r"\begin{table}[ht]",
        r"\centering",
        r"\small",
        r"\caption{Governed rerun provenance and agreement audit.}",
        r"\label{tab:rerun}",
        r"\begin{tabular}{@{}p{0.29\linewidth}p{0.56\linewidth}c@{}}",
        r"\toprule",
        r"Audit item & Result & Passed \\",
        r"\midrule",
    ]
    for row in frame.itertuples(index=False):
        if row.value:
            value = (
                _breakable_monospace(row.value)
                if row.item.endswith("sha256")
                else _latex_escape(row.value)
            )
        else:
            value = f"{row.numerator}/{row.denominator}"
        lines.append(
            f"{_latex_escape(labels[row.item])} & {value} & "
            f"{'yes' if row.passed else 'no'} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    _write_text(path, "\n".join(lines))


def _table_edge_sensitivity(frame: pd.DataFrame, path: Path) -> None:
    lines = [
        "% GENERATED by scripts/build_publication_artifacts.py; do not edit.",
        r"\begin{table}[ht]",
        r"\centering",
        r"\small",
        r"\caption{\textbf{POST-HOC EXPLORATORY.} Canonical sampled-data classifications "
        r"before and after censoring unmatched operations within 0.25 reference median "
        r"ISI of a recorded-window edge. This sensitivity does not replace the frozen "
        r"primary estimand.}",
        r"\label{tab:edge-sensitivity}",
        r"\begin{tabular}{@{}lrrr@{}}",
        r"\toprule",
        r"Endpoint & Denominator & Before W/T/E/NE & After W/T/E/NE \\",
        r"\midrule",
    ]
    for row in frame.itertuples(index=False):
        before = (
            f"{row.before_safe}/{row.before_timing_sensitive}/"
            f"{row.before_unsafe}/{row.before_non_evaluable}"
        )
        after = (
            f"{row.after_safe}/{row.after_timing_sensitive}/"
            f"{row.after_unsafe}/{row.after_non_evaluable}"
        )
        lines.append(
            f"{_latex_escape(row.endpoint)} & {row.denominator} & "
            f"{before} & {after} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    _write_text(path, "\n".join(lines))


def _table_contrast_decomposition(frame: pd.DataFrame, path: Path) -> None:
    labels = {
        "localization_only": "Same-middle-threshold localization",
        "threshold_level_definition": "Root threshold-level definition",
        "predicate_or_feature": "Other predicate or feature",
    }
    lines = [
        "% GENERATED by scripts/build_publication_artifacts.py; do not edit.",
        r"\begin{table}[ht]",
        r"\centering",
        r"\small",
        r"\caption{Protocol-motivated, post-unblinding canonical-model decomposition of "
        r"localization-only, threshold-level, and remaining predicate/feature contrasts "
        r"using frozen primary rows under the 0.25-ISI matcher. The first two families "
        r"contain three explicitly listed convention pairs per stratum; the remaining "
        r"family contains the other 22 pairs.}",
        r"\label{tab:contrast-decomposition}",
        r"\begin{tabular}{@{}llrr@{}}",
        r"\toprule",
        r"Contrast & Strata & Pair rows & W/T/E/NE \\",
        r"\midrule",
    ]
    for row in frame.itertuples(index=False):
        partition = (
            f"{row.safe}/{row.timing_sensitive}/{row.unsafe}/{row.non_evaluable}"
        )
        lines.append(
            f"{_latex_escape(labels[row.contrast])} & "
            f"{_latex_escape(row.stratum_scope)} & {row.pair_rows} & "
            f"{partition} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    _write_text(path, "\n".join(lines))


def _table_refinement(frame: pd.DataFrame, path: Path) -> None:
    lines = [
        "% GENERATED by scripts/build_publication_artifacts.py; do not edit.",
        r"\begin{table}[ht]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Prespecified middle-root event-time refinement probe. Coarse and fine "
        r"columns are maximum successive event-time changes; this table does not claim "
        r"full-state or every-feature convergence.}",
        r"\label{tab:refinement}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{@{}llrrrrcc@{}}",
        r"\toprule",
        r"Trajectory--setting & Method & Levels & Coarse change & Fine change & Limit & "
        r"Decreasing & Accepted \\",
        r"\midrule",
    ]
    ordered = frame.copy()
    ordered["_rank"] = ordered["cell_id"].map(
        {cell_id: index for index, cell_id in enumerate(CELL_ORDER)}
    )
    ordered = ordered.sort_values("_rank", kind="mergesort")
    for row in ordered.itertuples(index=False):
        lines.append(
            f"{_latex_escape(CELL_LABELS[row.cell_id])} & "
            f"{_latex_escape(str(row.reference_method).replace('_', ' '))} & "
            f"{int(row.reference_refinements)} & "
            f"{row.coarse_refinement_change:.3e} & "
            f"{row.fine_refinement_change:.3e} & "
            f"{row.reference_error_limit:.3e} & "
            f"{'yes' if row.stable_decrease else 'no'} & "
            f"{'yes' if row.refinement_accepted else 'no'} \\\\"
        )
        if row.cell_id == "morris_lecar:tonic":
            lines.append(r"\midrule")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\end{table}",
            "",
        ]
    )
    _write_text(path, "\n".join(lines))


def _table_derivative_thresholds(frame: pd.DataFrame, path: Path) -> None:
    lines = [
        "% GENERATED by scripts/build_publication_artifacts.py; do not edit.",
        r"\begin{table}[ht]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Frozen derivative-event thresholds for all ten standard cells. The "
        r"calibration proxy is one positive derivative maximum per cycle ending at an "
        r"independently detected local voltage peak; the threshold is 20\% of the median "
        r"proxy. The same physical level is retained for dense, point-sampled, and "
        r"zero-phase low-pass strata.}",
        r"\label{tab:derivative-thresholds}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{@{}lrrl@{}}",
        r"\toprule",
        r"Trajectory--setting & Threshold & Median derivative-maximum proxy & Unit \\",
        r"\midrule",
    ]
    ordered = frame.copy()
    ordered["_rank"] = ordered["cell_id"].map(
        {cell_id: index for index, cell_id in enumerate(CELL_ORDER)}
    )
    ordered = ordered.sort_values("_rank", kind="mergesort")
    for row in ordered.itertuples(index=False):
        lines.append(
            f"{_latex_escape(CELL_LABELS[row.cell_id])} & "
            f"{row.derivative_threshold:.6g} & "
            f"{row.upstroke_peak_derivative_proxy:.6g} & "
            f"{_latex_escape(row.derivative_unit)} \\\\"
        )
        if row.cell_id == "morris_lecar:tonic":
            lines.append(r"\midrule")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\end{table}",
            "",
        ]
    )
    _write_text(path, "\n".join(lines))


def _table_reference_characterization(frame: pd.DataFrame, path: Path) -> None:
    lines = [
        "% GENERATED by scripts/build_publication_artifacts.py; do not edit.",
        r"\begin{table}[ht]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Checksummed canonical reference characterization. Each level-0 "
        r"trajectory was rebuilt from the frozen model configuration and required to match "
        r"its archived trajectory SHA-256 before these values were emitted. Configuration "
        r"regime IDs are identifiers, not independently established bifurcation classes.}",
        r"\label{tab:reference-characterization}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{@{}lrrrrlrrrl@{}}",
        r"\toprule",
        r"Trajectory--setting & Record & Discard & Analyzed & Voltage range & V unit & "
        r"Events & ISI min/median/max & Derivative proxy & Time/derivative unit \\",
        r"\midrule",
    ]
    rank = {cell_id: index for index, cell_id in enumerate(CELL_ORDER[:6])}
    ordered = frame.assign(_rank=frame["cell_id"].map(rank)).sort_values(
        "_rank", kind="mergesort"
    )
    for row in ordered.itertuples(index=False):
        voltage_range = f"{row.voltage_min:.3g}--{row.voltage_max:.3g}"
        isi_range = (
            f"{row.reference_isi_min:.3g}/{row.reference_isi_median:.3g}/"
            f"{row.reference_isi_max:.3g}"
        )
        lines.append(
            f"{_latex_escape(row.display_label)} & "
            f"{row.record_duration:.4g} & {row.discard_duration:.4g} & "
            f"{row.analyzed_duration:.4g} & {voltage_range} & "
            f"{_latex_escape(row.voltage_unit)} & {int(row.reference_event_count)} & "
            f"{isi_range} & {row.upstroke_peak_derivative_proxy:.4g} & "
            f"{_latex_escape(row.time_unit + '; ' + row.derivative_unit)} \\\\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\end{table}",
            "",
        ]
    )
    _write_text(path, "\n".join(lines))


def _table_burst_coverage(frame: pd.DataFrame, path: Path) -> None:
    _require(len(frame) == 1, "Burst-coverage table must contain one summary row")
    row = frame.iloc[0]
    lines = [
        "% GENERATED by scripts/build_publication_artifacts.py; do not edit.",
        r"\begin{table}[ht]",
        r"\centering",
        r"\small",
        r"\caption{Frozen burst-endpoint coverage audit. The matched-label fraction is an "
        r"all-negative coverage result and is not evidence of burst-classification "
        r"robustness. Unmatched events are outside that matched-label fraction.}",
        r"\label{tab:burst-coverage}",
        r"\begin{tabular}{@{}lr@{}}",
        r"\toprule",
        r"Audit quantity & Exact count \\",
        r"\midrule",
        f"Primary event sets & {int(row.event_sets)} \\\\",
        f"Event sets with a positive burst call & {int(row.positive_event_sets)} \\\\",
        (
            "Event sets with any ISI at/below the cutoff & "
            f"{int(row.event_sets_with_any_short_isi)} \\\\"
        ),
        (
            "Evaluable matched-label pair rows & "
            f"{int(row.evaluable_matched_label_rows)} \\\\"
        ),
        (
            "Changed matched-label pair rows & "
            f"{int(row.changed_matched_label_rows)} \\\\"
        ),
        f"Unavailable pair rows & {int(row.unavailable_rows)} \\\\",
        (
            "Evaluable rows also containing unmatched events & "
            f"{int(row.evaluable_rows_with_unmatched_events)} \\\\"
        ),
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ]
    _write_text(path, "\n".join(lines))


def _table_numerical_boundary(frame: pd.DataFrame, path: Path) -> None:
    partitions = frame[frame["record_type"] == "partition"]
    affected = frame[
        frame["record_type"].isin(["timing_affected", "matcher_affected"])
    ]
    _require(
        len(partitions) == 4 and len(affected) == 5,
        "Numerical-boundary publication table coverage drift",
    )
    lines = [
        "% GENERATED by scripts/build_publication_artifacts.py; do not edit.",
        r"\begin{table}[ht]",
        r"\centering",
        r"\scriptsize",
        (
            r"\caption{Post-confirmatory operand-aware numerical-boundary audit. "
            r"The scalar rows preserve the frozen execution; the outward-interval rows "
            r"apply the prospective portable equality policy at the derived reporting "
            r"layer. Four primary analytic point-sampled rows move from timing-discordant "
            r"to within tolerance. One additional analytic close-doublet row moves from "
            r"timing-discordant to event-set-discordant under the tighter matcher. Primary "
            r"event-set-discordant, "
            r"non-evaluable, and all canonical classifications are unchanged.}"
        ),
        r"\label{tab:numerical-boundary}",
        r"\begin{tabular}{@{}llrrrrr@{}}",
        r"\toprule",
        r"Rule & Arithmetic view & W & T & E & NE & Total \\",
        r"\midrule",
    ]
    for row in partitions.itertuples(index=False):
        lines.append(
            f"{_latex_escape(row.rule_label)} & "
            f"{_latex_escape(row.arithmetic_view)} & "
            f"{int(row.safe)} & {int(row.timing_sensitive)} & "
            f"{int(row.unsafe)} & {int(row.non_evaluable)} & "
            f"{int(row.denominator)} \\\\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\vspace{0.6em}",
            r"\resizebox{\linewidth}{!}{%",
            r"\begin{tabular}{@{}lllll@{}}",
            r"\toprule",
            r"Boundary & Cell & Stratum & Convention pair & Transition \\",
            r"\midrule",
        ]
    )
    affected = affected.sort_values(
        ["record_type", "cell_id", "stratum_id", "pair_id"],
        kind="mergesort",
    )
    for row in affected.itertuples(index=False):
        boundary_label = (
            "Timing equality"
            if row.record_type == "timing_affected"
            else "Matcher equality"
        )
        lines.append(
            f"{boundary_label} & {_latex_escape(row.cell_id)} & "
            f"{_latex_escape(row.stratum_id)} & {_latex_escape(row.pair_id)} & "
            f"{_latex_escape(row.transition)} \\\\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}}",
            r"\end{table}",
            "",
        ]
    )
    _write_text(path, "\n".join(lines))


def _split_top_level(value: str, delimiter: str = ",") -> list[str]:
    result: list[str] = []
    depth = 0
    quote: str | None = None
    start = 0
    for index, character in enumerate(value):
        if quote:
            if character == quote and (index == 0 or value[index - 1] != "\\"):
                quote = None
            continue
        if character in {"'", '"'}:
            quote = character
        elif character in "([":
            depth += 1
        elif character in ")]":
            depth -= 1
        elif character == delimiter and depth == 0:
            result.append(value[start:index].strip())
            start = index + 1
    result.append(value[start:].strip())
    return result


def _parse_scalar(value: str) -> Any:
    value = value.strip()
    if (value.startswith("'") and value.endswith("'")) or (
        value.startswith('"') and value.endswith('"')
    ):
        return value[1:-1]
    if value == "true":
        return True
    if value == "false":
        return False
    if value == "null":
        return None
    try:
        return int(value)
    except ValueError:
        try:
            return float(value)
        except ValueError as exc:
            raise PublicationBuildError(f"Unsupported selector scalar {value!r}") from exc


def _nested_value(value: Any, path: str) -> Any:
    current = value
    for part in path.split("."):
        if not isinstance(current, dict) or part not in current:
            raise PublicationBuildError(f"Selector path {path!r} is absent")
        current = current[part]
    return current


def _equal(left: Any, right: Any) -> bool:
    if left is None or right is None:
        return left is right
    if isinstance(left, float) and math.isnan(left):
        return right is None or (isinstance(right, float) and math.isnan(right))
    return left == right


def _collection(
    expression: str, source: dict[str, Any]
) -> list[Any]:
    pattern = re.fullmatch(
        r"(?P<table>[A-Za-z_][A-Za-z0-9_]*)"
        r"(?:\[(?P<filters>.*)\])?"
        r"(?:\.(?P<field>[A-Za-z_][A-Za-z0-9_]*))?",
        expression.strip(),
    )
    if not pattern:
        raise PublicationBuildError(f"Unsupported collection selector {expression!r}")
    table_name = pattern.group("table")
    rows = source.get(table_name)
    if not isinstance(rows, list):
        raise PublicationBuildError(f"Selector table {table_name!r} is absent or not a list")
    selected = rows
    filters = pattern.group("filters")
    if filters:
        for condition in _split_top_level(filters):
            match = re.fullmatch(
                r"([A-Za-z_][A-Za-z0-9_]*)(!=|=)(.+)",
                condition.strip(),
            )
            if not match:
                raise PublicationBuildError(f"Unsupported selector filter {condition!r}")
            field, operator, raw_value = match.groups()
            expected = _parse_scalar(raw_value)
            if operator == "=":
                selected = [row for row in selected if _equal(row.get(field), expected)]
            else:
                selected = [row for row in selected if not _equal(row.get(field), expected)]
    field = pattern.group("field")
    if field:
        return [row.get(field) for row in selected]
    return selected


def _evaluate_selector(selector: str, source: dict[str, Any], raw_dir: Path | None = None) -> Any:
    """Evaluate the documented, deliberately small result-selector language."""

    selector = selector.strip()
    for function in ("length", "count", "count_distinct", "min", "max", "unique"):
        prefix = f"{function}("
        if selector.startswith(prefix) and selector.endswith(")"):
            values = _collection(selector[len(prefix) : -1], source)
            if function in {"length", "count"}:
                return len(values)
            if function == "count_distinct":
                return len(set(values))
            if function == "min":
                finite = [value for value in values if value is not None]
                _require(bool(finite), f"min() selector has no evaluable values: {selector}")
                return min(finite)
            if function == "max":
                finite = [value for value in values if value is not None]
                _require(bool(finite), f"max() selector has no evaluable values: {selector}")
                return max(finite)
            unique_values = set(values)
            _require(
                len(unique_values) == 1,
                f"unique() selector returned {len(unique_values)} values: {selector}",
            )
            return next(iter(unique_values))

    if selector.startswith("subtract(") and selector.endswith(")"):
        parts = _split_top_level(selector[len("subtract(") : -1])
        _require(len(parts) == 2, f"subtract() requires two arguments: {selector}")
        return _evaluate_selector(parts[0], source, raw_dir) - _evaluate_selector(
            parts[1], source, raw_dir
        )

    if selector.startswith("ratio(") and selector.endswith(")"):
        parts = _split_top_level(selector[len("ratio(") : -1])
        _require(len(parts) == 2, f"ratio() requires two arguments: {selector}")
        return (
            _evaluate_selector(parts[0], source, raw_dir),
            _evaluate_selector(parts[1], source, raw_dir),
        )

    if selector.startswith("sampled_new_unsafe(") and selector.endswith(")"):
        table_name = selector[len("sampled_new_unsafe(") : -1].strip()
        rows = source.get(table_name)
        _require(isinstance(rows, list), f"Missing pair table for {selector}")
        frame = _frame(rows)
        dense = frame[frame["stratum_type"] == "dense"].set_index(["cell_id", "pair_id"])[
            "classification"
        ]
        sampled = frame[frame["stratum_type"] == "sampled"]
        return int(
            sum(
                row.classification == "unsafe"
                and dense.loc[(row.cell_id, row.pair_id)] != "unsafe"
                for row in sampled.itertuples(index=False)
            )
        )

    if selector.startswith("quantile_linear(") and selector.endswith(")"):
        parts = _split_top_level(selector[len("quantile_linear(") : -1])
        _require(len(parts) == 2, f"quantile_linear() requires two arguments: {selector}")
        values = [
            float(value)
            for value in _collection(parts[0], source)
            if value is not None and math.isfinite(float(value))
        ]
        probability = float(_parse_scalar(parts[1]))
        _require(values, f"quantile_linear() has no finite values: {selector}")
        _require(0 <= probability <= 1, f"Invalid quantile probability: {probability}")
        return float(np.quantile(values, probability, method="linear"))

    artifact_match = re.fullmatch(r"artifact\(cell_id='([^']+)'\)\.([A-Za-z0-9_]+)", selector)
    if artifact_match:
        _require(raw_dir is not None, "artifact() selector requires the raw artifact directory")
        cell_id, field = artifact_match.groups()
        ledger = source.get("cell_ledger", [])
        artifact_name = next(
            (row["artifact_path"] for row in ledger if row["cell_id"] == cell_id),
            None,
        )
        _require(artifact_name is not None, f"No raw artifact for selector cell {cell_id}")
        artifact_path = _resolve_inside(raw_dir, artifact_name, "artifact selector path")
        return _nested_value(_read_json(artifact_path), field)

    collection_pattern = re.fullmatch(
        r"[A-Za-z_][A-Za-z0-9_]*(?:\[.*\])?\.[A-Za-z_][A-Za-z0-9_]*",
        selector,
    )
    first_component = selector.split(".", maxsplit=1)[0].split("[", maxsplit=1)[0]
    if collection_pattern and isinstance(source.get(first_component), list):
        values = _collection(selector, source)
        _require(
            len(values) == 1,
            f"Scalar filtered selector returned {len(values)} rows: {selector}",
        )
        return values[0]

    return _nested_value(source, selector)


def _macro_source_context(
    sources: ValidatedSources,
) -> dict[str, dict[str, Any]]:
    pair = _frame(sources.tables["pairwise_comparisons"])
    strata = _frame(sources.tables["stratum_classifications"])
    analysis_tables = {
        "run_id": sources.analysis_tables_document["run_id"],
        "schema_version": sources.analysis_tables_document["schema_version"],
        **sources.tables,
        "contrast_decomposition": _contrast_decomposition(pair).to_dict(orient="records"),
        "priority_diagnostics": _priority_diagnostics(strata),
    }
    grid_phase = dict(sources.grid_phase_summary)
    canonical_phase_records = [
        scopes["canonical"]
        for scopes in grid_phase["classification_counts_by_phase_and_scope"].values()
    ]
    grid_phase["canonical_event_set_discordant_min"] = min(
        int(record["unsafe"]) for record in canonical_phase_records
    )
    grid_phase["canonical_event_set_discordant_max"] = max(
        int(record["unsafe"]) for record in canonical_phase_records
    )
    grid_phase["canonical_cells_min_across_phases"] = min(
        int(record["count"])
        for record in grid_phase[
            "canonical_cells_with_event_set_discordance_by_phase"
        ].values()
    )
    return {
        "analysis_manifest": sources.analysis_manifest,
        "analysis_tables": analysis_tables,
        "raw_manifest": sources.raw_manifest,
        "rerun_report": sources.rerun_report,
        "edge_sensitivity": sources.edge_sensitivity_summary,
        "endpoint_coverage": sources.endpoint_coverage_summary,
        "numerical_boundary": sources.numerical_boundary_summary,
        "grid_phase": grid_phase,
    }


def _format_macro_value(value: Any, format_spec: str) -> str:
    if format_spec == "integer":
        _require(isinstance(value, (int, np.integer)), f"Expected integer, got {value!r}")
        return f"{int(value)}"
    if format_spec == "decimal_3":
        return f"{float(value):.3f}"
    if format_spec == "decimal_4":
        return f"{float(value):.4f}"
    if format_spec == "decimal_6":
        return f"{float(value):.6f}"
    if format_spec in {"git_sha", "sha256"}:
        return _breakable_monospace(value)
    if format_spec == "text":
        return rf"\nolinkurl{{{value}}}"
    if format_spec.startswith("enum("):
        mapping = {
            "type_i": r"Type~I",
            "type_ii": r"Type~II",
            "indeterminate": "indeterminate",
        }
        _require(value in mapping, f"Unsupported enum value {value!r}")
        return mapping[value]
    if format_spec == "boolean":
        _require(isinstance(value, bool), f"Expected boolean, got {value!r}")
        return "yes" if value else "no"
    if format_spec == "ratio":
        _require(
            isinstance(value, tuple) and len(value) == 2,
            f"Expected ratio tuple, got {value!r}",
        )
        return f"{int(value[0])}/{int(value[1])}"
    if format_spec == "derived_enum(true=PASS,false=FAIL)":
        _require(isinstance(value, bool), f"Expected boolean gate, got {value!r}")
        return "PASS" if value else "FAIL"
    raise PublicationBuildError(f"Unsupported macro format {format_spec!r}")


def _write_result_macros(
    repository_root: Path,
    target_root: Path,
    sources: ValidatedSources,
) -> int:
    schema = _read_json(repository_root / "manuscript/result_schema.json")
    macros = schema.get("macros")
    _require(isinstance(macros, dict) and macros, "Result macro schema is empty")
    contexts = _macro_source_context(sources)
    raw_dir = sources.raw_dir
    lines = [
        "% GENERATED by scripts/build_publication_artifacts.py from checksum-validated",
        "% immutable confirmatory artifacts according to manuscript/result_schema.json.",
        "% Do not hand-edit this file or scalar results in manuscript prose.",
        r"\providecommand{\ResultToken}[1]{{\color{red!70!black}\nolinkurl{[[#1]]}}}",
        "",
    ]
    for macro_name, specification in macros.items():
        _require(
            re.fullmatch(r"Result[A-Za-z]+", macro_name) is not None,
            f"TeX result macro names must contain letters only: {macro_name}",
        )
        source_name = specification["source"]
        _require(source_name in contexts, f"Unknown macro source {source_name!r}")
        value = _evaluate_selector(
            specification["selector"],
            contexts[source_name],
            raw_dir if source_name == "raw_manifest" else None,
        )
        formatted = _format_macro_value(value, specification["format"])
        lines.append(rf"\newcommand{{\{macro_name}}}{{{formatted}}}")
    lines.append("")
    _write_text(target_root / "manuscript/result_macros.tex", "\n".join(lines))
    return len(macros)


def _write_source_csvs(frames: dict[str, pd.DataFrame], generated_dir: Path) -> None:
    _write_csv(
        generated_dir / "figure1_operating_map_source.csv",
        frames["contrast_decomposition"],
    )
    _write_csv(
        generated_dir / "figure2_timing_sampling_source.csv",
        frames["grid_phase"],
    )
    _write_csv(generated_dir / "figure3_prc_source.csv", frames["prc"])
    _write_csv(generated_dir / "figure3_synchrony_source.csv", frames["synchrony"])
    _write_csv(
        generated_dir / "figure4_event_rasters_source.csv",
        frames["event_rasters"],
    )
    _write_csv(
        generated_dir / "figure_s1_worst_pair_envelope_source.csv",
        frames["operating_map"],
    )
    _write_csv(
        generated_dir / "figure_s2_timing_sampling_source.csv",
        frames["timing_sampling"],
    )
    _write_csv(generated_dir / "table_model_summary_source.csv", frames["model_summary"])
    _write_csv(generated_dir / "table_sampling_map_source.csv", frames["sampling_map"])
    _write_csv(generated_dir / "table_full_design_source.csv", frames["full_design"])
    _write_csv(generated_dir / "table_rerun_source.csv", frames["rerun"])
    _write_csv(
        generated_dir / "table_edge_sensitivity_source.csv",
        frames["edge_sensitivity"],
    )
    _write_csv(
        generated_dir / "table_contrast_decomposition_source.csv",
        frames["contrast_decomposition"],
    )
    _write_csv(generated_dir / "table_refinement_source.csv", frames["refinement"])
    _write_csv(
        generated_dir / "table_derivative_thresholds_source.csv",
        frames["derivative_thresholds"],
    )
    _write_csv(
        generated_dir / "table_reference_characterization_source.csv",
        frames["reference_characterization"],
    )
    _write_csv(
        generated_dir / "table_burst_coverage_source.csv",
        frames["burst_coverage"],
    )
    _write_csv(
        generated_dir / "table_numerical_boundary_source.csv",
        frames["numerical_boundary"],
    )


def _output_checksums(target_root: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for relative in PUBLICATION_FILES:
        if relative.endswith("artifact_manifest.json"):
            continue
        path = target_root / relative
        _require(path.is_file(), f"Expected publication output is absent: {path}")
        _require(path.stat().st_size > 0, f"Expected publication output is empty: {path}")
        result[relative] = _sha256(path)
    return dict(sorted(result.items()))


def build_publication_artifacts(
    repository_root: Path,
    target_root: Path,
    raw_manifest_path: Path | None = None,
    analysis_manifest_path: Path | None = None,
    derived_dir: Path | None = None,
    rerun_report_path: Path | None = None,
    edge_sensitivity_manifest_path: Path | None = None,
    endpoint_coverage_manifest_path: Path | None = None,
    reference_characterization_manifest_path: Path | None = None,
    numerical_boundary_manifest_path: Path | None = None,
    grid_phase_manifest_path: Path | None = None,
) -> dict[str, Any]:
    """Build the complete deterministic publication artifact set."""

    repository_root = repository_root.resolve()
    target_root = target_root.resolve()
    sources = validate_sources(
        repository_root,
        raw_manifest_path,
        analysis_manifest_path,
        derived_dir,
        rerun_report_path,
        edge_sensitivity_manifest_path,
        endpoint_coverage_manifest_path,
        reference_characterization_manifest_path,
        numerical_boundary_manifest_path,
        grid_phase_manifest_path,
    )
    central_counts = _assert_publication_invariants(sources)
    frames = _prepare_frames(sources)

    manuscript_dir = target_root / "manuscript"
    figures_dir = manuscript_dir / "figures"
    generated_dir = manuscript_dir / "generated"
    figures_dir.mkdir(parents=True, exist_ok=True)
    generated_dir.mkdir(parents=True, exist_ok=True)

    _write_source_csvs(frames, generated_dir)
    _figure_contrast_families(
        frames["contrast_decomposition"], figures_dir / "figure1_operating_map"
    )
    _figure_grid_phase(
        frames["grid_phase"], figures_dir / "figure2_timing_sampling"
    )
    _figure_controls(
        frames["prc"], frames["synchrony"], figures_dir / "figure3_controls"
    )
    _figure_event_rasters(
        frames["event_rasters"], figures_dir / "figure4_event_rasters"
    )
    _figure_operating_map(
        frames["operating_map"], figures_dir / "figure_s1_worst_pair_envelope"
    )
    _figure_timing_sampling(
        frames["timing_sampling"], figures_dir / "figure_s2_timing_sampling"
    )
    _table_model_summary(
        frames["model_summary"], generated_dir / "table_model_summary.tex"
    )
    _table_sampling_map(
        frames["sampling_map"], generated_dir / "table_sampling_map.tex"
    )
    _table_full_design(
        frames["full_design"], generated_dir / "table_full_design.tex"
    )
    _table_rerun(frames["rerun"], generated_dir / "table_rerun.tex")
    _table_edge_sensitivity(
        frames["edge_sensitivity"], generated_dir / "table_edge_sensitivity.tex"
    )
    _table_contrast_decomposition(
        frames["contrast_decomposition"],
        generated_dir / "table_contrast_decomposition.tex",
    )
    _table_refinement(
        frames["refinement"], generated_dir / "table_refinement.tex"
    )
    _table_derivative_thresholds(
        frames["derivative_thresholds"],
        generated_dir / "table_derivative_thresholds.tex",
    )
    _table_reference_characterization(
        frames["reference_characterization"],
        generated_dir / "table_reference_characterization.tex",
    )
    _table_burst_coverage(
        frames["burst_coverage"], generated_dir / "table_burst_coverage.tex"
    )
    _table_numerical_boundary(
        frames["numerical_boundary"],
        generated_dir / "table_numerical_boundary.tex",
    )
    macro_count = _write_result_macros(repository_root, target_root, sources)

    manifest = {
        "schema_version": GENERATOR_SCHEMA_VERSION,
        "generator": "scripts/build_publication_artifacts.py",
        "generator_sha256": _sha256(repository_root / "scripts/build_publication_artifacts.py"),
        "publication_contracts": {
            "manuscript/result_schema.json": _sha256(
                repository_root / "manuscript/result_schema.json"
            )
        },
        "default_frozen_source_contract": dict(sorted(FROZEN_SHA256.items())),
        "selected_sources": sources.selected_sources,
        "source_verification_counts": sources.verification_counts,
        "central_counts": central_counts,
        "source_row_counts": {
            "operating_map": len(frames["operating_map"]),
            "timing_sampling": len(frames["timing_sampling"]),
            "model_summary": len(frames["model_summary"]),
            "sampling_map": len(frames["sampling_map"]),
            "full_design": len(frames["full_design"]),
            "prc": len(frames["prc"]),
            "synchrony": len(frames["synchrony"]),
            "rerun": len(frames["rerun"]),
            "edge_sensitivity": len(frames["edge_sensitivity"]),
            "contrast_decomposition": len(frames["contrast_decomposition"]),
            "refinement": len(frames["refinement"]),
            "derivative_thresholds": len(frames["derivative_thresholds"]),
            "reference_characterization": len(
                frames["reference_characterization"]
            ),
            "burst_coverage": len(frames["burst_coverage"]),
            "numerical_boundary": len(frames["numerical_boundary"]),
            "grid_phase": len(frames["grid_phase"]),
            "event_rasters": len(frames["event_rasters"]),
        },
        "result_macro_count": macro_count,
        "output_checksums": _output_checksums(target_root),
    }
    _canonical_json(generated_dir / "artifact_manifest.json", manifest)
    return manifest


def _publication_hashes(root: Path) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for relative in PUBLICATION_FILES:
        path = root / relative
        _require(path.is_file(), f"Missing publication output {relative}")
        _require(path.stat().st_size > 0, f"Empty publication output {relative}")
        hashes[relative] = _sha256(path)
    return hashes


def _compare_output_roots(left: Path, right: Path, label: str) -> None:
    left_hashes = _publication_hashes(left)
    right_hashes = _publication_hashes(right)
    differences = {
        path: (left_hashes[path], right_hashes[path])
        for path in PUBLICATION_FILES
        if left_hashes[path] != right_hashes[path]
    }
    _require(not differences, f"{label} output mismatch: {differences}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repository-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Repository containing publication inputs and output directories.",
    )
    parser.add_argument(
        "--raw-manifest",
        type=Path,
        default=BASELINE_MANIFEST_REL,
        help=(
            "Immutable confirmatory raw manifest. Relative paths are resolved from "
            "--repository-root; defaults to the frozen publication manifest."
        ),
    )
    parser.add_argument(
        "--analysis-manifest",
        type=Path,
        help=(
            "Governed analysis manifest. Defaults to analysis_manifest.json inside "
            "--derived-dir, or the frozen publication analysis directory."
        ),
    )
    parser.add_argument(
        "--derived-dir",
        type=Path,
        help=(
            "Directory containing governed analysis outputs. Defaults to the parent "
            "of --analysis-manifest, or the frozen publication analysis directory."
        ),
    )
    parser.add_argument(
        "--rerun-report",
        type=Path,
        default=RERUN_REPORT_REL,
        help=(
            "Governed rerun-validation report. Relative paths are resolved from "
            "--repository-root; defaults to the frozen publication report."
        ),
    )
    parser.add_argument(
        "--edge-sensitivity-manifest",
        type=Path,
        default=EDGE_SENSITIVITY_MANIFEST_REL,
        help=(
            "Governed POST-HOC EXPLORATORY edge-sensitivity manifest. Relative paths "
            "are resolved from --repository-root."
        ),
    )
    parser.add_argument(
        "--endpoint-coverage-manifest",
        type=Path,
        default=ENDPOINT_COVERAGE_MANIFEST_REL,
        help=(
            "Checksummed post-confirmatory endpoint-coverage audit manifest. "
            "Relative paths are resolved from --repository-root."
        ),
    )
    parser.add_argument(
        "--reference-characterization-manifest",
        type=Path,
        default=REFERENCE_CHARACTERIZATION_MANIFEST_REL,
        help=(
            "Checksummed rebuilt-reference characterization manifest. Relative "
            "paths are resolved from --repository-root."
        ),
    )
    parser.add_argument(
        "--numerical-boundary-manifest",
        type=Path,
        default=NUMERICAL_BOUNDARY_MANIFEST_REL,
        help=(
            "Checksummed post-confirmatory numerical-boundary audit manifest. "
            "Relative paths are resolved from --repository-root."
        ),
    )
    parser.add_argument(
        "--grid-phase-manifest",
        type=Path,
        default=GRID_PHASE_MANIFEST_REL,
        help=(
            "Checksummed post-confirmatory grid-phase sensitivity manifest. "
            "Relative paths are resolved from --repository-root."
        ),
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--verify-determinism",
        action="store_true",
        help="Require two isolated byte-identical builds before publishing outputs.",
    )
    mode.add_argument(
        "--check",
        action="store_true",
        help="Rebuild in isolation and byte-compare with existing publication outputs.",
    )
    return parser.parse_args()


def _resolve_cli_path(repository_root: Path, value: Path) -> Path:
    return (value if value.is_absolute() else repository_root / value).resolve()


def main() -> int:
    args = _parse_args()
    repository_root = args.repository_root.resolve()
    raw_manifest_path = _resolve_cli_path(repository_root, args.raw_manifest)
    rerun_report_path = _resolve_cli_path(repository_root, args.rerun_report)
    edge_manifest_path = _resolve_cli_path(
        repository_root, args.edge_sensitivity_manifest
    )
    endpoint_manifest_path = _resolve_cli_path(
        repository_root, args.endpoint_coverage_manifest
    )
    reference_manifest_path = _resolve_cli_path(
        repository_root, args.reference_characterization_manifest
    )
    numerical_boundary_manifest_path = _resolve_cli_path(
        repository_root, args.numerical_boundary_manifest
    )
    grid_phase_manifest_path = _resolve_cli_path(
        repository_root, args.grid_phase_manifest
    )
    if args.derived_dir is not None:
        derived_dir = _resolve_cli_path(repository_root, args.derived_dir)
    elif args.analysis_manifest is not None:
        derived_dir = _resolve_cli_path(repository_root, args.analysis_manifest).parent
    else:
        derived_dir = (repository_root / ANALYSIS_DIR_REL).resolve()
    analysis_manifest_path = (
        _resolve_cli_path(repository_root, args.analysis_manifest)
        if args.analysis_manifest is not None
        else derived_dir / "analysis_manifest.json"
    )

    source_arguments = (
        raw_manifest_path,
        analysis_manifest_path,
        derived_dir,
        rerun_report_path,
        edge_manifest_path,
        endpoint_manifest_path,
        reference_manifest_path,
        numerical_boundary_manifest_path,
        grid_phase_manifest_path,
    )

    if args.check:
        with tempfile.TemporaryDirectory(prefix="spikebias-publication-check-") as temp:
            staged = Path(temp)
            build_publication_artifacts(repository_root, staged, *source_arguments)
            _compare_output_roots(repository_root, staged, "checked-in versus recomputed")
        print("Publication artifact check: PASS (all outputs byte-identical)")
        return 0

    if args.verify_determinism:
        with (
            tempfile.TemporaryDirectory(prefix="spikebias-publication-a-") as first_temp,
            tempfile.TemporaryDirectory(prefix="spikebias-publication-b-") as second_temp,
        ):
            first = Path(first_temp)
            second = Path(second_temp)
            build_publication_artifacts(repository_root, first, *source_arguments)
            build_publication_artifacts(repository_root, second, *source_arguments)
            _compare_output_roots(first, second, "isolated deterministic builds")

    manifest = build_publication_artifacts(
        repository_root, repository_root, *source_arguments
    )
    print(
        "Publication artifact build: PASS "
        f"({len(manifest['output_checksums'])} checksummed outputs; "
        f"{manifest['result_macro_count']} result macros)"
    )
    print(
        "Artifact manifest SHA256="
        f"{_sha256(repository_root / 'manuscript/generated/artifact_manifest.json')}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
