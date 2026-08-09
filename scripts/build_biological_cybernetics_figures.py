"""Build deterministic Biological Cybernetics figures and selector artifacts.

The builder reads frozen row-level scientific artifacts and produces a focused
six-figure vector set. It does not import the manuscript or alter any
scientific analysis, configuration, or governance file.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import tempfile
from collections import Counter, defaultdict
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

os.environ["SOURCE_DATE_EPOCH"] = "1786233600"

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager, patches, ticker

from spikebias.path_safety import prepare_empty_output_directory, write_new_bytes

ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "confirmatory-20260729T231645.375807Z"
PAIRWISE_PATH = (
    ROOT / "results" / "derived" / RUN_ID / "pairwise_comparisons.csv"
)
PHASE_PATH = (
    ROOT / "results" / "robustness" / "grid-phase-support" / "grid_phase_pairwise.csv"
)
EVENT_SOURCE_PATH = ROOT / "manuscript" / "generated" / "figure4_event_rasters_source.csv"
SUPPLEMENT1_PATH = (
    ROOT / "manuscript" / "generated" / "figure_s1_worst_pair_envelope_source.csv"
)
SUPPLEMENT2_PATH = (
    ROOT / "manuscript" / "generated" / "figure_s2_timing_sampling_source.csv"
)
SUPPLEMENT3_PRC_PATH = ROOT / "manuscript" / "generated" / "figure3_prc_source.csv"
SUPPLEMENT3_SYNCHRONY_PATH = (
    ROOT / "manuscript" / "generated" / "figure3_synchrony_source.csv"
)
DEFAULT_OUTPUT_DIR = (
    ROOT / "manuscript" / "springer" / "generated" / "biological-cybernetics"
)

ANALYSIS_ID = "BC-FIGURES-001"
FIGURE_WIDTH_MM = 174.0
MM_PER_INCH = 25.4
CUTOFFS = ("0.005", "0.01", "0.02", "0.05", "0.10")
CANONICAL_MODELS = {
    "hindmarsh_rose",
    "hodgkin_huxley",
    "izhikevich",
    "morris_lecar",
}
CATEGORIES = (
    "within_tolerance",
    "timing_discordant",
    "event_set_discordant",
    "non_evaluable",
)
CLASSIFICATION_DISPLAY = {
    "safe": "within_tolerance",
    "timing_sensitive": "timing_discordant",
    "unsafe": "event_set_discordant",
    "non_evaluable": "non_evaluable",
}

LOCALIZATION_PAIRS = {
    "vth_mid_root__vs__vth_mid_grid",
    "vth_mid_root__vs__vth_mid_linear",
    "vth_mid_grid__vs__vth_mid_linear",
}
THRESHOLD_LEVEL_PAIRS = {
    "vth_low_root__vs__vth_mid_root",
    "vth_low_root__vs__vth_high_root",
    "vth_mid_root__vs__vth_high_root",
}
CONTRAST_LABELS = {
    "localization_only": "localization",
    "threshold_level_definition": "threshold level",
    "predicate_or_feature": "predicate / feature",
}

POLICY_ORDER = (
    "guarded_common_evaluation_after_detection",
    "native_phase_dependent_recorded_window",
    "intersect_and_crop_before_detection",
)
POLICY_LABELS = {
    "guarded_common_evaluation_after_detection": "guarded",
    "native_phase_dependent_recorded_window": "native",
    "intersect_and_crop_before_detection": "crop-first",
}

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
CONVENTION_LABELS = {
    "vth_low_root": "V-low root",
    "vth_mid_root": "V-mid root",
    "vth_high_root": "V-high root",
    "vth_mid_grid": "V-mid grid",
    "vth_mid_linear": "V-mid linear",
    "vpeak_quadratic": "V-peak quadratic",
    "dvdt_peak_quadratic": "dV/dt peak",
    "dvdt_threshold_linear": "dV/dt threshold",
}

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
    "hindmarsh_rose:bursting": "Hindmarsh-Rose, bursting",
    "hodgkin_huxley:near_threshold": "Hodgkin-Huxley, near threshold",
    "hodgkin_huxley:tonic": "Hodgkin-Huxley, tonic",
    "izhikevich:regular_spiking": "Izhikevich, regular spiking",
    "morris_lecar:near_threshold": "Morris-Lecar, near threshold",
    "morris_lecar:tonic": "Morris-Lecar, tonic",
    "analytic:transverse": "analytic, transverse",
    "analytic:asymmetric": "analytic, asymmetric",
    "analytic:grazing": "analytic, grazing",
    "analytic:close_doublet": "analytic, close doublet",
}
SAMPLE_INTERVAL_LABELS = ("0.01", "0.025", "0.05", "0.1", "0.25", "0.5", "1")
STRATUM_ORDER = (
    "dense_reference",
    *(f"point:{value}" for value in SAMPLE_INTERVAL_LABELS),
    *(f"antialias:{value}" for value in SAMPLE_INTERVAL_LABELS),
)

INK = "#20242A"
GRID = "#D7DCE1"
BLUE = "#356A9A"
ORANGE = "#C56A1A"
MID_GREY = "#8A929A"
LIGHT_GREY = "#E7EAED"
WHITE = "#FFFFFF"

CATEGORY_STYLE = {
    "within_tolerance": {"facecolor": LIGHT_GREY, "edgecolor": INK, "hatch": ""},
    "timing_discordant": {"facecolor": BLUE, "edgecolor": INK, "hatch": "///"},
    "event_set_discordant": {"facecolor": ORANGE, "edgecolor": INK, "hatch": "xx"},
    "non_evaluable": {"facecolor": WHITE, "edgecolor": INK, "hatch": "..."},
}

FIGURE1_COLUMNS = (
    "analysis_id",
    "scope",
    "contrast_family",
    "pair_id_count",
    "pair_rows",
    *CATEGORIES,
    *(f"{category}_fraction" for category in CATEGORIES),
)
FIGURE2A_COLUMNS = (
    "analysis_id",
    "scope",
    "normalized_q95_cutoff",
    "timing_eligible_rows",
    "rows_strictly_exceeding",
    "finite_design_fraction_exceeding",
)
FIGURE2A_SURVIVAL_COLUMNS = (
    "analysis_id",
    "scope",
    "curve_index",
    "cell_id",
    "stratum_id",
    "pair_id",
    "normalized_q95_value",
    "timing_eligible_rows",
    "rows_strictly_exceeding_at_value",
    "finite_design_fraction_exceeding_at_value",
)
FIGURE2B_COLUMNS = (
    "analysis_id",
    "policy_id",
    "display_policy",
    "grid_phase_fraction",
    "event_set_discordant",
    "denominator",
    "finite_design_fraction",
    "base_rows_changing_category",
)
FIGURE3_SELECTED_COLUMNS = (
    "analysis_id",
    "selection_id",
    "selector_rule",
    "tie_count_at_extreme",
    "run_id",
    "cell_id",
    "stratum_id",
    "pair_id",
    "classification",
    "q95_normalized_isi",
    "unmatched_fraction",
)
FIGURE3_EVENT_COLUMNS = (
    "analysis_id",
    "selection_id",
    "cell_id",
    "stratum_id",
    "pair_id",
    "convention_id",
    "display_convention",
    "pair_role",
    "event_present",
    "event_time_from_focal_isi",
    "reference_median_isi",
    "focal_time",
)


class BiologicalCyberneticsFigureError(RuntimeError):
    """Raised when a selector, source artifact, or archived figure drifts."""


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


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _decimal(value: Any, label: str) -> Decimal:
    try:
        result = Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise BiologicalCyberneticsFigureError(
            f"{label} is not a decimal number: {value!r}"
        ) from exc
    if not result.is_finite():
        raise BiologicalCyberneticsFigureError(f"{label} must be finite")
    return result


def _canonical_pairwise_rows() -> list[dict[str, str]]:
    rows = _read_csv(PAIRWISE_PATH)
    canonical = [row for row in rows if row["model"] in CANONICAL_MODELS]
    if len(canonical) != 2520:
        raise BiologicalCyberneticsFigureError(
            f"canonical pairwise denominator drifted: {len(canonical)}"
        )
    if {row["run_id"] for row in canonical} != {RUN_ID}:
        raise BiologicalCyberneticsFigureError("pairwise run identity drifted")
    if Counter(row["stratum_type"] for row in canonical) != {
        "dense": 168,
        "sampled": 2352,
    }:
        raise BiologicalCyberneticsFigureError("dense/sampled denominator drifted")
    return canonical


def _contrast_family_sources(
    rows: list[dict[str, str]],
) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    pair_ids = {row["pair_id"] for row in rows}
    if len(pair_ids) != 28:
        raise BiologicalCyberneticsFigureError("convention-pair inventory drifted")
    if not LOCALIZATION_PAIRS.isdisjoint(THRESHOLD_LEVEL_PAIRS):
        raise BiologicalCyberneticsFigureError("contrast-family selectors overlap")
    predicate_pairs = pair_ids.difference(LOCALIZATION_PAIRS | THRESHOLD_LEVEL_PAIRS)
    families = {
        "localization_only": sorted(LOCALIZATION_PAIRS),
        "threshold_level_definition": sorted(THRESHOLD_LEVEL_PAIRS),
        "predicate_or_feature": sorted(predicate_pairs),
    }
    if set().union(*(set(values) for values in families.values())) != pair_ids:
        raise BiologicalCyberneticsFigureError("contrast families do not cover all pairs")

    sources: list[dict[str, Any]] = []
    for scope in ("dense", "sampled"):
        scope_rows = [row for row in rows if row["stratum_type"] == scope]
        for family, family_pairs in families.items():
            selected = [row for row in scope_rows if row["pair_id"] in family_pairs]
            counts = Counter(CLASSIFICATION_DISPLAY[row["classification"]] for row in selected)
            denominator = len(selected)
            sources.append(
                {
                    "analysis_id": ANALYSIS_ID,
                    "scope": scope,
                    "contrast_family": family,
                    "pair_id_count": len(family_pairs),
                    "pair_rows": denominator,
                    **{category: counts[category] for category in CATEGORIES},
                    **{
                        f"{category}_fraction": format(
                            counts[category] / denominator, ".17g"
                        )
                        for category in CATEGORIES
                    },
                }
            )
    return sources, families


def _exceedance_sources(
    rows: list[dict[str, str]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    cutoff_sources: list[dict[str, Any]] = []
    survival_sources: list[dict[str, Any]] = []
    expected_counts = {
        "dense": [124, 101, 68, 32, 9],
        "sampled": [1585, 1366, 1000, 456, 120],
    }
    expected_denominators = {"dense": 168, "sampled": 1950}
    for scope in ("dense", "sampled"):
        eligible = [
            row
            for row in rows
            if row["stratum_type"] == scope
            and row["classification"] in {"safe", "timing_sensitive"}
        ]
        if len(eligible) != expected_denominators[scope]:
            raise BiologicalCyberneticsFigureError(
                f"{scope} timing-eligible denominator drifted: {len(eligible)}"
            )
        eligible.sort(
            key=lambda row: (
                _decimal(row["q95_normalized_isi"], "q95_normalized_isi"),
                row["cell_id"],
                row["stratum_id"],
                row["pair_id"],
            )
        )
        values = [
            _decimal(row["q95_normalized_isi"], "q95_normalized_isi")
            for row in eligible
        ]
        for curve_index, (row, value) in enumerate(
            zip(eligible, values, strict=True), start=1
        ):
            count = sum(candidate > value for candidate in values)
            survival_sources.append(
                {
                    "analysis_id": ANALYSIS_ID,
                    "scope": scope,
                    "curve_index": curve_index,
                    "cell_id": row["cell_id"],
                    "stratum_id": row["stratum_id"],
                    "pair_id": row["pair_id"],
                    "normalized_q95_value": row["q95_normalized_isi"],
                    "timing_eligible_rows": len(eligible),
                    "rows_strictly_exceeding_at_value": count,
                    "finite_design_fraction_exceeding_at_value": format(
                        count / len(eligible), ".17g"
                    ),
                }
            )
        for index, cutoff_label in enumerate(CUTOFFS):
            cutoff = Decimal(cutoff_label)
            count = sum(value > cutoff for value in values)
            if count != expected_counts[scope][index]:
                raise BiologicalCyberneticsFigureError(
                    f"{scope} cutoff {cutoff_label} count drifted: {count}"
                )
            cutoff_sources.append(
                {
                    "analysis_id": ANALYSIS_ID,
                    "scope": scope,
                    "normalized_q95_cutoff": cutoff_label,
                    "timing_eligible_rows": len(eligible),
                    "rows_strictly_exceeding": count,
                    "finite_design_fraction_exceeding": format(
                        count / len(eligible), ".17g"
                    ),
                }
            )
    return cutoff_sources, survival_sources


def _phase_sources() -> list[dict[str, Any]]:
    rows = _read_csv(PHASE_PATH)
    if len(rows) != 56_448:
        raise BiologicalCyberneticsFigureError(
            f"phase pairwise denominator drifted: {len(rows)}"
        )
    observed_policies = {row["support_policy"] for row in rows}
    if observed_policies != set(POLICY_ORDER):
        raise BiologicalCyberneticsFigureError(
            f"phase policy inventory drifted: {sorted(observed_policies)}"
        )

    phase_counts: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    base_classes: dict[tuple[str, str, str, str, str], set[str]] = defaultdict(set)
    for row in rows:
        policy = row["support_policy"]
        phase = format(_decimal(row["grid_phase_fraction"], "grid_phase_fraction"), "g")
        phase_counts[(policy, phase)][row["classification"]] += 1
        base_key = (
            policy,
            row["cell_id"],
            row["sample_mode"],
            row["sample_interval"],
            row["pair_id"],
        )
        base_classes[base_key].add(row["classification"])

    changed = Counter(
        key[0] for key, classifications in base_classes.items() if len(classifications) > 1
    )
    expected_changed = {
        "guarded_common_evaluation_after_detection": 38,
        "native_phase_dependent_recorded_window": 84,
        "intersect_and_crop_before_detection": 53,
    }
    if dict(changed) != expected_changed:
        raise BiologicalCyberneticsFigureError(
            f"phase changed-row counts drifted: {dict(changed)}"
        )

    sources: list[dict[str, Any]] = []
    phases = tuple(format(Decimal(index) / Decimal(8), "g") for index in range(8))
    for policy in POLICY_ORDER:
        for phase in phases:
            counts = phase_counts[(policy, phase)]
            denominator = sum(counts.values())
            if denominator != 2352:
                raise BiologicalCyberneticsFigureError(
                    f"{policy} phase {phase} denominator drifted: {denominator}"
                )
            unsafe = counts["unsafe"]
            sources.append(
                {
                    "analysis_id": ANALYSIS_ID,
                    "policy_id": policy,
                    "display_policy": POLICY_LABELS[policy],
                    "grid_phase_fraction": phase,
                    "event_set_discordant": unsafe,
                    "denominator": denominator,
                    "finite_design_fraction": format(unsafe / denominator, ".17g"),
                    "base_rows_changing_category": changed[policy],
                }
            )
    return sources


def _selected_pair_rows(
    rows: list[dict[str, str]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    dense = [
        row
        for row in rows
        if row["stratum_type"] == "dense" and row["q95_normalized_isi"]
    ]
    maximum_q95 = max(_decimal(row["q95_normalized_isi"], "q95") for row in dense)
    dense_ties = sorted(
        [
            row
            for row in dense
            if _decimal(row["q95_normalized_isi"], "q95") == maximum_q95
        ],
        key=lambda row: (row["cell_id"], row["stratum_id"], row["pair_id"]),
    )
    sampled = [
        row
        for row in rows
        if row["stratum_type"] == "sampled" and row["classification"] == "unsafe"
    ]
    maximum_unmatched = max(
        _decimal(row["unmatched_fraction"], "unmatched_fraction") for row in sampled
    )
    sampled_ties = sorted(
        [
            row
            for row in sampled
            if _decimal(row["unmatched_fraction"], "unmatched_fraction")
            == maximum_unmatched
        ],
        key=lambda row: (row["cell_id"], row["stratum_id"], row["pair_id"]),
    )

    rules = {
        "dense_max_q95": (
            "filter canonical dense rows with nonempty q95_normalized_isi; "
            "maximize exact stored decimal q95_normalized_isi; break ties "
            "lexicographically by (cell_id, stratum_id, pair_id)"
        ),
        "sampled_max_unmatched": (
            "filter canonical sampled source-classification unsafe rows; "
            "maximize exact stored decimal unmatched_fraction; break ties "
            "lexicographically by (cell_id, stratum_id, pair_id)"
        ),
    }
    selected = {
        "dense_max_q95": (dense_ties[0], len(dense_ties), rules["dense_max_q95"]),
        "sampled_max_unmatched": (
            sampled_ties[0],
            len(sampled_ties),
            rules["sampled_max_unmatched"],
        ),
    }

    source_rows = []
    selectors: dict[str, Any] = {}
    for selection_id, (row, tie_count, rule) in selected.items():
        source_rows.append(
            {
                "analysis_id": ANALYSIS_ID,
                "selection_id": selection_id,
                "selector_rule": rule,
                "tie_count_at_extreme": tie_count,
                "run_id": row["run_id"],
                "cell_id": row["cell_id"],
                "stratum_id": row["stratum_id"],
                "pair_id": row["pair_id"],
                "classification": row["classification"],
                "q95_normalized_isi": row["q95_normalized_isi"],
                "unmatched_fraction": row["unmatched_fraction"],
            }
        )
        selectors[selection_id] = {
            "rule": rule,
            "tie_count_at_extreme": tie_count,
            "selected_row_key": {
                "run_id": row["run_id"],
                "cell_id": row["cell_id"],
                "stratum_id": row["stratum_id"],
                "pair_id": row["pair_id"],
            },
            "selected_value": (
                row["q95_normalized_isi"]
                if selection_id == "dense_max_q95"
                else row["unmatched_fraction"]
            ),
        }
    return source_rows, selectors


def _event_sources(selectors: dict[str, Any]) -> list[dict[str, Any]]:
    archived = _read_csv(EVENT_SOURCE_PATH)
    case_map = {
        "dense_max_q95": "dense_max_q95",
        "sampled_max_unmatched": "sampled_max_unmatched",
    }
    sources: list[dict[str, Any]] = []
    for selection_id, case_id in case_map.items():
        key = selectors[selection_id]["selected_row_key"]
        case_rows = [row for row in archived if row["case_id"] == case_id]
        if len(case_rows) != len(CONVENTION_ORDER):
            raise BiologicalCyberneticsFigureError(
                f"event-source inventory drifted for {selection_id}"
            )
        if {
            (row["cell_id"], row["stratum_id"], row["pair_id"])
            for row in case_rows
        } != {(key["cell_id"], key["stratum_id"], key["pair_id"])}:
            raise BiologicalCyberneticsFigureError(
                f"event source disagrees with selector for {selection_id}"
            )
        if {row["convention_id"] for row in case_rows} != set(CONVENTION_ORDER):
            raise BiologicalCyberneticsFigureError(
                f"event source lacks a convention for {selection_id}"
            )
        left, right = key["pair_id"].split("__vs__", maxsplit=1)
        for row in sorted(
            case_rows,
            key=lambda item: CONVENTION_ORDER.index(item["convention_id"]),
        ):
            convention = row["convention_id"]
            role = (
                "first"
                if convention == left
                else "second"
                if convention == right
                else "other"
            )
            sources.append(
                {
                    "analysis_id": ANALYSIS_ID,
                    "selection_id": selection_id,
                    "cell_id": row["cell_id"],
                    "stratum_id": row["stratum_id"],
                    "pair_id": row["pair_id"],
                    "convention_id": convention,
                    "display_convention": CONVENTION_LABELS[convention],
                    "pair_role": role,
                    "event_present": row["event_present"].lower(),
                    "event_time_from_focal_isi": row["event_time_from_focal_isi"],
                    "reference_median_isi": row["reference_median_isi"],
                    "focal_time": row["focal_time"],
                }
            )
    return sources


def _selectors_payload(
    families: dict[str, list[str]],
    figure3_selectors: dict[str, Any],
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "analysis_id": ANALYSIS_ID,
        "figure1": {
            "scope": "canonical rows only; dense and sampled displayed separately",
            "classification_map": CLASSIFICATION_DISPLAY,
            "contrast_families": families,
            "partition_rule": (
                "localization-only and threshold-level use the six explicit pair IDs; "
                "predicate/feature is the exact complement in the 28-pair inventory"
            ),
        },
        "figure2a": {
            "candidate_rule": (
                "canonical rows whose frozen source class is safe or timing_sensitive"
            ),
            "curve_rule": (
                "empirical survival S(x) = finite-design fraction with exact stored "
                "q95_normalized_isi > x; step drops at every observed value"
            ),
            "curve_source_rows": {"dense": 168, "sampled": 1950},
            "cutoffs": list(CUTOFFS),
            "exceedance_rule": "exact stored decimal q95_normalized_isi > cutoff",
            "denominator_rule": "fixed timing-eligible finite-design rows within scope",
            "interpretation": (
                "empirical finite-design fraction only; no inferential interpretation"
            ),
        },
        "figure2b": {
            "candidate_rule": "all 2,352 canonical pair-strata at each policy and phase",
            "metric": "count of source classification unsafe (event-set-discordant)",
            "policies": [
                {"policy_id": policy, "display_policy": POLICY_LABELS[policy]}
                for policy in POLICY_ORDER
            ],
            "phases": [format(Decimal(index) / Decimal(8), "g") for index in range(8)],
        },
        "figure3": figure3_selectors,
        "online_resources": {
            "figure_s1": {
                "source": SUPPLEMENT1_PATH.relative_to(ROOT).as_posix(),
                "scope": "locked 10-cell by 15-stratum worst-pair envelope",
                "masked_non_evaluable_encoding": (
                    "x over any evaluable aggregate containing a masked "
                    "non-evaluable pair"
                ),
            },
            "figure_s2": {
                "source": SUPPLEMENT2_PATH.relative_to(ROOT).as_posix(),
                "scope": "locked 10-cell by 15-stratum timing and sampling summary",
                "summary_rule": "raw cell values with group median and IQR",
            },
            "figure_s3": {
                "sources": [
                    SUPPLEMENT3_PRC_PATH.relative_to(ROOT).as_posix(),
                    SUPPLEMENT3_SYNCHRONY_PATH.relative_to(ROOT).as_posix(),
                ],
                "scope": "locked constructed phase-response and synchrony controls",
            },
        },
    }


def _configure_matplotlib() -> None:
    arial = Path(font_manager.findfont("Arial", fallback_to_default=False))
    if arial.name.lower() not in {"arial.ttf", "arialmt.ttf"}:
        raise BiologicalCyberneticsFigureError(f"Arial resolution drifted: {arial}")
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial"],
            "font.size": 8.5,
            "axes.labelsize": 9,
            "axes.linewidth": 0.7,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "ps.useafm": False,
            "hatch.linewidth": 0.6,
            "lines.linewidth": 1.35,
            "savefig.facecolor": WHITE,
            "figure.facecolor": WHITE,
            "axes.facecolor": WHITE,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.edgecolor": INK,
        }
    )


def _style_axis(ax: Any) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(width=0.7, length=3)
    ax.set_axisbelow(True)


def _panel_label(ax: Any, label: str) -> None:
    ax.text(
        -0.13,
        1.035,
        label,
        transform=ax.transAxes,
        fontsize=11,
        fontweight="bold",
        va="bottom",
        ha="left",
    )


def _save_vector_pair(fig: Any, output_dir: Path, stem: str) -> None:
    fixed_time = datetime(2026, 8, 9, tzinfo=UTC)
    fig.savefig(
        output_dir / f"{stem}.pdf",
        format="pdf",
        bbox_inches=None,
        metadata={
            "Title": "",
            "Author": "",
            "Subject": "Biological Cybernetics figure",
            "Creator": "build_biological_cybernetics_figures.py",
            "Producer": "Matplotlib",
            "CreationDate": fixed_time,
            "ModDate": fixed_time,
        },
    )
    fig.savefig(
        output_dir / f"{stem}.eps",
        format="eps",
        bbox_inches=None,
        metadata={"Creator": "build_biological_cybernetics_figures.py"},
    )
    plt.close(fig)


def _render_figure1(rows: list[dict[str, Any]], output_dir: Path) -> None:
    width = FIGURE_WIDTH_MM / MM_PER_INCH
    fig, axes = plt.subplots(1, 2, figsize=(width, 84.0 / MM_PER_INCH))
    fig.subplots_adjust(left=0.13, right=0.985, bottom=0.26, top=0.93, wspace=0.24)
    family_order = (
        "localization_only",
        "threshold_level_definition",
        "predicate_or_feature",
    )
    for panel, (ax, scope) in enumerate(zip(axes, ("dense", "sampled"), strict=True)):
        selected = {row["contrast_family"]: row for row in rows if row["scope"] == scope}
        y_positions = list(range(len(family_order)))
        left = [0.0] * len(family_order)
        for category in CATEGORIES:
            values = [
                100.0 * float(selected[family][f"{category}_fraction"])
                for family in family_order
            ]
            style = CATEGORY_STYLE[category]
            ax.barh(
                y_positions,
                values,
                left=left,
                height=0.58,
                linewidth=0.6,
                **style,
            )
            for index, (start, width_value) in enumerate(zip(left, values, strict=True)):
                count = int(selected[family_order[index]][category])
                if width_value >= 8.0 and count:
                    color = (
                        WHITE
                        if category in {"timing_discordant", "event_set_discordant"}
                        else INK
                    )
                    ax.text(
                        start + width_value / 2,
                        index,
                        str(count),
                        ha="center",
                        va="center",
                        fontsize=8,
                        color=color,
                        fontweight="bold",
                    )
            left = [start + value for start, value in zip(left, values, strict=True)]
        for index, family in enumerate(family_order):
            ax.text(
                102.2,
                index,
                f"n={selected[family]['pair_rows']}",
                va="center",
                ha="left",
                fontsize=8,
            )
        ax.set_yticks(y_positions, [CONTRAST_LABELS[family] for family in family_order])
        if panel:
            ax.tick_params(axis="y", labelleft=False)
        ax.invert_yaxis()
        ax.set_xlim(0, 118)
        ax.set_xticks((0, 25, 50, 75, 100))
        ax.xaxis.set_major_formatter(ticker.PercentFormatter(xmax=100, decimals=0))
        ax.grid(axis="x", color=GRID, linewidth=0.6)
        ax.set_xlabel(f"{scope} finite-design row share")
        ax.spines["left"].set_visible(False)
        _style_axis(ax)
        _panel_label(ax, chr(ord("a") + panel))
    handles = [
        patches.Patch(label=category.replace("_", " "), **CATEGORY_STYLE[category])
        for category in CATEGORIES
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, 0.025),
        handlelength=1.9,
        columnspacing=1.4,
    )
    _save_vector_pair(fig, output_dir, "figure1_operating_map")


def _render_figure2(
    cutoff_rows: list[dict[str, Any]],
    survival_rows: list[dict[str, Any]],
    phase_rows: list[dict[str, Any]],
    output_dir: Path,
) -> None:
    width = FIGURE_WIDTH_MM / MM_PER_INCH
    fig, axes = plt.subplots(1, 2, figsize=(width, 92.0 / MM_PER_INCH))
    fig.subplots_adjust(left=0.105, right=0.98, bottom=0.18, top=0.92, wspace=0.31)

    ax = axes[0]
    series_style = {
        "dense": {"color": BLUE, "linestyle": "-", "marker": "o", "mfc": BLUE},
        "sampled": {
            "color": ORANGE,
            "linestyle": "--",
            "marker": "s",
            "mfc": WHITE,
        },
    }
    for cutoff in CUTOFFS:
        x_value = float(cutoff)
        ax.axvline(
            x_value,
            color=MID_GREY,
            linestyle=(0, (1.5, 2.0)),
            linewidth=0.65,
            zorder=0,
        )
    for scope in ("dense", "sampled"):
        curve = [row for row in survival_rows if row["scope"] == scope]
        curve.sort(key=lambda row: int(row["curve_index"]))
        denominator = int(curve[0]["timing_eligible_rows"])
        unique_curve: dict[Decimal, float] = {}
        for row in curve:
            value = Decimal(row["normalized_q95_value"])
            unique_curve[value] = float(
                row["finite_design_fraction_exceeding_at_value"]
            )
        x_curve = [0.0, *(float(value) for value in unique_curve), 0.185]
        y_curve = [1.0, *unique_curve.values(), 0.0]
        style = series_style[scope]
        ax.step(
            x_curve,
            y_curve,
            where="post",
            color=style["color"],
            linestyle=style["linestyle"],
            label=f"{scope} (n={denominator})",
        )
        selected = [row for row in cutoff_rows if row["scope"] == scope]
        selected.sort(key=lambda row: Decimal(row["normalized_q95_cutoff"]))
        for row in selected:
            x_value = float(row["normalized_q95_cutoff"])
            y_value = float(row["finite_design_fraction_exceeding"])
            ax.plot(
                [x_value],
                [y_value],
                color=style["color"],
                marker=style["marker"],
                markerfacecolor=style["mfc"],
                markeredgecolor=style["color"],
                markersize=4.5,
                linestyle="None",
            )
    cutoff_positions = (0.47, 0.60, 0.73, 0.85, 0.97)
    ax.text(0.34, 0.9, "cutoff", transform=ax.transAxes, ha="right", fontsize=8)
    for position, cutoff in zip(cutoff_positions, CUTOFFS, strict=True):
        ax.text(position, 0.9, cutoff, transform=ax.transAxes, ha="center", fontsize=8)
    for scope, y_position in (("dense", 0.84), ("sampled", 0.78)):
        style = series_style[scope]
        selected = [row for row in cutoff_rows if row["scope"] == scope]
        selected.sort(key=lambda row: Decimal(row["normalized_q95_cutoff"]))
        ax.text(
            0.34,
            y_position,
            scope,
            transform=ax.transAxes,
            ha="right",
            color=style["color"],
            fontsize=8,
        )
        for position, row in zip(cutoff_positions, selected, strict=True):
            ax.text(
                position,
                y_position,
                f"{int(row['rows_strictly_exceeding']):,}",
                transform=ax.transAxes,
                ha="center",
                color=style["color"],
                fontsize=8,
            )
    ax.set_xlim(0, 0.185)
    ax.set_xticks((0, 0.05, 0.10, 0.15))
    ax.set_ylim(0, 1.02)
    ax.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=1, decimals=0))
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_xlabel("normalized q95 / reference ISI")
    ax.set_ylabel("finite-design rows exceeding cutoff\n(% of timing-eligible rows)")
    ax.legend(loc="lower left", frameon=False, handlelength=2.4)
    _style_axis(ax)
    _panel_label(ax, "a")

    ax = axes[1]
    policy_style = {
        POLICY_ORDER[0]: {"color": INK, "linestyle": "--", "marker": "s", "mfc": WHITE},
        POLICY_ORDER[1]: {"color": BLUE, "linestyle": "-", "marker": "o", "mfc": BLUE},
        POLICY_ORDER[2]: {
            "color": ORANGE,
            "linestyle": ":",
            "marker": "^",
            "mfc": WHITE,
        },
    }
    for policy in POLICY_ORDER:
        selected = [row for row in phase_rows if row["policy_id"] == policy]
        selected.sort(key=lambda row: Decimal(row["grid_phase_fraction"]))
        x = [float(row["grid_phase_fraction"]) for row in selected]
        y = [int(row["event_set_discordant"]) for row in selected]
        style = policy_style[policy]
        ax.plot(
            x,
            y,
            color=style["color"],
            linestyle=style["linestyle"],
            marker=style["marker"],
            markerfacecolor=style["mfc"],
            markeredgecolor=style["color"],
            markersize=5,
        )
        ax.text(
            0.96,
            y[-1],
            f"{POLICY_LABELS[policy]}, {selected[0]['base_rows_changing_category']} changed",
            color=style["color"],
            fontsize=8,
            va="center",
            ha="left",
        )
    ax.set_xlim(-0.02, 1.58)
    ax.set_ylim(240, 360)
    phase_values = [index / 8 for index in range(8)]
    phase_labels = ("0", "1/8", "1/4", "3/8", "1/2", "5/8", "3/4", "7/8")
    ax.set_xticks(phase_values, phase_labels)
    ax.set_yticks((240, 260, 280, 300, 320, 340, 360))
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_xlabel("sampling-grid phase / interval")
    ax.set_ylabel("event-set-discordant rows\n(of 2,352; focused scale)")
    _style_axis(ax)
    _panel_label(ax, "b")
    _save_vector_pair(fig, output_dir, "figure2_cutoff_support")


def _render_figure3(
    selected_rows: list[dict[str, Any]],
    event_rows: list[dict[str, Any]],
    output_dir: Path,
) -> None:
    width = FIGURE_WIDTH_MM / MM_PER_INCH
    fig, axes = plt.subplots(1, 2, figsize=(width, 90.0 / MM_PER_INCH))
    fig.subplots_adjust(left=0.17, right=0.985, bottom=0.22, top=0.93, wspace=0.42)
    selected_by_id = {row["selection_id"]: row for row in selected_rows}
    selection_order = ("dense_max_q95", "sampled_max_unmatched")
    for panel, (ax, selection_id) in enumerate(
        zip(axes, selection_order, strict=True)
    ):
        rows = [row for row in event_rows if row["selection_id"] == selection_id]
        rows.sort(key=lambda row: CONVENTION_ORDER.index(row["convention_id"]))
        y_positions = list(range(len(rows)))[::-1]
        for y_value, row in zip(y_positions, rows, strict=True):
            ax.hlines(y_value, -0.12, 0.12, color=LIGHT_GREY, linewidth=0.7)
            role = row["pair_role"]
            present = row["event_present"] == "true"
            if role == "first":
                style = {
                    "marker": "o",
                    "color": BLUE,
                    "markerfacecolor": BLUE,
                    "markeredgecolor": BLUE,
                    "markersize": 5.5,
                }
            elif role == "second":
                style = {
                    "marker": "s",
                    "color": ORANGE,
                    "markerfacecolor": WHITE,
                    "markeredgecolor": ORANGE,
                    "markersize": 5.5,
                }
            else:
                style = {
                    "marker": "|",
                    "color": MID_GREY,
                    "markerfacecolor": MID_GREY,
                    "markeredgecolor": MID_GREY,
                    "markersize": 11,
                }
            if present:
                x_value = float(row["event_time_from_focal_isi"])
                ax.plot(x_value, y_value, linestyle="None", markeredgewidth=1.2, **style)
            elif role in {"first", "second"}:
                ax.plot(
                    0,
                    y_value,
                    linestyle="None",
                    marker="x",
                    color=style["color"],
                    markersize=6,
                    markeredgewidth=1.2,
                )
        ax.axvline(0, color=INK, linewidth=0.7, linestyle=":")
        ax.set_xlim(-0.12, 0.12)
        ax.set_xticks((-0.1, -0.05, 0, 0.05, 0.1))
        ax.set_yticks(y_positions, [row["display_convention"] for row in rows])
        ax.set_ylim(-0.65, len(rows) - 0.35)
        ax.set_xlabel("event time relative to focal / reference ISI")
        ax.grid(False)
        ax.spines["left"].set_visible(False)
        _style_axis(ax)
        _panel_label(ax, chr(ord("a") + panel))
        selected = selected_by_id[selection_id]
        metric = (
            f"q95 / ISI = {float(selected['q95_normalized_isi']):.4f}"
            if selection_id == "dense_max_q95"
            else f"unmatched fraction = {float(selected['unmatched_fraction']):.2f}"
        )
        ax.text(
            0.98,
            0.97,
            metric,
            transform=ax.transAxes,
            fontsize=8,
            ha="right",
            va="top",
        )
    legend_handles = [
        plt.Line2D([], [], marker="o", linestyle="None", color=BLUE, label="selected pair: first"),
        plt.Line2D(
            [],
            [],
            marker="s",
            linestyle="None",
            color=ORANGE,
            markerfacecolor=WHITE,
            label="selected pair: second",
        ),
        plt.Line2D([], [], marker="|", linestyle="None", color=MID_GREY, label="other convention"),
        plt.Line2D([], [], marker="x", linestyle="None", color=INK, label="no event in window"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, 0.025),
        columnspacing=1.2,
        handletextpad=0.4,
    )
    _save_vector_pair(fig, output_dir, "figure3_event_examples")


def _render_supplement1(rows: list[dict[str, str]], output_dir: Path) -> None:
    if len(rows) != 150:
        raise BiologicalCyberneticsFigureError(
            f"supplement S1 row denominator drifted: {len(rows)}"
        )
    row_by_key = {(row["cell_id"], row["stratum_id"]): row for row in rows}
    if len(row_by_key) != 150:
        raise BiologicalCyberneticsFigureError("supplement S1 has duplicate cells")

    width = FIGURE_WIDTH_MM / MM_PER_INCH
    fig, ax = plt.subplots(figsize=(width, 101.0 / MM_PER_INCH))
    fig.subplots_adjust(left=0.255, right=0.995, bottom=0.24, top=0.985)
    classification_letter = {
        "safe": "W",
        "timing_sensitive": "T",
        "unsafe": "E",
        "non_evaluable": "NE",
    }
    for y_index, cell_id in enumerate(CELL_ORDER):
        for x_index, stratum_id in enumerate(STRATUM_ORDER):
            row = row_by_key[(cell_id, stratum_id)]
            category = CLASSIFICATION_DISPLAY[row["classification"]]
            style = CATEGORY_STYLE[category]
            rectangle = patches.Rectangle(
                (x_index - 0.5, y_index - 0.5),
                1,
                1,
                linewidth=0.45,
                **style,
            )
            ax.add_patch(rectangle)
            text_color = (
                WHITE
                if category in {"timing_discordant", "event_set_discordant"}
                else INK
            )
            ax.text(
                x_index,
                y_index,
                classification_letter[row["classification"]],
                ha="center",
                va="center",
                fontsize=8,
                fontweight="bold",
                color=text_color,
            )
            masked_ne = (
                int(row["non_evaluable_pair_count"]) > 0
                and row["classification"] != "non_evaluable"
            )
            if masked_ne:
                ax.text(
                    x_index + 0.33,
                    y_index - 0.32,
                    "x",
                    ha="center",
                    va="center",
                    fontsize=8,
                    fontweight="bold",
                    color=INK,
                )
    ax.axhline(5.5, color=INK, linewidth=1.0)
    x_labels = (
        "dense",
        *(f"P\n{value}" for value in SAMPLE_INTERVAL_LABELS),
        *(f"AA\n{value}" for value in SAMPLE_INTERVAL_LABELS),
    )
    ax.set_xticks(range(len(STRATUM_ORDER)), x_labels)
    ax.set_yticks(range(len(CELL_ORDER)), [CELL_LABELS[cell] for cell in CELL_ORDER])
    ax.set_xlim(-0.5, len(STRATUM_ORDER) - 0.5)
    ax.set_ylim(len(CELL_ORDER) - 0.5, -0.5)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlabel("P: point sampled; AA: anti-aliased; output interval")
    handles = [
        patches.Patch(label=category.replace("_", " "), **CATEGORY_STYLE[category])
        for category in CATEGORIES
    ]
    handles.append(
        plt.Line2D(
            [],
            [],
            marker="x",
            linestyle="None",
            color=INK,
            label="contains masked non-evaluable pair",
        )
    )
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.58, 0.015),
        columnspacing=1.3,
        handletextpad=0.5,
    )
    _save_vector_pair(fig, output_dir, "figure_s1_worst_pair_envelope")


def _optional_float(value: str) -> float | None:
    return None if value == "" else float(value)


def _group_summary(values: list[float]) -> tuple[float, float, float]:
    if not values:
        raise BiologicalCyberneticsFigureError("cannot summarize an empty figure group")
    array = np.asarray(values, dtype=float)
    return (
        float(np.quantile(array, 0.5, method="linear")),
        float(np.quantile(array, 0.25, method="linear")),
        float(np.quantile(array, 0.75, method="linear")),
    )


def _render_supplement2(rows: list[dict[str, str]], output_dir: Path) -> None:
    if len(rows) != 150:
        raise BiologicalCyberneticsFigureError(
            f"supplement S2 row denominator drifted: {len(rows)}"
        )
    if {row["cell_id"] for row in rows} != set(CELL_ORDER):
        raise BiologicalCyberneticsFigureError("supplement S2 cell inventory drifted")
    width = FIGURE_WIDTH_MM / MM_PER_INCH
    fig, axes = plt.subplots(1, 2, figsize=(width, 92.0 / MM_PER_INCH))
    fig.subplots_adjust(left=0.1, right=0.985, bottom=0.24, top=0.94, wspace=0.29)
    metric_spec = (
        (
            "max_q95_normalized_isi",
            "maximum matched-event q95 / reference ISI",
            (0.0, 0.27),
        ),
        (
            "max_unmatched_fraction",
            "maximum unmatched-event fraction",
            (-0.02, 1.06),
        ),
    )
    mode_style = {
        "point": {
            "color": BLUE,
            "marker": "o",
            "linestyle": "-",
            "markerfacecolor": WHITE,
            "offset": -0.1,
        },
        "antialias": {
            "color": ORANGE,
            "marker": "^",
            "linestyle": "--",
            "markerfacecolor": ORANGE,
            "offset": 0.1,
        },
    }
    cell_jitter = {
        cell_id: float(value)
        for cell_id, value in zip(
            CELL_ORDER,
            np.linspace(-0.045, 0.045, len(CELL_ORDER)),
            strict=True,
        )
    }
    for panel, (ax, (metric, ylabel, ylim)) in enumerate(
        zip(axes, metric_spec, strict=True)
    ):
        dense_rows = [row for row in rows if row["stratum_type"] == "dense"]
        dense_values = [
            value
            for row in dense_rows
            if (value := _optional_float(row[metric])) is not None
        ]
        for row in dense_rows:
            value = _optional_float(row[metric])
            if value is not None:
                ax.plot(
                    cell_jitter[row["cell_id"]],
                    value,
                    marker="d",
                    linestyle="None",
                    color=MID_GREY,
                    markersize=3.6,
                )
        median, lower, upper = _group_summary(dense_values)
        ax.errorbar(
            0,
            median,
            yerr=[[median - lower], [upper - median]],
            color=INK,
            marker="d",
            markerfacecolor=INK,
            markersize=5,
            linewidth=1.1,
            capsize=2.5,
            zorder=5,
        )
        for mode, style in mode_style.items():
            medians = []
            lowers = []
            uppers = []
            x_values = []
            for interval_index, interval in enumerate(SAMPLE_INTERVAL_LABELS, start=1):
                group = [
                    row
                    for row in rows
                    if row["sample_mode"] == mode and row["stratum_id"] == f"{mode}:{interval}"
                ]
                if len(group) != 10:
                    raise BiologicalCyberneticsFigureError(
                        f"supplement S2 group drifted: {mode}:{interval}"
                    )
                values = []
                for row in group:
                    value = _optional_float(row[metric])
                    if value is not None:
                        values.append(value)
                        ax.plot(
                            interval_index + style["offset"] + cell_jitter[row["cell_id"]],
                            value,
                            marker=style["marker"],
                            linestyle="None",
                            color=style["color"],
                            markerfacecolor=WHITE,
                            markeredgewidth=0.7,
                            markersize=3.2,
                            zorder=2,
                        )
                group_median, group_lower, group_upper = _group_summary(values)
                x_values.append(interval_index + style["offset"])
                medians.append(group_median)
                lowers.append(group_lower)
                uppers.append(group_upper)
                if any(int(row["non_evaluable_pair_count"]) > 0 for row in group):
                    ax.plot(
                        interval_index + style["offset"],
                        ylim[1] - 0.025 * (ylim[1] - ylim[0]),
                        marker="x",
                        linestyle="None",
                        color=INK,
                        markersize=4,
                        markeredgewidth=0.8,
                    )
            yerr = [
                [
                    median_value - lower_value
                    for median_value, lower_value in zip(medians, lowers, strict=True)
                ],
                [
                    upper_value - median_value
                    for median_value, upper_value in zip(medians, uppers, strict=True)
                ],
            ]
            ax.errorbar(
                x_values,
                medians,
                yerr=yerr,
                color=style["color"],
                linestyle=style["linestyle"],
                marker=style["marker"],
                markerfacecolor=style["markerfacecolor"],
                markeredgecolor=style["color"],
                markersize=5,
                linewidth=1.25,
                capsize=2.5,
                zorder=4,
            )
        ax.set_xlim(-0.45, 7.45)
        ax.set_ylim(*ylim)
        ax.set_xticks(range(8), ("dense", *SAMPLE_INTERVAL_LABELS))
        ax.set_xlabel("output interval (dense is ungridded)")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", color=GRID, linewidth=0.6)
        _style_axis(ax)
        _panel_label(ax, chr(ord("a") + panel))
    legend_handles = [
        plt.Line2D([], [], marker="d", linestyle="None", color=INK, label="dense median + IQR"),
        plt.Line2D(
            [],
            [],
            marker="o",
            linestyle="-",
            color=BLUE,
            markerfacecolor=WHITE,
            label="point median + IQR",
        ),
        plt.Line2D(
            [],
            [],
            marker="^",
            linestyle="--",
            color=ORANGE,
            label="anti-aliased median + IQR",
        ),
        plt.Line2D(
            [], [], marker="x", linestyle="None", color=INK, label="contains non-evaluable pair"
        ),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, 0.035),
        columnspacing=1.2,
    )
    _save_vector_pair(fig, output_dir, "figure_s2_timing_sampling")


def _render_supplement3(
    prc_rows: list[dict[str, str]],
    synchrony_rows: list[dict[str, str]],
    output_dir: Path,
) -> None:
    if len(prc_rows) != 16 or len(synchrony_rows) != 3:
        raise BiologicalCyberneticsFigureError("supplement S3 control inventory drifted")
    width = FIGURE_WIDTH_MM / MM_PER_INCH
    fig, axes = plt.subplots(1, 2, figsize=(width, 92.0 / MM_PER_INCH))
    fig.subplots_adjust(left=0.1, right=0.985, bottom=0.29, top=0.94, wspace=0.3)

    ax = axes[0]
    phases = [float(row["phase"]) for row in prc_rows]
    peak = [float(row["peak_shift"]) for row in prc_rows]
    middle = [float(row["middle_threshold_shift"]) for row in prc_rows]
    ax.plot(
        phases,
        peak,
        color=BLUE,
        linestyle="-",
        marker="o",
        markerfacecolor=BLUE,
        markersize=4,
        label="voltage peak",
    )
    ax.plot(
        phases,
        middle,
        color=ORANGE,
        linestyle="--",
        marker="s",
        markerfacecolor=WHITE,
        markeredgecolor=ORANGE,
        markersize=4,
        label="middle threshold",
    )
    ax.axhline(0, color=INK, linewidth=0.7)
    ax.set_xlim(0, 1)
    ax.set_xticks((0, 0.25, 0.5, 0.75, 1.0))
    ax.set_ylim(-0.18, 0.59)
    ax.set_xlabel("unperturbed phase")
    ax.set_ylabel("exact event-time shift")
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.legend(loc="lower right", frameon=False)
    _style_axis(ax)
    _panel_label(ax, "a")

    ax = axes[1]
    x = np.arange(len(synchrony_rows), dtype=float)
    width_bar = 0.18
    bar_spec = (
        ("peak_condition_a", BLUE, "", "peak, condition A"),
        ("peak_condition_b", BLUE, "///", "peak, condition B"),
        ("mid_condition_a", ORANGE, "", "middle threshold, condition A"),
        ("mid_condition_b", ORANGE, "///", "middle threshold, condition B"),
    )
    for index, (field, color, hatch, label) in enumerate(bar_spec):
        values = [float(row[field]) for row in synchrony_rows]
        positions = x + (index - 1.5) * width_bar
        ax.bar(
            positions,
            values,
            width=width_bar,
            facecolor=WHITE if hatch else color,
            edgecolor=color,
            hatch=hatch,
            linewidth=0.8,
            label=label,
        )
        if field == "peak_condition_b":
            ax.plot(
                positions,
                values,
                marker="o",
                linestyle="None",
                markerfacecolor=WHITE,
                markeredgecolor=BLUE,
                markersize=4,
            )
    ax.set_xticks(x, [row["tau_label"].replace("_isi", "") for row in synchrony_rows])
    ax.set_xlabel("kernel scale / reference ISI")
    ax.set_ylabel("exact van Rossum distance")
    ax.set_ylim(0, 4.25)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    handles, labels = ax.get_legend_handles_labels()
    _style_axis(ax)
    _panel_label(ax, "b")
    fig.legend(
        handles=handles,
        labels=labels,
        loc="lower center",
        bbox_to_anchor=(0.75, 0.025),
        frameon=False,
        ncol=2,
        columnspacing=1.0,
    )
    _save_vector_pair(fig, output_dir, "figure_s3_constructed_controls")


def build_bundle(output_dir: Path) -> dict[str, Any]:
    output_dir = prepare_empty_output_directory(output_dir)
    _configure_matplotlib()
    pairwise = _canonical_pairwise_rows()
    figure1_rows, families = _contrast_family_sources(pairwise)
    figure2a_rows, figure2a_survival_rows = _exceedance_sources(pairwise)
    figure2b_rows = _phase_sources()
    figure3_selected, figure3_selectors = _selected_pair_rows(pairwise)
    figure3_events = _event_sources(figure3_selectors)
    selectors = _selectors_payload(families, figure3_selectors)
    supplement1_rows = _read_csv(SUPPLEMENT1_PATH)
    supplement2_rows = _read_csv(SUPPLEMENT2_PATH)
    supplement3_prc_rows = _read_csv(SUPPLEMENT3_PRC_PATH)
    supplement3_synchrony_rows = _read_csv(SUPPLEMENT3_SYNCHRONY_PATH)

    source_payloads = {
        "figure1_contrast_family_source.csv": _csv_bytes(
            figure1_rows, FIGURE1_COLUMNS
        ),
        "figure2a_exceedance_source.csv": _csv_bytes(
            figure2a_rows, FIGURE2A_COLUMNS
        ),
        "figure2a_survival_source.csv": _csv_bytes(
            figure2a_survival_rows, FIGURE2A_SURVIVAL_COLUMNS
        ),
        "figure2b_phase_source.csv": _csv_bytes(figure2b_rows, FIGURE2B_COLUMNS),
        "figure3_selected_rows.csv": _csv_bytes(
            figure3_selected, FIGURE3_SELECTED_COLUMNS
        ),
        "figure3_event_source.csv": _csv_bytes(figure3_events, FIGURE3_EVENT_COLUMNS),
        "figure_s1_worst_pair_envelope_source.csv": SUPPLEMENT1_PATH.read_bytes(),
        "figure_s2_timing_sampling_source.csv": SUPPLEMENT2_PATH.read_bytes(),
        "figure_s3_prc_source.csv": SUPPLEMENT3_PRC_PATH.read_bytes(),
        "figure_s3_synchrony_source.csv": SUPPLEMENT3_SYNCHRONY_PATH.read_bytes(),
        "selectors.json": _stable_json_bytes(selectors),
    }
    for name, payload in source_payloads.items():
        write_new_bytes(output_dir / name, payload)

    _render_figure1(figure1_rows, output_dir)
    _render_figure2(
        figure2a_rows,
        figure2a_survival_rows,
        figure2b_rows,
        output_dir,
    )
    _render_figure3(figure3_selected, figure3_events, output_dir)
    _render_supplement1(supplement1_rows, output_dir)
    _render_supplement2(supplement2_rows, output_dir)
    _render_supplement3(
        supplement3_prc_rows,
        supplement3_synchrony_rows,
        output_dir,
    )

    output_names = sorted(
        [
            *source_payloads,
            "figure1_operating_map.pdf",
            "figure1_operating_map.eps",
            "figure2_cutoff_support.pdf",
            "figure2_cutoff_support.eps",
            "figure3_event_examples.pdf",
            "figure3_event_examples.eps",
            "figure_s1_worst_pair_envelope.pdf",
            "figure_s1_worst_pair_envelope.eps",
            "figure_s2_timing_sampling.pdf",
            "figure_s2_timing_sampling.eps",
            "figure_s3_constructed_controls.pdf",
            "figure_s3_constructed_controls.eps",
        ]
    )
    manifest = {
        "schema_version": 1,
        "analysis_id": ANALYSIS_ID,
        "artifact_status": "BIOLOGICAL_CYBERNETICS_FIGURE_CANDIDATE",
        "generator": {
            "path": "scripts/build_biological_cybernetics_figures.py",
            "sha256": _sha256(Path(__file__)),
        },
        "input_run_id": RUN_ID,
        "input_checksums": {
            PAIRWISE_PATH.relative_to(ROOT).as_posix(): _sha256(PAIRWISE_PATH),
            PHASE_PATH.relative_to(ROOT).as_posix(): _sha256(PHASE_PATH),
            EVENT_SOURCE_PATH.relative_to(ROOT).as_posix(): _sha256(EVENT_SOURCE_PATH),
            SUPPLEMENT1_PATH.relative_to(ROOT).as_posix(): _sha256(SUPPLEMENT1_PATH),
            SUPPLEMENT2_PATH.relative_to(ROOT).as_posix(): _sha256(SUPPLEMENT2_PATH),
            SUPPLEMENT3_PRC_PATH.relative_to(ROOT).as_posix(): _sha256(
                SUPPLEMENT3_PRC_PATH
            ),
            SUPPLEMENT3_SYNCHRONY_PATH.relative_to(ROOT).as_posix(): _sha256(
                SUPPLEMENT3_SYNCHRONY_PATH
            ),
        },
        "output_checksums": {
            name: _sha256(output_dir / name) for name in output_names
        },
        "selectors": selectors,
        "figure_specification": {
            "width_mm": FIGURE_WIDTH_MM,
            "formats": ["PDF", "EPS"],
            "font_family": "Arial",
            "font_sizes_pt": {"minimum": 8, "maximum": 11},
            "pdf_fonttype": 42,
            "eps_fonttype": 42,
            "panel_labels": {
                "figure1": ["a", "b"],
                "figure2": ["a", "b"],
                "figure3": ["a", "b"],
                "figure_s1": [],
                "figure_s2": ["a", "b"],
                "figure_s3": ["a", "b"],
            },
            "interior_titles": False,
            "non_color_encodings": [
                "category hatches",
                "line styles",
                "marker shapes and fills",
                "direct policy labels",
            ],
        },
        "reproduction_commands": {
            "write": "uv run python scripts/build_biological_cybernetics_figures.py --write",
            "check": "uv run python scripts/build_biological_cybernetics_figures.py --check",
        },
    }
    write_new_bytes(output_dir / "manifest.json", _stable_json_bytes(manifest))
    return manifest


def check_bundle(output_dir: Path) -> dict[str, Any]:
    output_dir = output_dir.resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix="bc-figures-check-") as temporary:
        candidate_dir = Path(temporary) / "biological-cybernetics"
        candidate_manifest = build_bundle(candidate_dir)
        archived_names = sorted(path.name for path in output_dir.iterdir() if path.is_file())
        candidate_names = sorted(path.name for path in candidate_dir.iterdir() if path.is_file())
        if archived_names != candidate_names:
            raise BiologicalCyberneticsFigureError(
                f"archived output inventory drifted: {archived_names} != {candidate_names}"
            )
        for name in candidate_names:
            if (output_dir / name).read_bytes() != (candidate_dir / name).read_bytes():
                raise BiologicalCyberneticsFigureError(f"archived output differs: {name}")
        return candidate_manifest


def _validate_vector_files(output_dir: Path, manifest: dict[str, Any]) -> None:
    for name in manifest["output_checksums"]:
        path = output_dir / name
        if _sha256(path) != manifest["output_checksums"][name]:
            raise BiologicalCyberneticsFigureError(f"output checksum mismatch: {name}")
        if name.endswith(".pdf"):
            payload = path.read_bytes()
            if not payload.startswith(b"%PDF-") or b"/FontFile2" not in payload:
                raise BiologicalCyberneticsFigureError(f"PDF font embedding failed: {name}")
            if b"/Subtype /Image" in payload:
                raise BiologicalCyberneticsFigureError(f"PDF contains a raster image: {name}")
        if name.endswith(".eps"):
            payload = path.read_bytes()
            if b"/FontType 42 def" not in payload or b"Arial" not in payload:
                raise BiologicalCyberneticsFigureError(f"EPS Type 42 Arial failed: {name}")
            match = re.search(rb"%%BoundingBox: (\d+) (\d+) (\d+) (\d+)", payload)
            if match is None:
                raise BiologicalCyberneticsFigureError(f"EPS bounding box missing: {name}")
            width_points = int(match.group(3)) - int(match.group(1))
            if not 492 <= width_points <= 495:
                raise BiologicalCyberneticsFigureError(
                    f"EPS width is not 174 mm: {name} ({width_points} pt)"
                )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    if args.write == args.check:
        parser.error("choose exactly one of --write or --check")
    manifest = build_bundle(args.output_dir) if args.write else check_bundle(args.output_dir)
    _validate_vector_files(args.output_dir, manifest)
    print(json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False))


if __name__ == "__main__":
    main()
