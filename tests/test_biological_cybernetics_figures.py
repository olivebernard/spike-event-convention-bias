from __future__ import annotations

import csv
import hashlib
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest
from matplotlib import font_manager

REPOSITORY = Path(__file__).resolve().parents[1]
SCRIPT = REPOSITORY / "scripts" / "build_biological_cybernetics_figures.py"
OUTPUT = (
    REPOSITORY
    / "manuscript"
    / "springer"
    / "generated"
    / "biological-cybernetics"
)


def _arial_available() -> bool:
    try:
        font_manager.findfont("Arial", fallback_to_default=False)
    except ValueError:
        return False
    return True


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _csv(name: str) -> list[dict[str, str]]:
    with (OUTPUT / name).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_exact_selectors_and_selected_row_keys() -> None:
    selectors = json.loads((OUTPUT / "selectors.json").read_text(encoding="utf-8"))
    figure3 = selectors["figure3"]
    assert figure3["dense_max_q95"] == {
        "rule": (
            "filter canonical dense rows with nonempty q95_normalized_isi; "
            "maximize exact stored decimal q95_normalized_isi; break ties "
            "lexicographically by (cell_id, stratum_id, pair_id)"
        ),
        "selected_row_key": {
            "run_id": "confirmatory-20260729T231645.375807Z",
            "cell_id": "morris_lecar:near_threshold",
            "stratum_id": "dense_reference",
            "pair_id": "vth_low_root__vs__vpeak_quadratic",
        },
        "selected_value": "0.17857343872022566",
        "tie_count_at_extreme": 1,
    }
    assert figure3["sampled_max_unmatched"] == {
        "rule": (
            "filter canonical sampled source-classification unsafe rows; "
            "maximize exact stored decimal unmatched_fraction; break ties "
            "lexicographically by (cell_id, stratum_id, pair_id)"
        ),
        "selected_row_key": {
            "run_id": "confirmatory-20260729T231645.375807Z",
            "cell_id": "hindmarsh_rose:bursting",
            "stratum_id": "antialias:1",
            "pair_id": "vth_high_root__vs__dvdt_peak_quadratic",
        },
        "selected_value": "1",
        "tie_count_at_extreme": 134,
    }


def test_source_tables_reconcile_finite_design_counts() -> None:
    figure1 = _csv("figure1_contrast_family_source.csv")
    assert len(figure1) == 6
    assert {
        (row["scope"], row["contrast_family"]): (
            int(row["within_tolerance"]),
            int(row["timing_discordant"]),
            int(row["event_set_discordant"]),
            int(row["non_evaluable"]),
        )
        for row in figure1
    } == {
        ("dense", "localization_only"): (18, 0, 0, 0),
        ("dense", "threshold_level_definition"): (2, 16, 0, 0),
        ("dense", "predicate_or_feature"): (24, 108, 0, 0),
        ("sampled", "localization_only"): (177, 57, 0, 18),
        ("sampled", "threshold_level_definition"): (11, 183, 48, 10),
        ("sampled", "predicate_or_feature"): (177, 1345, 260, 66),
    }

    figure2a = _csv("figure2a_exceedance_source.csv")
    assert [
        int(row["rows_strictly_exceeding"])
        for row in figure2a
        if row["scope"] == "dense"
    ] == [124, 101, 68, 32, 9]
    assert [
        int(row["rows_strictly_exceeding"])
        for row in figure2a
        if row["scope"] == "sampled"
    ] == [1585, 1366, 1000, 456, 120]
    assert {
        int(row["timing_eligible_rows"])
        for row in figure2a
        if row["scope"] == "dense"
    } == {168}
    assert {
        int(row["timing_eligible_rows"])
        for row in figure2a
        if row["scope"] == "sampled"
    } == {1950}

    survival = _csv("figure2a_survival_source.csv")
    assert Counter(row["scope"] for row in survival) == {"dense": 168, "sampled": 1950}
    for scope, expected_counts in {
        "dense": [124, 101, 68, 32, 9],
        "sampled": [1585, 1366, 1000, 456, 120],
    }.items():
        selected = [row for row in survival if row["scope"] == scope]
        assert [int(row["curve_index"]) for row in selected] == list(
            range(1, len(selected) + 1)
        )
        values = [float(row["normalized_q95_value"]) for row in selected]
        assert values == sorted(values)
        cutoffs = (0.005, 0.01, 0.02, 0.05, 0.10)
        assert [
            sum(candidate > cutoff for candidate in values) for cutoff in cutoffs
        ] == expected_counts
        assert [int(row["rows_strictly_exceeding_at_value"]) for row in selected] == [
            sum(candidate > value for candidate in values) for value in values
        ]

    figure2b = _csv("figure2b_phase_source.csv")
    by_policy = {}
    for policy in ("guarded", "native", "crop-first"):
        selected = [row for row in figure2b if row["display_policy"] == policy]
        by_policy[policy] = [int(row["event_set_discordant"]) for row in selected]
    assert by_policy == {
        "guarded": [277, 284, 277, 265, 265, 272, 265, 262],
        "native": [308, 342, 330, 308, 308, 315, 311, 299],
        "crop-first": [345, 352, 344, 336, 333, 340, 333, 333],
    }
    assert {
        row["display_policy"]: int(row["base_rows_changing_category"])
        for row in figure2b
    } == {"guarded": 38, "native": 84, "crop-first": 53}


def test_vector_format_font_dimensions_and_hashes() -> None:
    manifest = json.loads((OUTPUT / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["figure_specification"] == {
        "eps_fonttype": 42,
        "font_family": "Arial",
        "font_sizes_pt": {"maximum": 11, "minimum": 8},
        "formats": ["PDF", "EPS"],
        "interior_titles": False,
        "non_color_encodings": [
            "category hatches",
            "line styles",
            "marker shapes and fills",
            "direct policy labels",
        ],
        "panel_labels": {
            "figure1": ["a", "b"],
            "figure2": ["a", "b"],
            "figure3": ["a", "b"],
            "figure_s1": [],
            "figure_s2": ["a", "b"],
            "figure_s3": ["a", "b"],
        },
        "pdf_fonttype": 42,
        "width_mm": 174.0,
    }
    assert ".set_title" not in SCRIPT.read_text(encoding="utf-8")
    assert "probab" not in SCRIPT.read_text(encoding="utf-8").lower()
    for name, expected in manifest["output_checksums"].items():
        assert _sha256(OUTPUT / name) == expected
    for eps_path in sorted(OUTPUT.glob("*.eps")):
        payload = eps_path.read_bytes()
        assert b"/FontType 42 def" in payload
        assert b"Arial" in payload
        match = re.search(rb"%%BoundingBox: (\d+) (\d+) (\d+) (\d+)", payload)
        assert match is not None
        assert 492 <= int(match.group(3)) - int(match.group(1)) <= 495
    for pdf_path in sorted(OUTPUT.glob("*.pdf")):
        payload = pdf_path.read_bytes()
        assert payload.startswith(b"%PDF-")
        assert b"/FontFile2" in payload
        assert b"/Subtype /Image" not in payload
    assert {path.name for path in OUTPUT.glob("*.pdf")} == {
        "figure1_operating_map.pdf",
        "figure2_cutoff_support.pdf",
        "figure3_event_examples.pdf",
        "figure_s1_worst_pair_envelope.pdf",
        "figure_s2_timing_sampling.pdf",
        "figure_s3_constructed_controls.pdf",
    }


def test_online_resource_sources_are_locked_and_complete() -> None:
    selectors = json.loads((OUTPUT / "selectors.json").read_text(encoding="utf-8"))
    assert selectors["online_resources"]["figure_s1"]["scope"] == (
        "locked 10-cell by 15-stratum worst-pair envelope"
    )
    assert selectors["online_resources"]["figure_s2"]["summary_rule"] == (
        "raw cell values with group median and IQR"
    )
    assert len(selectors["online_resources"]["figure_s3"]["sources"]) == 2
    figure_s1 = _csv("figure_s1_worst_pair_envelope_source.csv")
    figure_s2 = _csv("figure_s2_timing_sampling_source.csv")
    figure_s3_prc = _csv("figure_s3_prc_source.csv")
    figure_s3_synchrony = _csv("figure_s3_synchrony_source.csv")
    assert len(figure_s1) == 150
    assert len(figure_s2) == 150
    assert len(figure_s3_prc) == 16
    assert len(figure_s3_synchrony) == 3
    assert Counter(row["classification"] for row in figure_s1) == {
        "timing_sensitive": 95,
        "unsafe": 50,
        "non_evaluable": 5,
    }
    assert sum(
        int(row["non_evaluable_pair_count"]) > 0
        and row["classification"] != "non_evaluable"
        for row in figure_s1
    ) == 20
    assert all(row["ranking_reversal"] == "True" for row in figure_s3_synchrony)


def test_selected_event_source_marks_missing_selected_member() -> None:
    events = _csv("figure3_event_source.csv")
    assert len(events) == 16
    assert Counter(row["selection_id"] for row in events) == {
        "dense_max_q95": 8,
        "sampled_max_unmatched": 8,
    }
    missing_selected = [
        row
        for row in events
        if row["pair_role"] in {"first", "second"} and row["event_present"] == "false"
    ]
    missing_keys = [
        (row["selection_id"], row["convention_id"], row["pair_role"])
        for row in missing_selected
    ]
    assert missing_keys == [("sampled_max_unmatched", "vth_high_root", "first")]


@pytest.mark.skipif(not _arial_available(), reason="Arial is required for production rendering")
def test_bundle_regenerates_byte_identically() -> None:
    subprocess.run(
        [sys.executable, str(SCRIPT), "--check"],
        cwd=REPOSITORY,
        check=True,
        capture_output=True,
        text=True,
    )
