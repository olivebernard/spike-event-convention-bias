"""Contract checks for the post-confirmatory extended reporting profile."""

from __future__ import annotations

import json
from pathlib import Path

from spikebias.manifests import checksum_file

REPOSITORY = Path(__file__).parents[1]
CONFIGS = REPOSITORY / "configs"
FROZEN_CORE_SHA256 = "4991eaf6dd4228774c7fdc4b87acd4971435bdfbb9b9946ed444f6dcede19e0c"
TOP_LEVEL_FIELDS = {
    "event_definition",
    "threshold_and_direction",
    "localization",
    "output_grid",
    "merge_rule",
    "burst_rule",
    "timestamp_convention",
    "uncertainty_or_tolerance",
}


def test_frozen_confirmatory_metadata_schema_is_unchanged() -> None:
    """The extended recommendation must not mutate confirmatory provenance."""

    assert checksum_file(CONFIGS / "event_metadata.schema.json") == FROZEN_CORE_SHA256


def test_extended_profile_requires_the_missing_operational_details() -> None:
    """The recommendation closes filter, edge, grid, and merge-boundary gaps."""

    schema = json.loads((CONFIGS / "reporting_profile.schema.json").read_text())
    example = json.loads((CONFIGS / "reporting_profile.example.json").read_text())
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == TOP_LEVEL_FIELDS
    assert set(example) == TOP_LEVEL_FIELDS

    output_required = set(schema["properties"]["output_grid"]["required"])
    assert {
        "interval",
        "grid_origin",
        "grid_alignment",
        "preprocessing",
        "analysis_window",
    } <= output_required
    preprocessing_required = set(
        schema["properties"]["output_grid"]["properties"]["preprocessing"]["required"]
    )
    assert {
        "filter_family",
        "filter_order",
        "cutoff",
        "phase_behavior",
        "settling_guard",
        "edge_extension",
    } <= preprocessing_required
    assert "boundary_behavior" in schema["properties"]["localization"]["required"]
    assert "boundary_behavior" in schema["properties"]["merge_rule"]["required"]
    assert "boundary_behavior" in schema["properties"]["burst_rule"]["required"]
    burst_parameters = schema["properties"]["burst_rule"]["properties"]["parameters"]
    assert set(burst_parameters["required"]) == {
        "cutoff_fraction_of_reference_median_isi",
        "minimum_spikes",
    }

    output = example["output_grid"]
    assert output["preprocessing"]["filter_order"] == 6
    assert output["preprocessing"]["cutoff"]["reference"] == "target-grid Nyquist frequency"
    assert "SciPy 1.18.0" in output["preprocessing"]["implementation"]
    assert "odd-symmetric extension" in output["preprocessing"]["edge_extension"]
    assert output["analysis_window"]["start"] < output["analysis_window"]["stop"]
    assert "greater than or equal to start" in output["analysis_window"]["boundary_behavior"]
    assert "ee2f2ba712e105ba6c624398d79d9c10157a5d53" in example["localization"][
        "implementation"
    ]
    assert example["merge_rule"]["boundary_behavior"]
