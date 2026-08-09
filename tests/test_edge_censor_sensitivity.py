from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPOSITORY = Path(__file__).resolve().parents[1]
RUN_ID = "confirmatory-20260729T231645.375807Z"
SCRIPT = REPOSITORY / "validation" / "edge_censor_sensitivity.py"
RAW_MANIFEST = REPOSITORY / "results" / "raw" / RUN_ID / "manifest.json"
DERIVED_DIR = REPOSITORY / "results" / "derived" / RUN_ID
ANALYSIS_MANIFEST = DERIVED_DIR / "analysis_manifest.json"
ARCHIVED_OUTPUT = REPOSITORY / "results" / "exploratory" / "edge-censor-confirmatory"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.skipif(
    not RAW_MANIFEST.is_file(),
    reason="requires the optional archived raw release payload",
)
def test_explicit_input_paths_reproduce_archived_scientific_outputs(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "explicit output"
    subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--write",
            "--raw-manifest",
            str(RAW_MANIFEST),
            "--analysis-manifest",
            str(ANALYSIS_MANIFEST),
            "--output-dir",
            str(output_dir),
        ],
        cwd=REPOSITORY,
        check=True,
        capture_output=True,
        text=True,
    )

    for filename in ("edge_censor_pairwise.csv", "summary.json"):
        assert (output_dir / filename).read_bytes() == (ARCHIVED_OUTPUT / filename).read_bytes()

    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["input_run_id"] == RUN_ID
    assert manifest["generator"]["sha256"] == _sha256(SCRIPT)
    for filename, expected in manifest["output_checksums"].items():
        assert _sha256(output_dir / filename) == expected
    for command in manifest["reproduction_commands"].values():
        assert "--raw-manifest" in command
        assert "--analysis-manifest" in command
        assert "--derived-dir" in command
        assert "--output-dir" in command

    subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--check",
            "--raw-manifest",
            str(RAW_MANIFEST),
            "--derived-dir",
            str(DERIVED_DIR),
            "--output-dir",
            str(output_dir),
        ],
        cwd=REPOSITORY,
        check=True,
        capture_output=True,
        text=True,
    )
