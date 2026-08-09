from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = (
    ROOT / "results" / "validation" / "reference-characterization-confirmatory"
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_reference_characterization_is_checksum_bound() -> None:
    manifest = json.loads((ARTIFACT_DIR / "manifest.json").read_text(encoding="utf-8"))
    table = ARTIFACT_DIR / "reference_characterization.csv"

    assert manifest["artifact_status"] == "POST_CONFIRMATORY_REPORTING_VALIDATION"
    assert manifest["deterministic"] is True
    assert manifest["invariants"]["all_rebuilt_trajectory_checksums_match"] is True
    assert manifest["invariants"]["canonical_trajectory_count"] == 6
    assert manifest["output_checksums"][table.name] == _sha256(table)


def test_reference_characterization_has_complete_physical_descriptors() -> None:
    with (ARTIFACT_DIR / "reference_characterization.csv").open(
        encoding="utf-8", newline=""
    ) as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == 6
    assert {row["cell_id"] for row in rows} == {
        "hindmarsh_rose:bursting",
        "hodgkin_huxley:near_threshold",
        "hodgkin_huxley:tonic",
        "izhikevich:regular_spiking",
        "morris_lecar:near_threshold",
        "morris_lecar:tonic",
    }
    for row in rows:
        assert int(row["reference_event_count"]) >= 2
        assert float(row["reference_isi_min"]) <= float(row["reference_isi_median"])
        assert float(row["reference_isi_median"]) <= float(row["reference_isi_max"])
        assert float(row["voltage_min"]) < float(row["voltage_max"])
        assert float(row["upstroke_peak_derivative_proxy"]) > 0
        assert len(row["trajectory_sha256"]) == 64
