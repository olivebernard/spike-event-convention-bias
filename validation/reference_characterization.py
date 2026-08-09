"""Rebuild and characterize the six frozen canonical reference trajectories.

This reporting audit is intentionally separate from the immutable confirmatory
analysis.  It validates the archived raw manifest and model-configuration
checksums, rebuilds each canonical level-0 trajectory, requires its checksum to
match the archived trajectory checksum, and writes a deterministic
reader-facing characterization table.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from spikebias.path_safety import (
    prepare_empty_output_directory,
    resolve_inside,
    write_new_bytes,
)
from spikebias.runner import _model_trajectory

ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "confirmatory-20260729T231645.375807Z"
DEFAULT_RAW_MANIFEST = ROOT / "results" / "raw" / RUN_ID / "manifest.json"
DEFAULT_MODELS_CONFIG = (
    ROOT / "configs" / "frozen" / "confirmatory-20260729" / "models.yaml"
)
DEFAULT_OUTPUT_DIR = (
    ROOT / "results" / "validation" / "reference-characterization-confirmatory"
)

CANONICAL_CELL_ORDER = (
    "hindmarsh_rose:bursting",
    "hodgkin_huxley:near_threshold",
    "hodgkin_huxley:tonic",
    "izhikevich:regular_spiking",
    "morris_lecar:near_threshold",
    "morris_lecar:tonic",
)

DISPLAY_LABELS = {
    "hindmarsh_rose:bursting": "Hindmarsh-Rose, I=3.25",
    "hodgkin_huxley:near_threshold": "Hodgkin-Huxley, I=6.5",
    "hodgkin_huxley:tonic": "Hodgkin-Huxley, I=10",
    "izhikevich:regular_spiking": "Izhikevich RS parameters, I=10",
    "morris_lecar:near_threshold": "Morris-Lecar, I=90",
    "morris_lecar:tonic": "Morris-Lecar, I=110",
}

TABLE_COLUMNS = (
    "run_id",
    "cell_id",
    "display_label",
    "model",
    "configured_regime_id",
    "input_current",
    "record_duration",
    "discard_duration",
    "analyzed_duration",
    "time_unit",
    "voltage_min",
    "voltage_max",
    "voltage_unit",
    "reference_event_count",
    "reference_isi_min",
    "reference_isi_median",
    "reference_isi_max",
    "derivative_threshold",
    "upstroke_peak_derivative_proxy",
    "derivative_unit",
    "trajectory_sha256",
)


class CharacterizationError(RuntimeError):
    """Raised when an input or rebuilt trajectory fails a release invariant."""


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
        raise CharacterizationError(f"{path} must contain a JSON object")
    return value


def _canonical_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        + "\n"
    ).encode("utf-8")


def _csv_value(value: Any) -> str:
    if isinstance(value, float):
        return format(value, ".17g")
    return str(value)


def _csv_bytes(rows: list[dict[str, Any]]) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(
        stream,
        fieldnames=TABLE_COLUMNS,
        extrasaction="raise",
        lineterminator="\n",
    )
    writer.writeheader()
    for row in rows:
        writer.writerow({column: _csv_value(row[column]) for column in TABLE_COLUMNS})
    return stream.getvalue().encode("utf-8")


def _validate_raw_manifest(
    raw_manifest_path: Path,
    models_config_path: Path,
) -> tuple[dict[str, Any], Path, str]:
    manifest = _read_json(raw_manifest_path)
    run_id = str(manifest.get("run_id", ""))
    if not run_id or manifest.get("status") != "complete":
        raise CharacterizationError("selected raw manifest is not a completed run")
    if _sha256_file(models_config_path) != manifest["input_checksums"]["models_config"]:
        raise CharacterizationError("models configuration checksum does not match the run")
    raw_dir = raw_manifest_path.parent
    checksums = manifest.get("artifact_checksums", {})
    for relative_path, expected in sorted(checksums.items()):
        path = resolve_inside(raw_dir, relative_path, "raw artifact path")
        if _sha256_file(path) != expected:
            raise CharacterizationError(
                f"raw artifact checksum mismatch: {relative_path}"
            )
    return manifest, raw_dir, run_id


def _cell_artifacts(
    manifest: dict[str, Any],
    raw_dir: Path,
) -> dict[str, dict[str, Any]]:
    paths = {
        str(entry["cell_id"]): resolve_inside(
            raw_dir, entry.get("artifact_path"), "cell artifact path"
        )
        for entry in manifest["cell_ledger"]
        if entry.get("status") == "complete"
    }
    missing = set(CANONICAL_CELL_ORDER) - set(paths)
    if missing:
        raise CharacterizationError(f"canonical artifacts are missing: {sorted(missing)}")
    return {cell_id: _read_json(paths[cell_id]) for cell_id in CANONICAL_CELL_ORDER}


def build_rows(
    raw_manifest_path: Path,
    models_config_path: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Return deterministic trajectory-characterization rows and provenance."""

    manifest, raw_dir, run_id = _validate_raw_manifest(
        raw_manifest_path, models_config_path
    )
    model_spec = yaml.safe_load(models_config_path.read_text(encoding="utf-8"))
    if not isinstance(model_spec, dict):
        raise CharacterizationError("models configuration must be a mapping")
    artifacts = _cell_artifacts(manifest, raw_dir)

    rows: list[dict[str, Any]] = []
    for cell_id in CANONICAL_CELL_ORDER:
        model, regime = cell_id.split(":", maxsplit=1)
        cell = artifacts[cell_id]
        regime_spec = dict(model_spec[model]["regimes"][regime])
        trajectory = _model_trajectory(model, regime, model_spec, refinement_level=0)
        expected_checksum = str(cell["trajectory_checksum"])
        if trajectory.checksum != expected_checksum:
            raise CharacterizationError(
                f"{cell_id} rebuilt checksum drift: "
                f"{trajectory.checksum} != {expected_checksum}"
            )

        reference_events = np.asarray(
            [
                float(event["time"])
                for event in cell["conventions"]["vth_mid_root"]["events"]
            ],
            dtype=float,
        )
        if len(reference_events) < 2 or np.any(np.diff(reference_events) <= 0):
            raise CharacterizationError(f"{cell_id} reference events are not usable")
        isi = np.diff(reference_events)
        reference_median_isi = float(cell["reference_median_isi"])
        if not np.isclose(
            np.median(isi),
            reference_median_isi,
            rtol=0.0,
            atol=1e-12,
        ):
            raise CharacterizationError(f"{cell_id} reference median ISI drift")

        duration = float(regime_spec["duration"])
        discard = float(regime_spec["discard"])
        derivative_threshold = float(cell["derivative_threshold"])
        time_unit = str(trajectory.time_unit)
        voltage_unit = str(trajectory.voltage_unit)
        derivative_unit = f"{voltage_unit}/{time_unit}"
        rows.append(
            {
                "run_id": run_id,
                "cell_id": cell_id,
                "display_label": DISPLAY_LABELS[cell_id],
                "model": model,
                "configured_regime_id": regime,
                "input_current": float(regime_spec["input_current"]),
                "record_duration": duration,
                "discard_duration": discard,
                "analyzed_duration": duration - discard,
                "time_unit": time_unit,
                "voltage_min": float(np.min(trajectory.v)),
                "voltage_max": float(np.max(trajectory.v)),
                "voltage_unit": voltage_unit,
                "reference_event_count": len(reference_events),
                "reference_isi_min": float(np.min(isi)),
                "reference_isi_median": reference_median_isi,
                "reference_isi_max": float(np.max(isi)),
                "derivative_threshold": derivative_threshold,
                "upstroke_peak_derivative_proxy": 5.0 * derivative_threshold,
                "derivative_unit": derivative_unit,
                "trajectory_sha256": expected_checksum,
            }
        )

    provenance = {
        "input_run_id": run_id,
        "raw_manifest_sha256": _sha256_file(raw_manifest_path),
        "models_config_sha256": _sha256_file(models_config_path),
        "source_code_commit": manifest["code_commit"],
        "trajectory_count": len(rows),
    }
    return rows, provenance


def _output_payloads(
    raw_manifest_path: Path,
    models_config_path: Path,
) -> dict[str, bytes]:
    rows, provenance = build_rows(raw_manifest_path, models_config_path)
    table_payload = _csv_bytes(rows)
    generator_path = Path(__file__).resolve()
    manifest = {
        "schema_version": 1,
        "artifact_status": "POST_CONFIRMATORY_REPORTING_VALIDATION",
        "deterministic": True,
        **provenance,
        "generator": {
            "path": "validation/reference_characterization.py",
            "sha256": _sha256_file(generator_path),
        },
        "output_checksums": {
            "reference_characterization.csv": _sha256_bytes(table_payload),
        },
        "invariants": {
            "canonical_trajectory_count": 6,
            "all_rebuilt_trajectory_checksums_match": True,
            "reference_convention": "vth_mid_root",
            "upstroke_peak_derivative_proxy": "5 * frozen_derivative_threshold",
        },
    }
    return {
        "reference_characterization.csv": table_payload,
        "manifest.json": _canonical_json_bytes(manifest),
    }


def _write_payloads(output_dir: Path, payloads: dict[str, bytes]) -> None:
    output_dir = prepare_empty_output_directory(output_dir)
    for name, payload in payloads.items():
        write_new_bytes(output_dir / name, payload)


def _check_payloads(output_dir: Path, payloads: dict[str, bytes]) -> None:
    for name, expected in payloads.items():
        path = output_dir / name
        if not path.is_file():
            raise CharacterizationError(f"missing generated output: {path}")
        observed = path.read_bytes()
        if observed != expected:
            raise CharacterizationError(f"generated output is not byte-identical: {path}")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Rebuild and characterize frozen canonical reference trajectories."
    )
    parser.add_argument("--repository-root", type=Path, default=ROOT)
    parser.add_argument("--raw-manifest", type=Path)
    parser.add_argument("--models-config", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--check", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    repository_root = args.repository_root.resolve()
    raw_manifest = (
        args.raw_manifest.resolve()
        if args.raw_manifest
        else repository_root
        / "results"
        / "raw"
        / RUN_ID
        / "manifest.json"
    )
    models_config = (
        args.models_config.resolve()
        if args.models_config
        else repository_root
        / "configs"
        / "frozen"
        / "confirmatory-20260729"
        / "models.yaml"
    )
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir
        else repository_root
        / "results"
        / "validation"
        / "reference-characterization-confirmatory"
    )
    try:
        payloads = _output_payloads(raw_manifest, models_config)
        if args.check:
            _check_payloads(output_dir, payloads)
            print("Reference characterization check: PASS (all outputs byte-identical)")
        else:
            _write_payloads(output_dir, payloads)
            print(output_dir / "manifest.json")
    except (CharacterizationError, KeyError, OSError, ValueError) as error:
        print(
            f"reference_characterization: {type(error).__name__}: {error}",
            file=__import__("sys").stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
