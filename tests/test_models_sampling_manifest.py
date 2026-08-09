import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from spikebias.controls import analytic_controls
from spikebias.manifests import append_failure_record, checksum_file, write_immutable_json
from spikebias.models import (
    SolverSettings,
    simulate_hindmarsh_rose,
    simulate_hodgkin_huxley,
    simulate_izhikevich,
    simulate_morris_lecar,
)
from spikebias.runner import read_manifest, run_bounded
from spikebias.sampling import sample_trajectory
from spikebias.validation import assess_reference_refinement


@pytest.mark.parametrize(
    ("simulator", "kwargs", "duration", "settings"),
    [
        (
            simulate_hodgkin_huxley,
            {"input_current": 10.0},
            2.0,
            SolverSettings(0.02, max_step=0.02),
        ),
        (simulate_morris_lecar, {"input_current": 110.0}, 2.0, SolverSettings(0.02, max_step=0.02)),
        (
            simulate_hindmarsh_rose,
            {"input_current": 3.25},
            2.0,
            SolverSettings(0.02, max_step=0.02),
        ),
        (simulate_izhikevich, {"input_current": 10.0}, 5.0, SolverSettings(0.02, max_step=0.02)),
    ],
)
def test_model_implementations_produce_finite_uniform_trajectories(
    simulator, kwargs, duration, settings
) -> None:
    trajectory = simulator(duration=duration, settings=settings, **kwargs)
    assert len(trajectory.t) > 10
    assert np.all(np.isfinite(trajectory.v))
    assert np.allclose(np.diff(trajectory.t), settings.output_dt)
    assert len(trajectory.checksum) == 64


def test_izhikevich_reset_is_only_a_labelled_annotation() -> None:
    trajectory = simulate_izhikevich(
        input_current=10.0,
        duration=100.0,
        settings=SolverSettings(0.02, max_step=0.02),
    )
    assert trajectory.annotations["reset_annotation_only"] is True
    assert len(trajectory.annotations["reset_times"]) >= 1


def test_sampling_point_and_antialias_record_parent_and_guard() -> None:
    reference = analytic_controls()["transverse"].trajectory
    point = sample_trajectory(reference, 0.1, mode="point")
    antialias = sample_trajectory(reference, 0.1, mode="antialias")
    assert point.parent_checksum == reference.checksum
    assert point.guard_interval == 0
    assert antialias.guard_interval > 0
    assert antialias.trajectory.t[0] > reference.t[0]
    assert antialias.trajectory.annotations["sample_mode"] == "antialias"


def test_sampling_grid_phase_offsets_origin_without_mutating_reference() -> None:
    reference = analytic_controls()["transverse"].trajectory
    checksum_before = reference.checksum
    phase_zero = sample_trajectory(reference, 0.1, mode="point")
    shifted = sample_trajectory(
        reference,
        0.1,
        mode="point",
        grid_phase_fraction=0.375,
    )

    assert shifted.grid_phase_fraction == pytest.approx(0.375)
    assert shifted.trajectory.t[0] == pytest.approx(reference.t[0] + 0.0375)
    assert np.allclose(np.diff(shifted.trajectory.t), 0.1)
    assert shifted.trajectory.annotations["grid_phase_fraction"] == pytest.approx(0.375)
    assert shifted.trajectory.annotations["grid_origin_offset"] == pytest.approx(0.0375)
    assert "grid_phase_fraction" not in phase_zero.trajectory.annotations
    assert reference.checksum == checksum_before


@pytest.mark.parametrize("phase", [-0.01, 1.0, np.inf, np.nan])
def test_sampling_grid_phase_rejects_invalid_values(phase: float) -> None:
    reference = analytic_controls()["transverse"].trajectory
    with pytest.raises(ValueError, match="grid_phase_fraction"):
        sample_trajectory(reference, 0.1, grid_phase_fraction=phase)


def test_two_refinement_reference_acceptance_on_analytic_truth() -> None:
    base = analytic_controls(dt=0.02)["transverse"].trajectory
    refinement_one = analytic_controls(dt=0.01)["transverse"].trajectory
    refinement_two = analytic_controls(dt=0.005)["transverse"].trajectory
    assessment = assess_reference_refinement(
        base, refinement_one, refinement_two, primary_metric_scale=1.0
    )
    assert assessment.accepted
    assert assessment.fine_change < assessment.coarse_change
    assert assessment.fine_change < assessment.error_limit


def test_immutable_manifest_and_failure_record(tmp_path) -> None:
    destination = tmp_path / "artifact.json"
    digest = write_immutable_json(destination, {"b": 2, "a": 1})
    assert digest == checksum_file(destination)
    assert json.loads(destination.read_text()) == {"a": 1, "b": 2}
    with pytest.raises(FileExistsError):
        write_immutable_json(destination, {"a": 1})

    ledger = tmp_path / "failures.csv"
    record = {
        "attempt_id": "a1",
        "run_id": "r1",
        "stage": "pilot",
        "failure_class": "RESOURCE_STOP",
        "reason_code": "point_bound",
        "started_utc": "2026-01-01T00:00:00Z",
        "ended_utc": "2026-01-01T00:00:01Z",
        "retry_of": "",
        "resolution": "not_retried",
        "manifest_path": "manifest.json",
    }
    append_failure_record(ledger, record)
    append_failure_record(ledger, {**record, "attempt_id": "a2"})
    assert len(ledger.read_text().splitlines()) == 3


def test_bounded_runner_emits_sample_strata_and_manifest(tmp_path) -> None:
    repository = Path(__file__).parents[1]
    manifest_path = run_bounded(
        repository / "configs" / "pilot.yaml",
        output_root=tmp_path,
        max_cells=1,
    )
    manifest = read_manifest(manifest_path)
    assert manifest["status"] == "partial"
    assert manifest["failures"][0]["failure_class"] == "RESOURCE_STOP"
    artifact_path = next(
        manifest_path.parent / path
        for path in manifest["artifact_checksums"]
        if path.endswith("analytic__transverse.json")
    )
    result = json.loads(artifact_path.read_text())
    assert len(result["sampling_strata"]) == 14
    assert set(result["sampling_strata"]["point:0.01"]["conventions"]) == {
        "vth_low_root",
        "vth_mid_root",
        "vth_high_root",
        "vth_mid_grid",
        "vth_mid_linear",
        "vpeak_quadratic",
        "dvdt_peak_quadratic",
        "dvdt_threshold_linear",
    }


@pytest.mark.parametrize(
    "malicious_regime",
    [
        "../../../../escaped_by_regime",
        "../escaped_by_regime",
        "nested/escaped_by_regime",
        r"nested\escaped_by_regime",
        r"C:\escaped_by_regime",
        "stream:escaped_by_regime",
    ],
)
def test_runner_rejects_unsafe_cell_identifiers_before_writing(
    tmp_path, malicious_regime
) -> None:
    repository = Path(__file__).parents[1]
    config = yaml.safe_load((repository / "configs" / "pilot.yaml").read_text())
    config["models"] = {"synthetic_pair": [malicious_regime]}
    config_root = tmp_path / "config"
    config_root.mkdir()
    config_path = config_root / "pilot.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    (config_root / "models.yaml").write_text(
        (repository / "configs" / "models.yaml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    output_root = tmp_path / "output" / "raw"

    with pytest.raises(ValueError, match="ASCII identifier"):
        run_bounded(config_path, output_root=output_root)

    assert not output_root.exists()
    assert not list(tmp_path.rglob("escaped_by_regime.json"))


def test_runner_rejects_duplicate_cells_before_writing(tmp_path) -> None:
    repository = Path(__file__).parents[1]
    config = yaml.safe_load((repository / "configs" / "pilot.yaml").read_text())
    config["models"] = {"synthetic_pair": ["control", "control"]}
    config_root = tmp_path / "config"
    config_root.mkdir()
    config_path = config_root / "pilot.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    (config_root / "models.yaml").write_text(
        (repository / "configs" / "models.yaml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="duplicate configured cell"):
        run_bounded(config_path, output_root=tmp_path / "output")

    assert not (tmp_path / "output").exists()
