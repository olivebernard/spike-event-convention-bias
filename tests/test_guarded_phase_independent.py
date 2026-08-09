from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from spikebias.events import CONVENTION_IDS, DetectedEvent, DetectionResult
from spikebias.sampling import SampledTrace
from spikebias.trajectory import Trajectory
from validation import guarded_phase_independent as guarded


def _sampled(*, stop: float = 20.0, phase: float = 0.0) -> SampledTrace:
    times = np.arange(0.0, stop + 1.0, 1.0)
    trajectory = Trajectory(
        t=times,
        v=np.zeros_like(times),
        model="synthetic",
        regime="guard-contract",
    )
    return SampledTrace(
        trajectory=trajectory,
        mode="point",
        target_dt=1.0,
        guard_interval=0.0,
        parent_checksum="synthetic",
        grid_phase_fraction=phase,
    )


def _event(time: float, convention: str = "vth_low_root") -> DetectedEvent:
    return DetectedEvent(
        time=time,
        convention_id=convention,
        sample_index=int(time),
    )


def test_pa002_maximum_reference_isi_requires_valid_merged_anchors() -> None:
    assert guarded._maximum_anchor_isi(np.asarray([1.0, 3.0, 7.5])) == 4.5

    for invalid in (
        np.asarray([1.0]),
        np.asarray([1.0, 1.0]),
        np.asarray([1.0, np.nan]),
        np.asarray([2.0, 1.0]),
    ):
        with pytest.raises(guarded.GuardedPhaseError):
            guarded._maximum_anchor_isi(invalid)


def test_guard_is_maximum_operand_and_requires_all_eight_phases() -> None:
    phases = tuple(_sampled(phase=phase) for phase in guarded.PHASE_FRACTIONS)
    assert tuple(index / 8.0 for index in range(8)) == guarded.PHASE_FRACTIONS

    common_start, common_stop, start, stop, guard = guarded._guarded_interval(
        phases,
        interval=1.0,
        merge_window=3.0,
        maximum_reference_isi=4.0,
    )
    assert (common_start, common_stop, start, stop, guard) == (0.0, 20.0, 4.0, 16.0, 4.0)

    with pytest.raises(guarded.GuardedPhaseError, match="exactly eight"):
        guarded._guarded_interval(
            phases[:-1],
            interval=1.0,
            merge_window=3.0,
            maximum_reference_isi=4.0,
        )


def test_guarded_interval_accepts_exactly_one_maximum_isi_and_rejects_shorter() -> None:
    exactly = tuple(
        _sampled(stop=12.0, phase=phase) for phase in guarded.PHASE_FRACTIONS
    )
    assert guarded._guarded_interval(
        exactly,
        interval=1.0,
        merge_window=2.0,
        maximum_reference_isi=4.0,
    )[2:4] == (4.0, 8.0)

    too_short = tuple(
        _sampled(stop=11.0, phase=phase) for phase in guarded.PHASE_FRACTIONS
    )
    with pytest.raises(guarded.GuardedPhaseError, match="shorter"):
        guarded._guarded_interval(
            too_short,
            interval=1.0,
            merge_window=2.0,
            maximum_reference_isi=4.0,
        )


def test_full_detection_is_filtered_with_left_closed_right_open_evaluation() -> None:
    events = tuple(_event(time) for time in (3.999, 4.0, 5.0, 8.0, 8.001))
    retained = guarded._retain_half_open(events, 4.0, 8.0)
    assert [event.time for event in retained] == [4.0, 5.0]


def test_event_and_pair_records_carry_exact_guard_context_and_checksums() -> None:
    sampled = _sampled(phase=0.25)
    context = guarded._phase_context(
        sampled,
        evaluation_start=4.0,
        evaluation_stop=16.0,
        detector_context_guard=4.0,
        merge_window=2.0,
    )
    assert set(guarded.PHASE_REQUIRED_FIELDS) <= context.keys()
    assert context["grid_origin_offset"] == 0.25

    by_convention = {}
    for offset, convention in enumerate(CONVENTION_IDS):
        events = (_event(5.0 + offset * 0.001, convention),)
        detection = DetectionResult(convention_id=convention, events=events)
        by_convention[convention] = guarded._event_record(
            cell_id="morris_lecar:tonic",
            mode="point",
            interval=1.0,
            convention=convention,
            phase_context=context,
            full_detection=detection,
            retained_events=events,
            maximum_reference_isi=4.0,
        )

    left, right = CONVENTION_IDS[:2]
    pair = guarded._with_checksum(
        {
            **guarded._pair_core(
                cell_id="morris_lecar:tonic",
                mode="point",
                interval=1.0,
                left=left,
                right=right,
                phase_context=context,
                left_record=by_convention[left],
                right_record=by_convention[right],
                reference_median_isi=4.0,
                maximum_reference_isi=4.0,
            ),
            "base_row_changes_across_phases": False,
        },
        "pair_row_sha256",
    )
    records = list(by_convention.values())
    guarded._validate_record_contract(records, [pair])

    damaged = {**pair, "left_count": 2}
    with pytest.raises(guarded.GuardedPhaseError, match="pair-row checksum"):
        guarded._validate_record_contract(records, [damaged])


def test_outputs_are_exclusive_and_reproducibly_checkable(tmp_path: Path) -> None:
    event_records: list[dict[str, object]] = []
    pair_rows: list[dict[str, object]] = []
    summary = {
        "input_run_id": guarded.RUN_ID,
        "bundle_checksums": {
            "event_sets_sha256": guarded._sha256_bytes(b""),
            "pair_rows_sha256": guarded._sha256_bytes(b""),
        },
        "summary_content_sha256": "synthetic-summary",
    }
    inputs = {"immutable/input": "synthetic-checksum"}
    output = tmp_path / "guarded"

    manifest_path = guarded.write_outputs(
        output, event_records, pair_rows, summary, inputs
    )
    guarded.check_outputs(output, event_records, pair_rows, summary, inputs)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["record_checksums"] == summary["bundle_checksums"]

    with pytest.raises(guarded.GuardedPhaseError, match="not empty"):
        guarded.write_outputs(output, event_records, pair_rows, summary, inputs)

    (output / "summary.json").write_text("{}\n", encoding="utf-8")
    with pytest.raises(guarded.GuardedPhaseError, match="output differs"):
        guarded.check_outputs(output, event_records, pair_rows, summary, inputs)
