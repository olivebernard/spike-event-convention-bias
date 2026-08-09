"""Frozen order-preserving dynamic-programming event matcher."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .trajectory import FloatArray


@dataclass(frozen=True)
class MatchLedgerRow:
    left_index: int | None
    right_index: int | None
    left_time: float | None
    right_time: float | None
    cost: float
    status: str
    reason: str


@dataclass(frozen=True)
class MatchResult:
    ledger: tuple[MatchLedgerRow, ...]
    total_cost: float
    median_isi: float
    cost_scale_fraction: float

    @property
    def matched(self) -> tuple[MatchLedgerRow, ...]:
        return tuple(row for row in self.ledger if row.status == "matched")

    @property
    def unmatched_fraction(self) -> float:
        denominator = max(
            sum(row.left_index is not None for row in self.ledger)
            + sum(row.right_index is not None for row in self.ledger),
            1,
        )
        unmatched = sum(
            (row.left_index is not None) + (row.right_index is not None)
            for row in self.ledger
            if row.status != "matched"
        )
        return unmatched / denominator


def median_isi(times: FloatArray | list[float]) -> float:
    vector = np.asarray(times, dtype=float)
    if len(vector) < 2:
        raise ValueError("at least two events are required to estimate median ISI")
    if np.any(np.diff(vector) <= 0):
        raise ValueError("event times must increase strictly")
    return float(np.median(np.diff(vector)))


def match_events(
    left: FloatArray | list[float],
    right: FloatArray | list[float],
    *,
    reference_median_isi: float | None = None,
    cost_scale_fraction: float = 0.25,
) -> MatchResult:
    """Match sequences with substitution |dt|/(fraction*ISI), gaps cost one.

    Substitutions at or above the single-gap cost are forbidden, as frozen.
    """

    a = np.asarray(left, dtype=float)
    b = np.asarray(right, dtype=float)
    if np.any(np.diff(a) <= 0) or np.any(np.diff(b) <= 0):
        raise ValueError("event sequences must increase strictly")
    if cost_scale_fraction <= 0:
        raise ValueError("cost scale fraction must be positive")
    if reference_median_isi is None:
        reference = a if len(a) >= 2 else b
        reference_median_isi = median_isi(reference)
    if reference_median_isi <= 0:
        raise ValueError("reference median ISI must be positive")
    scale = cost_scale_fraction * reference_median_isi
    n, m = len(a), len(b)
    costs = np.full((n + 1, m + 1), np.inf, dtype=float)
    moves = np.zeros((n + 1, m + 1), dtype=np.int8)
    costs[:, 0] = np.arange(n + 1, dtype=float)
    costs[0, :] = np.arange(m + 1, dtype=float)
    moves[1:, 0] = 1  # left-only deletion
    moves[0, 1:] = 2  # right-only insertion
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            substitution = abs(a[i - 1] - b[j - 1]) / scale
            candidates = [costs[i - 1, j] + 1.0, costs[i, j - 1] + 1.0]
            if substitution < 1.0:
                candidates.append(costs[i - 1, j - 1] + substitution)
            # Deterministic tie order: a valid match, then deletion, then insertion.
            if len(candidates) == 3 and candidates[2] <= min(candidates[0], candidates[1]):
                costs[i, j], moves[i, j] = candidates[2], 3
            elif candidates[0] <= candidates[1]:
                costs[i, j], moves[i, j] = candidates[0], 1
            else:
                costs[i, j], moves[i, j] = candidates[1], 2

    reverse_ledger: list[MatchLedgerRow] = []
    i, j = n, m
    while i or j:
        move = int(moves[i, j])
        if move == 3:
            cost = abs(a[i - 1] - b[j - 1]) / scale
            reverse_ledger.append(
                MatchLedgerRow(
                    i - 1, j - 1, float(a[i - 1]), float(b[j - 1]), cost,
                    "matched", "substitution_below_gap_cost",
                )
            )
            i -= 1
            j -= 1
        elif move == 1:
            reverse_ledger.append(
                MatchLedgerRow(
                    i - 1, None, float(a[i - 1]), None, 1.0,
                    "unmatched", "left_only_split_or_missing_right",
                )
            )
            i -= 1
        elif move == 2:
            reverse_ledger.append(
                MatchLedgerRow(
                    None, j - 1, None, float(b[j - 1]), 1.0,
                    "unmatched", "right_only_split_or_missing_left",
                )
            )
            j -= 1
        else:
            raise RuntimeError("invalid dynamic-programming backtrace")
    reverse_ledger.reverse()
    return MatchResult(
        tuple(reverse_ledger),
        float(costs[n, m]),
        float(reference_median_isi),
        cost_scale_fraction,
    )
