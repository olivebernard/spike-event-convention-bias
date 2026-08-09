"""Immutable trajectory containers and canonical checksums."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from hashlib import sha256
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def _frozen_vector(values: FloatArray | list[float]) -> FloatArray:
    source = np.ascontiguousarray(values, dtype=np.float64)
    if source.ndim != 1:
        raise ValueError("trajectory vectors must be one-dimensional")
    return np.frombuffer(source.tobytes(), dtype=np.float64)


def _deep_freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({str(key): _deep_freeze(item) for key, item in value.items()})
    if isinstance(value, np.ndarray):
        return _frozen_vector(value)
    if isinstance(value, (list, tuple)):
        return tuple(_deep_freeze(item) for item in value)
    if isinstance(value, set):
        return frozenset(_deep_freeze(item) for item in value)
    return value


def _plain_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _plain_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, frozenset)):
        return [_plain_value(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


@dataclass(frozen=True)
class Trajectory:
    """A checksummable, uniformly sampled voltage trajectory."""

    t: FloatArray
    v: FloatArray
    model: str
    regime: str
    time_unit: str = "ms"
    voltage_unit: str = "mV"
    state: Mapping[str, FloatArray] = field(default_factory=dict)
    annotations: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        t = _frozen_vector(self.t)
        v = _frozen_vector(self.v)
        if len(t) != len(v) or len(t) < 3:
            raise ValueError("t and v must have equal length >= 3")
        differences = np.diff(t)
        if not np.all(differences > 0):
            raise ValueError("time must increase strictly")
        if not np.allclose(differences, differences[0], rtol=1e-8, atol=1e-12):
            raise ValueError("reference trajectory must be uniformly sampled")
        frozen_state: dict[str, FloatArray] = {}
        for key, values in self.state.items():
            vector = _frozen_vector(values)
            if len(vector) != len(t):
                raise ValueError(f"state vector {key!r} has the wrong length")
            frozen_state[key] = vector
        object.__setattr__(self, "t", t)
        object.__setattr__(self, "v", v)
        object.__setattr__(self, "state", MappingProxyType(frozen_state))
        object.__setattr__(self, "annotations", _deep_freeze(self.annotations))

    @property
    def dt(self) -> float:
        return float(self.t[1] - self.t[0])

    @property
    def checksum(self) -> str:
        digest = sha256()
        for text in (self.model, self.regime, self.time_unit, self.voltage_unit):
            digest.update(text.encode("utf-8"))
            digest.update(b"\0")
        digest.update(self.t.tobytes())
        digest.update(self.v.tobytes())
        for key in sorted(self.state):
            digest.update(key.encode("utf-8"))
            digest.update(self.state[key].tobytes())
        digest.update(
            json.dumps(
                _plain_value(self.annotations),
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
        )
        return digest.hexdigest()
