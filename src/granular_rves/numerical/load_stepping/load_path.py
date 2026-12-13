"""Prescribed loading paths for quasi-static equilibrium solves."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class ProportionalLoadPath:
    """Scale a target displacement linearly with the load factor."""

    body: str
    region: str
    target_value: float

    def __post_init__(self) -> None:
        if not isinstance(self.body, str) or not self.body.strip():
            raise ValueError("Loading body must not be empty.")

        if not isinstance(self.region, str) or not self.region.strip():
            raise ValueError("Loading region must not be empty.")

        if (
            isinstance(self.target_value, bool)
            or not isinstance(self.target_value, (int, float))
            or not isfinite(self.target_value)
        ):
            raise ValueError("Target displacement must be a finite number.")

    def values(self, load_factor: float) -> float:
        """Return the prescribed displacement at the given load factor."""
        if (
            isinstance(load_factor, bool)
            or not isinstance(load_factor, (int, float))
            or not isfinite(load_factor)
            or not 0.0 <= load_factor <= 1.0
        ):
            raise ValueError("Load factor must be in the interval [0, 1].")

        return float(load_factor * self.target_value)
