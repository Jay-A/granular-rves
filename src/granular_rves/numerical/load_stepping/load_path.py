"""Prescribed loading paths for quasi-static equilibrium solves."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class ProportionalLoadPath:
    """Scale a target displacement linearly with the load factor.

    Parameters
    ----------
    boundary
        Name of the boundary receiving the prescribed displacement.
    target_value
        Full-load prescribed displacement.
    """

    boundary: str
    target_value: float

    def __post_init__(self) -> None:
        if not self.boundary:
            raise ValueError("Loading boundary must not be empty.")

        if isinstance(self.target_value, bool) or not isinstance(
            self.target_value, (int, float)
        ):
            raise ValueError("Target displacement must be a finite number.")

        if not isfinite(self.target_value):
            raise ValueError("Target displacement must be a finite number.")

    def values(self, load_factor: float) -> dict[str, float]:
        """Return prescribed boundary values at the given load factor."""
        if isinstance(load_factor, bool) or not isinstance(
            load_factor, (int, float)
        ):
            raise ValueError("Load factor must be a finite number.")

        if not isfinite(load_factor) or not 0.0 <= load_factor <= 1.0:
            raise ValueError("Load factor must be in the interval [0, 1].")

        return {self.boundary: float(load_factor * self.target_value)}
