"""Analytical rigid-plane geometry and prescribed motion."""

from __future__ import annotations

import numpy as np


class RigidPlane:
    """An analytical plane with prescribed translational motion.

    The plane is defined by an initial point and a unit normal. Its
    position is updated proportionally to a prescribed final
    displacement and a load factor.

    Parameters
    ----------
    initial_point
        A point on the plane in the initial configuration.
    normal
        Unit normal to the plane, pointing toward the deformable body.
    final_displacement
        Prescribed plane displacement at load factor one.

    Notes
    -----
    The plane is infinite and has no finite-element degrees of freedom.
    Its position is fixed during each equilibrium solve and updated
    between converged load steps.
    """

    def __init__(
        self,
        initial_point: np.ndarray,
        normal: np.ndarray,
        final_displacement: np.ndarray,
    ) -> None:
        self._initial_point = self._vector(initial_point, "initial_point")
        self._normal = self._vector(normal, "normal")
        self._final_displacement = self._vector(
            final_displacement,
            "final_displacement",
        )

        normal_length = np.linalg.norm(self._normal)
        if not np.isclose(normal_length, 1.0):
            raise ValueError("Plane normal must be a unit vector.")

        self._load_factor = 0.0
        self._current_point = self._initial_point.copy()

    @staticmethod
    def _vector(value: np.ndarray, name: str) -> np.ndarray:
        """Validate and copy a finite three-dimensional vector."""
        vector = np.asarray(value, dtype=float)

        if vector.shape != (3,):
            raise ValueError(f"{name} must be a three-dimensional vector.")

        if not np.all(np.isfinite(vector)):
            raise ValueError(f"{name} must contain only finite values.")

        return vector.copy()

    @property
    def initial_point(self) -> np.ndarray:
        """Initial point on the plane."""
        return self._initial_point.copy()

    @property
    def normal(self) -> np.ndarray:
        """Unit normal pointing toward the deformable body."""
        return self._normal.copy()

    @property
    def final_displacement(self) -> np.ndarray:
        """Prescribed displacement at load factor one."""
        return self._final_displacement.copy()

    @property
    def load_factor(self) -> float:
        """Current prescribed load factor."""
        return self._load_factor

    @property
    def current_point(self) -> np.ndarray:
        """Current point on the plane."""
        return self._current_point.copy()

    def update(self, load_factor: float) -> None:
        """Update the plane position for the prescribed load factor.

        Parameters
        ----------
        load_factor
            Prescribed load factor in the interval [0, 1].
        """
        if not np.isfinite(load_factor) or not 0.0 <= load_factor <= 1.0:
            raise ValueError("Load factor must be finite and in [0, 1].")

        self._load_factor = float(load_factor)
        self._current_point = (
            self._initial_point
            + self._load_factor * self._final_displacement
        )
