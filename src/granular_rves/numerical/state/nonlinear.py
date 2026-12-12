"""State data for nonlinear equilibrium solves."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from dolfinx import fem


@dataclass
class NonlinearState:
    """Mechanical state returned by a nonlinear equilibrium solve.

    Parameters
    ----------
    displacement
        Finite-element displacement field.
    constraint_multipliers
        Lagrange multipliers associated with the active constraints.
    """

    displacement: fem.Function
    constraint_multipliers: np.ndarray

    def copy(self) -> NonlinearState:
        """Return an independent copy of the nonlinear state."""
        displacement = fem.Function(self.displacement.function_space)
        displacement.x.array[:] = self.displacement.x.array
        displacement.x.scatter_forward()

        return NonlinearState(
            displacement=displacement,
            constraint_multipliers=self.constraint_multipliers.copy(),
        )
