"""Fixed-increment quasi-static load stepping."""

from __future__ import annotations

from math import isfinite
from typing import Any

from granular_rves.numerical.load_stepping.load_path import ProportionalLoadPath
from granular_rves.numerical.state import NonlinearState


class LoadStepper:
    """Advance a nonlinear solver through a prescribed load path."""

    def __init__(
        self,
        solver: Any,
        load_path: ProportionalLoadPath,
        loading_value: Any,
        increment: float = 0.1,
    ) -> None:
        if isinstance(increment, bool) or not isinstance(increment, (int, float)):
            raise ValueError("Load increment must be a finite number in (0, 1].")

        if not isfinite(increment) or not 0.0 < increment <= 1.0:
            raise ValueError("Load increment must be a finite number in (0, 1].")

        self.solver = solver
        self.load_path = load_path
        self.loading_value = loading_value
        self.increment = float(increment)
        self.load_factor = 0.0
        self.reaction_history: list[dict[str, Any]] = []

    def solve(self, state: NonlinearState) -> NonlinearState:
        """Solve equilibrium from zero load to full load."""
        self.load_factor = 0.0
        self.reaction_history = []
        self._update_loading_value()

        accepted_state = self.solver.solve(state)
        self._append_converged_reactions(load_step=0)

        load_step = 0
        while self.load_factor < 1.0:
            load_step += 1
            self.load_factor = min(
                load_step * self.increment,
                1.0,
            )
            self._update_loading_value()

            accepted_state = self.solver.solve(accepted_state)
            self._append_converged_reactions(load_step)

        self.solver.reaction_history = self.reaction_history
        return accepted_state

    def _update_loading_value(self) -> None:
        """Update the mutable Dirichlet value for the current load factor."""
        values = self.load_path.values(self.load_factor)
        self.loading_value.value = values[self.load_path.boundary]

    def _append_converged_reactions(self, load_step: int) -> None:
        """Keep the converged reaction sample for the current load step."""
        for reaction in getattr(self.solver, "reaction_history", []):
            if reaction["step"] == 1:
                entry = dict(reaction)
                entry["step"] = load_step
                entry["load_factor"] = self.load_factor
                self.reaction_history.append(entry)
