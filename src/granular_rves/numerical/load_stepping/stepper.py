"""Fixed-increment quasi-static load stepping."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from math import isfinite
from typing import Any

from granular_rves.mechanics.contact import RigidPlane
from granular_rves.numerical.load_stepping.load_path import ProportionalLoadPath
from granular_rves.numerical.state import NonlinearState


class LoadStepper:
    """Advance a nonlinear solver through a prescribed load path."""

    def __init__(
        self,
        solver: Any,
        load_path: ProportionalLoadPath | None,
        loading_value: Any | None,
        increment: float = 0.1,
        on_converged: Callable[[NonlinearState, float], None] | None = None,
        rigid_planes: Sequence[RigidPlane] = (),
    ) -> None:
        if isinstance(increment, bool) or not isinstance(increment, (int, float)):
            raise ValueError("Load increment must be a finite number in (0, 1].")

        if not isfinite(increment) or not 0.0 < increment <= 1.0:
            raise ValueError("Load increment must be a finite number in (0, 1].")

        if (load_path is None) != (loading_value is None):
            raise ValueError(
                "load_path and loading_value must either both be "
                "provided or both be None."
            )

        self.solver = solver
        self.load_path = load_path
        self.loading_value = loading_value
        self.increment = float(increment)
        self.on_converged = on_converged
        self.rigid_planes = tuple(rigid_planes)
        self.load_factor = 0.0
        self.reaction_history: list[dict[str, Any]] = []

    def solve(self, state: NonlinearState) -> NonlinearState:
        """Solve equilibrium from zero load to full load.

        The zero-load state is solved first. Intermediate converged states
        are published through ``on_converged``. The final full-load state
        is returned to the caller without invoking that callback.
        """
        self.load_factor = 0.0
        self.reaction_history = []
        self._update_loading_value()
        self._update_rigid_planes()

        accepted_state = self.solver.solve(state)
        self._append_converged_reactions(load_step=0)

        load_steps = self._create_load_steps()

        for load_step, load_factor in enumerate(load_steps[:-1], start=1):
            self.load_factor = load_factor
            self._update_loading_value()
            self._update_rigid_planes()

            accepted_state = self.solver.solve(accepted_state)
            self._append_converged_reactions(load_step)

            if self.on_converged is not None:
                self.on_converged(accepted_state, self.load_factor)

        final_load_step = len(load_steps)
        self.load_factor = load_steps[-1]
        self._update_loading_value()
        self._update_rigid_planes()

        accepted_state = self.solver.solve(accepted_state)
        self._append_converged_reactions(final_load_step)

        self.solver.reaction_history = self.reaction_history
        return accepted_state

    def _create_load_steps(self) -> list[float]:
        """Create load factors ending exactly at one."""
        load_steps: list[float] = []

        while not load_steps or load_steps[-1] < 1.0:
            next_step = (len(load_steps) + 1) * self.increment
            load_steps.append(min(next_step, 1.0))

        load_steps[-1] = 1.0
        return load_steps

    def _update_loading_value(self) -> None:
        """Update the mutable Dirichlet value when boundary-loaded."""
        if self.load_path is None:
            return

        values = self.load_path.values(self.load_factor)
        self.loading_value.value = values[self.load_path.boundary]

    def _update_rigid_planes(self) -> None:
        """Update rigid-plane positions for the current load factor."""
        for plane in self.rigid_planes:
            plane.update(self.load_factor)

        formulation = getattr(self.solver, "formulation", None)
        update_contact_positions = getattr(
            formulation,
            "update_contact_positions",
            None,
        )
        if update_contact_positions is not None:
            update_contact_positions()

    def _append_converged_reactions(self, load_step: int) -> None:
        """Keep the converged reaction sample for the current load step."""
        for reaction in getattr(self.solver, "reaction_history", []):
            if reaction["step"] == 1:
                entry = dict(reaction)
                entry["step"] = load_step
                entry["load_factor"] = self.load_factor
                self.reaction_history.append(entry)
