"""Stage 1: Build the global numerical problem."""

from __future__ import annotations

from typing import Any

from pycaliper.high_level import annotate_function

from granular_rves.runtime.simulation_stages.base import (
    SimulationStage,
    StageResult,
    StageStatus,
)
from granular_rves.runtime.body import create_body_registry


class BuildNumericalProblemStage(SimulationStage):
    """Construct the complete runtime and numerical problem."""

    name = "Stage 1: Build Numerical Problem"

    def __init__(self, problem: Any, report=None) -> None:
        super().__init__(report=report)
        self.problem = problem

    @annotate_function()
    def execute(self) -> StageResult:
        """Build the numerical problem from its declarative definition."""

        self.report("  Building numerical problem.")

        self._build_bodies()
        self._build_formulations()
        self._resolve_boundary_conditions()
        self._build_loading()
        self._build_contact()
        self._build_constraints()
        numerical_problem = self._assemble_global_problem()

        return StageResult(
            stage=self.name,
            status=StageStatus.COMPLETED,
            data=numerical_problem,
        )

    def _build_bodies(self) -> None:
        """Create body runtimes and their meshes."""

        self.report("  - Building body runtimes.")

        self.body_registry = create_body_registry(self.problem.bodies)

        for body in self.body_registry.bodies.values():
            mesh_status = (
                "mesh generated"
                if body.mesh_data is not None
                else "meshless"
            )
            self.report(f"    - {body.name}: {body.definition.type}, {mesh_status}")

    def _build_formulations(self) -> None:
        """Create one formulation for each deformable body."""
        self.report("    - Building body formulations.")

    def _resolve_boundary_conditions(self) -> None:
        """Resolve body-local boundary conditions."""
        self.report("    - Resolving boundary conditions.")

    def _build_loading(self) -> None:
        """Configure loads and prescribed motion."""
        self.report("    - Configuring loading and prescribed motion.")

    def _build_contact(self) -> None:
        """Build interactions between participating bodies."""
        self.report("    - Building contact interactions.")

    def _build_constraints(self) -> None:
        """Configure global and body-related constraints."""
        self.report("    - Building constraints.")

    def _assemble_global_problem(self) -> Any:
        """Assemble the global coupled numerical problem."""
        self.report("    - Assembling global numerical problem.")
