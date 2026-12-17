"""Stage 1: Build the global numerical problem."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from pycaliper.high_level import annotate_function

from granular_rves.constants import INCOMPLETE
from granular_rves.runtime.body import create_body_registry
from granular_rves.runtime.simulation_stages.base import (
    SimulationStage,
    StageDisposition,
    StageResult,
    StageStatus,
)
from granular_rves.runtime.simulation_stages.substage import SubStage


class ProblemBuilderStage(SimulationStage):
    """Coordinate construction of the complete numerical problem."""

    name = "Stage 1: Build Problem"

    def __init__(self, problem: Any, report=None) -> None:
        super().__init__(report=report)
        self.problem = problem
        self.substage_results: list[StageResult] = []

    @annotate_function()
    def execute(self) -> StageResult:
        """Execute the problem construction sequence."""

        construction_steps = (
            ("Build Body Runtimes", self._build_bodies),
            ("Build Formulations", self._build_formulations),
            ("Resolve Boundary Conditions", self._resolve_boundary_conditions),
            ("Configure Loading", self._build_loading),
            ("Build Contact Interactions", self._build_contact),
            ("Build Constraints", self._build_constraints),
            ("Assemble Global Problem", self._assemble_global_problem),
        )

        self.substage_results = []

        for name, operation in construction_steps:
            result = self._run_substage(name, operation)

            if not result.can_proceed:
                return self._create_result(
                    status=StageStatus.FAILED,
                    disposition=StageDisposition.STOP,
                    message=f"Construction stopped at '{name}'.",
                    data=result.data,
                )

        return self._create_result(
            status=StageStatus.COMPLETED,
            disposition=StageDisposition.CONTINUE,
            message="Problem construction completed successfully.",
            data=self.substage_results[-1].data,
        )

    def _run_substage(
        self,
        name: str,
        operation: Callable[[], Any],
    ) -> StageResult:
        """Execute one construction operation and retain its result."""

        substage = SubStage(
            name=name,
            execute=operation,
            parent_stage=self,
        )

        result = substage.run()
        self.substage_results.append(result)

        return result

    def _create_result(
        self,
        status: StageStatus,
        disposition: StageDisposition,
        message: str,
        data: Any = None,
    ) -> StageResult:
        """Create the parent result and its readable execution history."""

        history = [
            f"[{result.status.value.upper()}] {result.stage}"
            for result in self.substage_results
        ]

        completed_names = {
            result.stage for result in self.substage_results
        }

        construction_steps = (
            "Build Body Runtimes",
            "Build Formulations",
            "Resolve Boundary Conditions",
            "Configure Loading",
            "Build Contact Interactions",
            "Build Constraints",
            "Assemble Global Problem",
        )

        history.extend(
            f"[NOT RUN] {name}"
            for name in construction_steps
            if name not in completed_names
        )

        report = "\n".join(
            [
                message,
                "",
                "Construction history:",
                *history,
            ]
        )

        errors = [
            error
            for result in self.substage_results
            for error in result.errors
        ]

        return StageResult(
            stage=self.name,
            status=status,
            data=data,
            message=report,
            errors=errors,
            disposition=disposition,
            substage_results=self.substage_results.copy(),
        )

    def _build_bodies(self) -> Any:
        """Create body runtimes and their meshes."""

        self.body_registry = create_body_registry(self.problem.bodies)

        for body in self.body_registry.bodies.values():
            mesh_status = (
                "mesh generated"
                if body.mesh_data is not None
                else "meshless"
            )
            self.report(
                f"    - {body.name}: {body.definition.type}, {mesh_status}"
            )

        return self.body_registry

    def _build_formulations(self) -> int:
        """Create one formulation for each deformable body."""
        return INCOMPLETE

    def _resolve_boundary_conditions(self) -> int:
        """Resolve body-local boundary conditions."""
        return INCOMPLETE

    def _build_loading(self) -> int:
        """Configure loads and prescribed motion."""
        return INCOMPLETE

    def _build_contact(self) -> int:
        """Build interactions between participating bodies."""
        return INCOMPLETE

    def _build_constraints(self) -> int:
        """Configure global and body-related constraints."""
        return INCOMPLETE

    def _assemble_global_problem(self) -> int:
        """Assemble the global coupled numerical problem."""
        return INCOMPLETE
