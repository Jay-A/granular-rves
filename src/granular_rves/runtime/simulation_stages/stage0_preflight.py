"""Stage 0: Preflight checks for simulation readiness."""

from __future__ import annotations

from typing import Any

from granular_rves.runtime.simulation_stages.base import (
    SimulationStage,
    StageDisposition,
    StageResult,
    StageStatus,
)


class PreflightStage(SimulationStage):
    """Validate simulation readiness before numerical problem construction."""

    name = "Stage 0: Preflight Check"

    def __init__(self, problem: Any, report=None) -> None:
        super().__init__(report=report)
        self.problem = problem

    def execute(self) -> StageResult:
        """Run preflight checks and report category-level outcomes."""

        validation = self.problem.validate()

        for category in validation.categories.values():
            status = "PASSED" if category.valid else "FAILED"
            self.report(f"  {category.name}: {status}")

            for warning in category.warnings:
                self.report(f"    WARNING: {warning}")

            for error in category.errors:
                self.report(f"    ERROR: {error}")

        return StageResult(
            stage=self.name,
            status=StageStatus.COMPLETED,
            # message="Preflight checks completed.",
            errors=validation.errors,
            warnings=validation.warnings,
            disposition=(
                StageDisposition.CONTINUE
                if validation.valid
                else StageDisposition.STOP
            ),
        )
