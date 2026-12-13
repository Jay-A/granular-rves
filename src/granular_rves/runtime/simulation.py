"""Application-level simulation orchestration."""

from __future__ import annotations

from typing import Any

from granular_rves.runtime.solver_manager import SolverManager


class SimulationManager:
    """Coordinate the lifecycle of a granular-rves simulation."""

    def __init__(self, problem: Any, report: Any) -> None:
        self.problem = problem
        self.report = report

    def run(self) -> Any:
        """Run the configured simulation."""

        self.report(
            f"Starting simulation {self.problem.name!r} "
            f"with analysis type {self.problem.analysis!r}."
        )

        self.report("Initializing solver manager.")

        solver_manager = SolverManager(
            problem=self.problem,
            report=self.report,
        )

        self.report("Delegating simulation execution to solver manager.")

        result = solver_manager.solve()

        self.report("Simulation completed.")

        return result
