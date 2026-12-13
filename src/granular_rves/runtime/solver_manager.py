"""Coordinate construction and execution of numerical solution workflows."""

from __future__ import annotations

from typing import Any

from granular_rves.runtime.problem_builder import ProblemBuilder


class SolverManager:
    """Manage the solution workflow for a configured physical problem."""

    def __init__(
        self,
        problem: Any,
        report: Any = None,
    ) -> None:
        self.problem = problem
        self.report = report or print

    def solve(self) -> Any:
        """Coordinate construction and execution of the solution."""

        self.report("SolverManager: starting solution workflow.")

        numerical_problem = self._build_problem()
        analysis = self._create_analysis()
        nonlinear_solver = self._create_nonlinear_solver(
            numerical_problem
        )

        self.report("SolverManager: executing analysis strategy.")

        result = analysis.solve(
            numerical_problem,
            nonlinear_solver,
            report=self.report,
        )

        self.report("SolverManager: solution workflow completed.")

        return result

    def _build_problem(self) -> Any:
        """Construct bodies, formulations and global interactions."""

        self.report("  [1/4] Building numerical problem.")

        return ProblemBuilder(
            problem=self.problem,
            report=self.report,
        ).build()

    def _create_analysis(self) -> Any:
        """Select steady-state or dynamic analysis."""

        self.report("  [2/4] Selecting analysis strategy.")

        raise NotImplementedError(
            "Analysis strategy selection is not implemented."
        )

    def _create_nonlinear_solver(
        self,
        numerical_problem: Any,
    ) -> Any:
        """Create the body-count-independent numerical solver."""

        self.report("  [3/4] Creating nonlinear numerical solver.")

        raise NotImplementedError(
            "Nonlinear solver construction is not implemented."
        )
