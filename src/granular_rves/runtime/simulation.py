"""Application-level simulation lifecycle orchestration."""

from __future__ import annotations

import logging
from typing import Any

from pycaliper.high_level import annotate_function

from granular_rves.runtime.logger.run_logger import RunLogger
from granular_rves.runtime.simulation_stages.stage0_preflight import (
    PreflightStage,
)


logger = logging.getLogger(__name__)


class SimulationManager:
    """Coordinate the lifecycle of a granular-rves simulation."""

    STAGES = (
        "Stage 0: Preflight Check",
        "Stage 1: Build Numerical Problem",
        "Stage 2: Select Analysis Strategy",
        "Stage 3: Create Nonlinear Solver",
        "Stage 4: Execute Analysis",
        "Stage 5: Finalize Simulation",
    )

    def __init__(
        self,
        problem: Any,
        report: Any = None,
        run_logger: RunLogger | None = None,
    ) -> None:
        self.problem = problem
        self.report = report or logger.info
        self.run_logger = run_logger or RunLogger(
            problem=problem.name,
            analysis=problem.analysis,
        )

    def run(self) -> Any:
        """Run the simulation lifecycle."""

        self.run_logger.start()

        # ------------------------------------------------------------
        # Stage 0: Preflight Check
        # ------------------------------------------------------------
        preflight_stage = PreflightStage(
            problem=self.problem,
            report=self.report,
        )
        preflight_result = preflight_stage.run()

        # self.run_logger.stage(
        #     preflight_result.stage,
        #     preflight_result.status.name,
        # )

        if not preflight_result.can_proceed:
            return None

        # Development checkpoint:
        # Execution is intentionally paused after Stage 0.

        return None

    @annotate_function()
    def _build_numerical_problem(self) -> Any:
        """Stage 1: Construct the global numerical problem."""
        self.report("Stage 1: Build numerical problem.")
        return None

    @annotate_function()
    def _select_analysis_strategy(self, numerical_problem: Any) -> Any:
        """Stage 2: Select the analysis progression strategy."""
        self.report("Stage 2: Select analysis strategy.")
        return None

    @annotate_function()
    def _create_nonlinear_solver(self, numerical_problem: Any) -> Any:
        """Stage 3: Construct the nonlinear equilibrium solver."""
        self.report("Stage 3: Create nonlinear solver.")
        return None

    @annotate_function()
    def _execute_analysis(
        self,
        numerical_problem: Any,
        analysis: Any,
        nonlinear_solver: Any,
    ) -> Any:
        """Stage 4: Execute the selected analysis."""
        self.report("Stage 4: Execute analysis.")
        return None

    @annotate_function()
    def _finalize_simulation(self, solution: Any) -> Any:
        """Stage 5: Finalize the simulation."""
        self.report("Stage 5: Finalize simulation.")
        return None
