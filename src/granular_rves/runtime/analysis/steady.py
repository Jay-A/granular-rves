"""Steady-state analysis strategy."""

from __future__ import annotations

from typing import Any


class SteadyAnalysis:
    """Coordinate steady equilibrium and load progression."""

    def solve(
        self,
        numerical_problem: Any,
        nonlinear_solver: Any,
        *,
        report: Any = None,
        output_manager: Any = None,
    ) -> Any:
        raise NotImplementedError
