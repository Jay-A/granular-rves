"""Dynamic analysis strategy."""

from __future__ import annotations

from typing import Any


class DynamicAnalysis:
    """Coordinate dynamic time integration and equilibrium."""

    def solve(
        self,
        numerical_problem: Any,
        nonlinear_solver: Any,
        *,
        report: Any = None,
        output_manager: Any = None,
    ) -> Any:
        raise NotImplementedError
