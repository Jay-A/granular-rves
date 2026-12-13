"""Common interface for simulation analysis strategies."""

from __future__ import annotations

from typing import Any, Protocol


class AnalysisStrategy(Protocol):
    """Execute a particular class of physical analysis."""

    def solve(
        self,
        numerical_problem: Any,
        nonlinear_solver: Any,
        *,
        report: Any = None,
        output_manager: Any = None,
    ) -> Any:
        """Execute the analysis and return its results."""
        ...
