"""Reusable subordinate execution stage."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from granular_rves.runtime.simulation_stages.base import SimulationStage


class SubStage(SimulationStage):
    """Execute a named operation within a parent simulation stage."""

    def __init__(
        self,
        name: str,
        execute: Callable[[], Any],
        parent_stage: SimulationStage,
        report=None,
    ) -> None:
        super().__init__(
            report=report or parent_stage.report,
            nested_level=parent_stage.nested_level + 1,
        )
        self.name = name
        self.parent_stage = parent_stage
        self._execute = execute

    def execute(self) -> Any:
        """Execute the configured operation."""
        return self._execute()
