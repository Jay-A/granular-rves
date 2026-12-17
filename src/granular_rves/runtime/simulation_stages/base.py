"""Base classes for simulation lifecycle stages."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from granular_rves.constants import INCOMPLETE

logger = logging.getLogger(__name__)


class StageStatus(Enum):
    """Execution status of a simulation stage."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    SKIPPED = "skipped"
    FAILED = "failed"


class StageDisposition(Enum):
    """Decision on whether the simulation should continue."""

    CONTINUE = "continue"
    STOP = "stop"


@dataclass
class StageResult:
    """Result returned by a simulation lifecycle stage."""

    stage: str
    status: StageStatus
    data: Any = None
    message: str = ""
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    substage_results: list[StageResult] = field(default_factory=list)
    disposition: StageDisposition = StageDisposition.CONTINUE

    @property
    def success(self) -> bool:
        """Whether the stage executed without failure."""
        return self.status is StageStatus.COMPLETED

    @property
    def can_proceed(self) -> bool:
        """Whether the simulation may advance to the next stage."""
        return (
            self.status in (StageStatus.COMPLETED, StageStatus.SKIPPED)
            and self.disposition is StageDisposition.CONTINUE
        )


class SimulationStage(ABC):
    """Common execution lifecycle for simulation stages."""

    name = "Unnamed stage"

    def __init__(self, report=None, nested_level: int = 0):
        self.report = report or logger.info
        self.status = StageStatus.PENDING
        self.nested_level = nested_level

    def run(self) -> StageResult:
        """Execute the stage with common status and error handling."""

        self.status = StageStatus.RUNNING
        self._report(f"{self.name}: started.")

        try:
            result = self.execute()

            if isinstance(result, StageResult):
                stage_result = result
                stage_result.stage = self.name

            elif result == INCOMPLETE:
                stage_result = StageResult(
                    stage=self.name,
                    status=StageStatus.SKIPPED,
                    message=f"{self.name} not implemented.",
                )

            else:
                stage_result = StageResult(
                    stage=self.name,
                    status=StageStatus.COMPLETED,
                    data=result,
                    message=f"{self.name} completed successfully.",
                )

            self.status = stage_result.status

            if stage_result.message:
                self._report(stage_result.message)

            return stage_result

        except Exception as exc:
            self.status = StageStatus.FAILED
            message = f"{self.name} failed: {exc}"

            logger.exception(message)
            self._report(message)

            return StageResult(
                stage=self.name,
                status=StageStatus.FAILED,
                message=message,
                errors=[str(exc)],
                disposition=StageDisposition.STOP,
            )

    def _report(self, message: str) -> None:
        """Report a message using the stage's nesting level."""

        indentation = " " * (2 * self.nested_level)
        self.report(f"{indentation}{message}")

    @abstractmethod
    def execute(self) -> Any:
        """Implement the stage-specific work."""
        raise NotImplementedError
