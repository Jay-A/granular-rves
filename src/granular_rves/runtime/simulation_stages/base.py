"""Base classes for simulation lifecycle stages."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

logger = logging.getLogger(__name__)


class StageStatus(Enum):
    """Execution status of a simulation stage."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class StageResult:
    """Result returned by a simulation lifecycle stage."""

    stage: str
    status: StageStatus
    data: Any = None
    message: str = ""
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def success(self) -> bool:
        """Whether the stage completed and permits progression."""
        return self.status is StageStatus.COMPLETED and not self.errors


class SimulationStage(ABC):
    """Common execution lifecycle for simulation stages."""

    name = "Unnamed stage"

    def __init__(self, report=None) -> None:
        self.report = report or logger.info
        self.status = StageStatus.PENDING

    def run(self) -> StageResult:
        """Execute the stage with common status and error handling."""

        self.status = StageStatus.RUNNING
        self.report(f"{self.name}: started.")

        try:
            result = self.execute()

            stage_result = StageResult(
                stage=self.name,
                status=StageStatus.COMPLETED,
                data=result,
                message=f"{self.name} completed successfully.",
            )

            self.status = StageStatus.COMPLETED
            self.report(stage_result.message)

            return stage_result

        except Exception as exc:
            self.status = StageStatus.FAILED
            message = f"{self.name} failed: {exc}"

            logger.exception(message)
            self.report(message)

            return StageResult(
                stage=self.name,
                status=StageStatus.FAILED,
                message=message,
                errors=[str(exc)],
            )

    @abstractmethod
    def execute(self) -> Any:
        """Implement the stage-specific work."""
        raise NotImplementedError
