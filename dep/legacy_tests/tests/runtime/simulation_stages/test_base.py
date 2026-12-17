"""Tests for simulation lifecycle stage base classes."""

from typing import Any

import pytest

from granular_rves.runtime.simulation_stages.base import (
    SimulationStage,
    StageDisposition,
    StageResult,
    StageStatus,
)


class DummyStage(SimulationStage):
    """Minimal concrete stage for testing the base lifecycle."""

    name = "Dummy Stage"

    def execute(self) -> Any:
        return {"result": "success"}


def test_initial_stage_state():
    """A new stage starts in the pending state."""

    stage = DummyStage()

    assert stage.status is StageStatus.PENDING


def test_successful_execution():
    """Ordinary execution data is wrapped in a successful StageResult."""

    stage = DummyStage()

    result = stage.run()

    assert stage.status is StageStatus.COMPLETED
    assert result.status is StageStatus.COMPLETED
    assert result.success
    assert result.can_proceed
    assert result.disposition is StageDisposition.CONTINUE
    assert result.data == {"result": "success"}


def test_explicit_continue_result(monkeypatch):
    """An explicit result can permit progression."""

    stage = DummyStage()

    expected = StageResult(
        stage="Original Name",
        status=StageStatus.COMPLETED,
        data={"validated": True},
        message="Validation completed.",
        disposition=StageDisposition.CONTINUE,
    )

    monkeypatch.setattr(stage, "execute", lambda: expected)

    result = stage.run()

    assert result is expected
    assert result.stage == stage.name
    assert result.status is StageStatus.COMPLETED
    assert result.success
    assert result.can_proceed
    assert result.data == {"validated": True}


def test_explicit_stop_result(monkeypatch):
    """A stage can complete successfully but prevent progression."""

    stage = DummyStage()

    expected = StageResult(
        stage=stage.name,
        status=StageStatus.COMPLETED,
        message="Preflight checks found errors.",
        errors=["Missing material definition."],
        disposition=StageDisposition.STOP,
    )

    monkeypatch.setattr(stage, "execute", lambda: expected)

    result = stage.run()

    assert result.status is StageStatus.COMPLETED
    assert result.success
    assert not result.can_proceed
    assert result.disposition is StageDisposition.STOP
    assert result.errors == ["Missing material definition."]


def test_execution_exception(monkeypatch, caplog):
    """An execution exception fails the stage and prevents progression."""

    stage = DummyStage()

    def raise_error():
        raise RuntimeError("Test failure.")

    monkeypatch.setattr(stage, "execute", raise_error)

    with caplog.at_level("ERROR"):
        result = stage.run()

    assert stage.status is StageStatus.FAILED
    assert result.status is StageStatus.FAILED
    assert not result.success
    assert not result.can_proceed
    assert result.disposition is StageDisposition.STOP
    assert result.errors == ["Test failure."]
    assert "Dummy Stage failed: Test failure." in caplog.text


def test_execution_logging():
    """Stage execution reports its start and completion."""

    messages = []
    stage = DummyStage(report=messages.append)

    stage.run()

    assert messages == [
        "Dummy Stage: started.",
        "Dummy Stage completed successfully.",
    ]


def test_explicit_result_preserves_diagnostics(monkeypatch):
    """Explicit results retain their warnings, errors, and message."""

    stage = DummyStage()

    expected = StageResult(
        stage=stage.name,
        status=StageStatus.COMPLETED,
        message="Completed with warnings.",
        warnings=["Mesh quality warning."],
        errors=["Non-fatal validation issue."],
        disposition=StageDisposition.CONTINUE,
    )

    monkeypatch.setattr(stage, "execute", lambda: expected)

    result = stage.run()

    assert result.message == "Completed with warnings."
    assert result.warnings == ["Mesh quality warning."]
    assert result.errors == ["Non-fatal validation issue."]
    assert result.can_proceed
