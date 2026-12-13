"""Structured logging and run information for granular-rves."""

from __future__ import annotations

import logging
import sys
from datetime import datetime
from pathlib import Path
from time import monotonic
from typing import Any


class RunLogger:
    """Manage structured simulation logging and persistent run information."""

    def __init__(
        self,
        command: str | None = None,
        problem: str | None = None,
        analysis: str | None = None,
        output_directory: str | Path | None = None,
        log_file: str | Path | None = None,
    ) -> None:
        self.logger = logging.getLogger("granular_rves")
        self.command = command or " ".join(sys.argv)
        self.problem = problem
        self.analysis = analysis
        self.working_directory = Path.cwd()
        self.started_at = datetime.now().astimezone()
        self.start_time = monotonic()
        self.stage_statuses: dict[str, str] = {}
        self.output_files: list[str] = []
        self.caliper_enabled = False
        self.caliper_results: str | None = None
        self.output_directory = (
            Path(output_directory) if output_directory else None
        )
        self.log_file = Path(log_file) if log_file else None

    @staticmethod
    def _timestamp(value: datetime) -> str:
        """Format a timestamp for the run record."""
        return value.isoformat(timespec="seconds")

    def _write(self, message: str = "") -> None:
        """Write a message to the persistent run record when configured."""
        if self.log_file is None:
            return

        self.log_file.parent.mkdir(parents=True, exist_ok=True)

        with self.log_file.open("a", encoding="utf-8") as stream:
            stream.write(f"{message}\n")

    def section(self, title: str) -> None:
        """Log a compact section heading."""
        heading = f"{title.upper()}  " + "-" * max(4, 76 - len(title))
        self.logger.info("")
        self.logger.info(heading)
        self._write()
        self._write(heading)
        self._write()

    def detail(self, label: str, value: Any) -> None:
        """Log a labeled run-information field."""
        message = f"  {label}: {value}"
        self.logger.info(message)
        self._write(message)

    def start(self) -> None:
        """Write the initial run information."""
        self.section("Run Information")
        self.detail("Command", self.command)
        self.detail("Problem", self.problem or "Unknown")
        self.detail("Analysis", self.analysis or "Unknown")
        self.detail("Started", self._timestamp(self.started_at))
        self.detail("Working Directory", self.working_directory)

        self.section("Simulation Lifecycle")

    def stage(
        self,
        name: str,
        status: str,
        details: list[str] | None = None,
    ) -> None:
        """Record a stage status and optional stage details."""
        self.stage_statuses[name] = status.upper()

        self.logger.info("  - %s", name)
        self.logger.info("      - Status: %s", status.upper())
        self._write(f"  - {name}")
        self._write(f"      - Status: {status.upper()}")

        for item in details or []:
            self.logger.info("      - %s", item)
            self._write(f"      - {item}")

    def caliper(
        self,
        enabled: bool,
        results: str | Path | None = None,
    ) -> None:
        """Record Caliper profiling configuration and results location."""
        self.caliper_enabled = enabled
        self.caliper_results = str(results) if results else None

        self.section("Caliper Profiling")
        self.detail("Status", "ENABLED" if enabled else "DISABLED")

        if self.caliper_results:
            self.detail("Results", self.caliper_results)

    def results(
        self,
        files: list[str | Path],
        output_directory: str | Path | None = None,
    ) -> None:
        """Record files actually written by the simulation."""
        self.output_files = [str(path) for path in files]

        if output_directory is not None:
            self.output_directory = Path(output_directory)

        self.section("Results")
        self.detail("Output Directory", self.output_directory or "Not specified")

        self.logger.info("  Files Written:")
        self._write("  Files Written:")

        for path in self.output_files:
            self.logger.info("    - %s", path)
            self._write(f"    - {path}")

    def finish(self, success: bool, message: str = "") -> None:
        """Write the final run summary."""
        ended_at = datetime.now().astimezone()
        duration = monotonic() - self.start_time

        hours, remainder = divmod(int(duration), 3600)
        minutes, seconds = divmod(remainder, 60)
        duration_text = f"{hours:02d}:{minutes:02d}:{seconds:02d}"

        self.section("Run Summary")
        self.detail("Started", self._timestamp(self.started_at))
        self.detail("Ended", self._timestamp(ended_at))
        self.detail("Duration", duration_text)
        self.detail("Final Status", "SUCCESS" if success else "FAILED")

        if message:
            self.detail("Message", message)

        self._write()
