"""Command-line interface for granular-rves."""

from __future__ import annotations

import argparse
import logging

from granular_rves.problem.loader import load_problem
from granular_rves.runtime.simulation import SimulationManager


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser."""
    parser = argparse.ArgumentParser(
        prog="granular-rves",
        description="Run a granular-rves simulation problem.",
    )
    parser.add_argument(
        "problem",
        help="Path to the YAML problem-definition file.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="count",
        default=0,
        help="Increase diagnostic verbosity (-v for INFO, -vv for DEBUG).",
    )
    parser.add_argument(
        "-c",
        "--caliper",
        action="store_true",
        help="Enable Caliper performance profiling.",
    )
    return parser


def configure_logging(verbosity: int) -> None:
    """Configure application logging from CLI verbosity."""
    levels = {
        0: logging.WARNING,
        1: logging.INFO,
    }
    level = levels.get(verbosity, logging.DEBUG)

    logging.basicConfig(
        level=level,
#        format="%(levelname)s: %(message)s",
        format="%(message)s",
    )


def main() -> None:
    """Run the granular-rves command-line interface."""
    parser = build_parser()
    args = parser.parse_args()

    configure_logging(args.verbose)
    logger = logging.getLogger("granular_rves")

    caliper_manager = None

    if args.caliper:
        from pycaliper.config_manager import ConfigManager

        logger.info("Initializing Caliper profiling.")

        caliper_manager = ConfigManager()
        caliper_manager.add("runtime-report")

        if caliper_manager.error():
            raise RuntimeError(
                f"Caliper configuration error: {caliper_manager}"
            )

        caliper_manager.start()
        logger.info("Caliper profiling started.")

    try:
        logger.info("")
        logger.info("Loading problem definition.")
        problem = load_problem(args.problem)

        logger.info(
            "Loaded problem %r with analysis type %r.",
            problem.name,
            problem.analysis,
        )

        manager = SimulationManager(
            problem=problem,
            report=logger.info,
        )

        manager.run()

    finally:
        if caliper_manager is not None:
            logger.info("Flushing Caliper profiling results.")
            caliper_manager.flush()


if __name__ == "__main__":
    main()
