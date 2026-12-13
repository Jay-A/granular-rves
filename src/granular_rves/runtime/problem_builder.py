"""Build the numerical problem from a declarative problem definition."""

from __future__ import annotations

from typing import Any


class ProblemBuilder:
    """Construct the complete runtime and numerical problem."""

    def __init__(self, problem: Any, report: Any = None) -> None:
        self.problem = problem
        self.report = report or print

    def build(self) -> Any:
        """Build the complete numerical problem."""

        self.report("ProblemBuilder: constructing numerical problem.")

        self._build_bodies()
        self._build_formulations()
        self._resolve_boundary_conditions()
        self._build_loading()
        self._build_contact()
        self._build_constraints()
        self._assemble_global_problem()

        raise NotImplementedError(
            "Numerical problem construction is not implemented."
        )

    def _build_bodies(self) -> None:
        """Create body runtimes and their meshes."""

        self.report("  - Building body runtimes.")

    def _build_formulations(self) -> None:
        """Create one formulation for each deformable body."""

        self.report("  - Building body formulations.")

    def _resolve_boundary_conditions(self) -> None:
        """Resolve body-local boundary conditions."""

        self.report("  - Resolving boundary conditions.")

    def _build_loading(self) -> None:
        """Configure loads and prescribed motion."""

        self.report("  - Configuring loading and prescribed motion.")

    def _build_contact(self) -> None:
        """Build interactions between participating bodies."""

        self.report("  - Building contact interactions.")

    def _build_constraints(self) -> None:
        """Configure global and body-related constraints."""

        self.report("  - Building constraints.")

    def _assemble_global_problem(self) -> None:
        """Assemble the global coupled numerical problem."""

        self.report("  - Assembling global numerical problem.")
