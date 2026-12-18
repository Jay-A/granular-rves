"""Stage 1: Construct the coupled simulation problem."""

from __future__ import annotations

from typing import Any

from granular_rves.runtime.body import (
    BodyRegistry,
    create_body_registry,
)
from granular_rves.runtime.boundary import (
    BoundaryConditionRegistry,
    create_boundary_condition_registry,
)
from granular_rves.runtime.formulation import (
    FormulationRegistry,
    create_formulation_registry,
)
from granular_rves.runtime.contact import (
    ContactRegistry,
    create_contact_registry,
)
from granular_rves.runtime.loading import (
    ResolvedLoading,
    resolve_loading,
)
from granular_rves.runtime.simulation_stages.base import (
    SimulationStage,
    StageResult,
    StageStatus,
)


class ProblemBuilderStage(SimulationStage):
    """Orchestrate construction of the coupled simulation problem.

    Stage 1 constructs the physical and numerical problem. It does not
    perform nonlinear solution or time integration.
    """

    name = "Stage 1: Build Problem"

    def __init__(
        self,
        problem: Any,
        report=None,
        comm: Any | None = None,
    ) -> None:
        super().__init__(report=report)
        self.problem = problem
        self.comm = comm
        self.body_registry: BodyRegistry | None = None
        self.formulation_registry: FormulationRegistry | None = None
        self.boundary_condition_registry: BoundaryConditionRegistry | None = None
        self.loading: ResolvedLoading | None = None
        self.contact_registry: ContactRegistry | None = None
        self._stage_status: dict[str, str] = {}

    def execute(self) -> StageResult:
        """Execute the Stage 1 construction sequence."""
        self.report("Stage 1: Building simulation problem")

        self._run_substage("1.1 Bodies", self._build_bodies)
        self._run_substage("1.2 Formulations", self._build_formulations)
        self._run_substage(
            "1.3 Resolve Boundary Conditions",
            self._resolve_boundary_conditions,
        )
        self._run_substage(
            "1.4 Configure Loading",
            self._configure_loading,
        )

        self._run_substage(
            "1.5 Build Contact Interactions",
            self._build_contact_interactions,
        )
        # self._run_substage(
        #     "1.6 Build Constraints",
        #     self._build_constraints,
        # )
        # numerical_problem = self._run_substage(
        #     "1.7 Assemble Global Problem",
        #     self._assemble_global_problem,
        # )

        return StageResult(
            stage=self.name,
            status=StageStatus.COMPLETED,
            data=self.contact_registry,
            message="Stage 1.5: Contact interactions configured.",
        )

    def _run_substage(self, name: str, operation: Any) -> Any:
        """Execute and report one construction substage."""
        self.report(f"  {name}")
        result = operation()
        self._stage_status[name] = "complete"
        return result

    # ------------------------------------------------------------------
    # Stage 1.1: Bodies
    # ------------------------------------------------------------------

    def _build_bodies(self) -> BodyRegistry:
        """Construct bodies and their body-owned discretizations."""
        self.body_registry = create_body_registry(
            self.problem.bodies,
            comm=self.comm,
        )

        for body in self.body_registry.bodies.values():
            if body.discretization is None:
                status = "rigid, no FE discretization"
            else:
                discretization = body.discretization
                mesh = discretization.mesh.mesh
                field_names = ", ".join(sorted(discretization.fields))

                status = (
                    f"deformable, mesh generated, "
                    f"{mesh.geometry.dim}D, fields: {field_names}"
                )

            self.report(f"    - {body.name}: {status}")

        return self.body_registry

    # ------------------------------------------------------------------
    # Stage 1.2: Formulations
    # ------------------------------------------------------------------

    def _build_formulations(self) -> FormulationRegistry:
        """Construct constitutive formulations for registered bodies."""
        if self.body_registry is None:
            raise RuntimeError("Bodies must be built before formulations.")

        self.formulation_registry = create_formulation_registry(
            self.body_registry
        )

        for formulation in self.formulation_registry:
            if formulation.material is None:
                status = "rigid formulation"
            else:
                status = (
                    f"{formulation.kinematics_type.value}, "
                    f"{type(formulation.material).__name__}"
                )

            self.report(f"    - {formulation.body.name}: {status}")

        return self.formulation_registry

    # ------------------------------------------------------------------
    # Stage 1.3: Boundary conditions
    # ------------------------------------------------------------------

    def _resolve_boundary_conditions(self) -> BoundaryConditionRegistry:
        """Resolve boundary-condition definitions against registered bodies."""
        if self.body_registry is None:
            raise RuntimeError(
                "Bodies must be built before boundary conditions."
            )

        self.boundary_condition_registry = (
            create_boundary_condition_registry(
                self.problem.boundary_conditions,
                self.body_registry,
            )
        )

        for condition in self.boundary_condition_registry:
            boundary = condition.boundary
            target = boundary.body.name

            if boundary.region_name is not None:
                target = f"{target}.{boundary.region_name}"

            self.report(
                f"    - {condition.definition.type}: {target}"
            )

        return self.boundary_condition_registry

    # ------------------------------------------------------------------
    # Stage 1.4: Loading
    # ------------------------------------------------------------------

    def _configure_loading(self) -> ResolvedLoading | None:
        """Resolve loading targets against registered bodies."""
        if self.body_registry is None:
            raise RuntimeError("Bodies must be built before loading.")

        self.loading = resolve_loading(
            definition=self.problem.loading,
            body_registry=self.body_registry,
        )

        if self.loading is None:
            self.report("    - No loading configured")
            return None

        definition = self.loading.definition
        target = self.loading.body.name

        if self.loading.boundary is not None:
            region = self.loading.boundary.region_name
            if region is not None:
                target = f"{target}.{region}"

        self.report(
            f"    - {definition.type}: {target}, "
            f"component {definition.component}, value {definition.value}"
        )

        return self.loading

    # ------------------------------------------------------------------
    # Stage 1.5: Interactions
    # ------------------------------------------------------------------

    def _build_contact_interactions(self) -> ContactRegistry:
        """Resolve contact pairs and construct their contact laws."""
        if self.body_registry is None:
            raise RuntimeError("Bodies must be built before contact interactions.")

        self.contact_registry = create_contact_registry(
            definition=self.problem.contact,
            body_registry=self.body_registry,
        )

        if not self.contact_registry:
            self.report("    - No contact interactions configured")
            return self.contact_registry

        for index, pair in enumerate(self.contact_registry, start=1):
            participants = []
            for boundary in pair.participants:
                target = boundary.body.name
                if boundary.region_name is not None:
                    target = f"{target}.{boundary.region_name}"
                participants.append(target)

            self.report(
                f"    - Pair {index}: {participants[0]} <-> {participants[1]} "
                f"({type(pair.law).__name__})"
            )

        return self.contact_registry

    # ------------------------------------------------------------------
    # Stage 1.6: Constraints
    # ------------------------------------------------------------------

    def _build_constraints(self) -> Any:
        """Construct system-level constraints."""
        raise NotImplementedError(
            "Stage 1.6: Constraint construction has not been implemented."
        )

    # ------------------------------------------------------------------
    # Stage 1.7: Global problem
    # ------------------------------------------------------------------

    def _assemble_global_problem(self) -> Any:
        """Construct the solver-ready global numerical problem."""
        raise NotImplementedError(
            "Stage 1.7: Global problem assembly has not been implemented."
        )
