"""Application-level solver control."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from mpi4py import MPI
from dolfinx import fem

from granular_rves.mechanics.contact import RigidPlane
from granular_rves.mechanics.contact.frictionless import FrictionlessContact
from granular_rves.mechanics.contact.rough import RoughContact
from granular_rves.mechanics.constitutive.linear_elastic import LinearElastic
from granular_rves.mechanics.constitutive.neo_hookean import NeoHookean
from granular_rves.mechanics.constitutive.mooney_rivlin import MooneyRivlin
from granular_rves.mechanics.kinematics.finite_strain import FiniteStrainKinematics
from granular_rves.mechanics.kinematics.small_strain import SmallStrainKinematics
from granular_rves.numerical.boundary.dirichlet import create_dirichlet_bcs
from granular_rves.numerical.boundary.reference import create_boundary_measure
from granular_rves.numerical.formulation.elasticity import ElasticityFormulation
from granular_rves.numerical.formulation.contact import (
    FrictionlessContactContribution,
    RoughContactContribution,
)
from granular_rves.numerical.formulation.hyperelasticity import (
    HyperelasticityFormulation,
)
from granular_rves.numerical.formulation.rigid_body import RigidBodyFormulation
from granular_rves.io.output import ParaViewOutputManager
from granular_rves.numerical.load_stepping import (
    LoadStepper,
    ProportionalLoadPath,
)
from granular_rves.numerical.solver.nonlinear import NonlinearSteadySolver
from granular_rves.numerical.solver.steady import SteadySolver
from granular_rves.problem.geometry.geometry_types.cylinder import Cylinder
from granular_rves.problem.geometry.meshing import MeshSettings, create_mesh


@dataclass(frozen=True)
class SolverResult:
    """Application-facing result of a numerical solve."""

    mesh_data: Any
    solution: Any
    constraint_rows: list[Any] | None = None
    constraint_multipliers: Any = None
    reaction_history: list[dict[str, float | int]] | None = None


class SolverController:
    """Control numerical solver execution for a simulation problem."""

    def __init__(
        self,
        problem: Any,
        report: Callable[[str], None],
        output_manager: ParaViewOutputManager | None = None,
    ) -> None:
        self.problem = problem
        self.report = report
        self.output_manager = output_manager

    def solve(self) -> Any:
        """Solve the configured simulation problem."""
        if self.problem.analysis == "steady":
            return self._solve_steady()

        if self.problem.analysis == "transient":
            raise NotImplementedError(
                "Transient analysis is not implemented yet."
            )

        raise ValueError(
            f"Unsupported analysis type: {self.problem.analysis!r}."
        )

    @staticmethod
    def _selected_model(models: Any, category: str) -> tuple[str, Any]:
        """Return the single configured model or reject an ambiguous selection."""
        if len(models) != 1:
            raise ValueError(
                f"Exactly one {category} model must be configured; "
                f"found {list(models)}."
            )
        return next(iter(models.items()))

    def _create_mechanics(self, mesh_data: Any) -> tuple[Any, type]:
        """Build the configured mechanics formulation and select its solver."""
        mechanics = self.problem.mechanics

        kinematics_name, _ = self._selected_model(
            mechanics.kinematics.models,
            "kinematics",
        )
        constitutive_name, constitutive_parameters = self._selected_model(
            mechanics.constitutive.models,
            "constitutive",
        )
        balance_name, _ = self._selected_model(
            mechanics.balance.models,
            "balance",
        )

        if balance_name != "momentum":
            raise ValueError(
                f"Unsupported balance law: {balance_name!r}."
            )

        combination = (kinematics_name, constitutive_name)

        if combination == ("small_strain", "linear_elastic"):
            kinematics = SmallStrainKinematics()
            constitutive = LinearElastic(
                youngs_modulus=constitutive_parameters["youngs_modulus"],
                poisson_ratio=constitutive_parameters["poisson_ratio"],
            )
            formulation = ElasticityFormulation(
                mesh_data=mesh_data,
                kinematics=kinematics,
                constitutive=constitutive,
            )
            return formulation, SteadySolver

        if combination == ("finite_strain", "neo_hookean"):
            kinematics = FiniteStrainKinematics()
            constitutive = NeoHookean(
                youngs_modulus=constitutive_parameters["youngs_modulus"],
                poisson_ratio=constitutive_parameters["poisson_ratio"],
            )
            formulation = HyperelasticityFormulation(
                mesh_data=mesh_data,
                kinematics=kinematics,
                constitutive=constitutive,
            )
            return formulation, NonlinearSteadySolver

        if combination == ("finite_strain", "mooney_rivlin"):
            kinematics = FiniteStrainKinematics()
            constitutive = MooneyRivlin(
                c10=constitutive_parameters["c10"],
                c01=constitutive_parameters["c01"],
                bulk_modulus=constitutive_parameters["bulk_modulus"],
            )
            formulation = HyperelasticityFormulation(
                mesh_data=mesh_data,
                kinematics=kinematics,
                constitutive=constitutive,
            )
            return formulation, NonlinearSteadySolver

        raise ValueError(
            "Unsupported mechanics combination: "
            f"{kinematics_name!r} with {constitutive_name!r}."
        )

    def _create_contact_contribution(
        self,
        mesh_data: Any,
        formulation: Any,
        plane: RigidPlane,
        deformable_participant: str,
        contact_pair: Any,
        rigid_participant: str | None = None,
    ) -> Any:
        """Create and attach one configured rigid-plane contact contribution."""
        prefix = f"{self.problem.geometry.name}."

        if not deformable_participant.startswith(prefix):
            raise ValueError(
                "The deformable contact participant must identify the "
                f"configured geometry {self.problem.geometry.name!r}; got "
                f"{deformable_participant!r}."
            )

        boundary_name = deformable_participant[len(prefix):]

        if (
            not boundary_name
            or boundary_name not in self.problem.boundary.boundaries
        ):
            raise ValueError(
                f"Contact boundary {boundary_name!r} is "
                "not declared in the boundary registry."
            )

        law_type = contact_pair.law.get("type")

        if law_type == "frictionless":
            contact_law = FrictionlessContact(
                penalty_stiffness=contact_pair.law["penalty_stiffness"],
            )
            contribution = FrictionlessContactContribution(
                mesh_data=mesh_data,
                boundary=self.problem.boundary,
                boundary_name=boundary_name,
                plane=plane,
                law=contact_law,
                participant=rigid_participant,
            )
        elif law_type == "rough":
            contact_law = RoughContact(
                penalty_stiffness=contact_pair.law["penalty_stiffness"],
                tangential_penalty_stiffness=contact_pair.law[
                    "tangential_penalty_stiffness"
                ],
            )
            contribution = RoughContactContribution(
                mesh_data=mesh_data,
                boundary=self.problem.boundary,
                boundary_name=boundary_name,
                plane=plane,
                law=contact_law,
                participant=rigid_participant,
            )
        else:
            raise ValueError(f"Unsupported contact law: {law_type!r}.")

        formulation.add_contact_contribution(contribution)
        return contribution

    def _solve_steady(self) -> SolverResult:
        """Build and solve the configured steady-state problem."""
        problem = self.problem

        self.report("Building physical geometry.")
        geometry = Cylinder(
            x0=tuple(problem.geometry.parameters["x0"]),
            x1=tuple(problem.geometry.parameters["x1"]),
            radius=problem.geometry.parameters["radius"],
        )

        self.report("Generating mesh.")
        mesh_data = create_mesh(
            geometry=[geometry],
            settings=MeshSettings(
                characteristic_length=problem.mesh.size,
                order=problem.mesh.order,
            ),
            comm=MPI.COMM_WORLD,
        )

        self.report("Building mechanics formulation.")
        formulation, solver_type = self._create_mechanics(mesh_data)

        self.report("Applying Dirichlet boundary conditions.")
        value_functions = {}
        boundary_conditions = create_dirichlet_bcs(
            mesh_data=mesh_data,
            function_space=formulation.function_space,
            boundary=problem.boundary,
            values=(
                {
                    problem.loading.boundary: problem.loading.value,
                }
                if (
                    problem.loading is not None
                    and problem.loading.boundary is not None
                )
                else None
            ),
            loading=problem.loading,
            value_functions=value_functions,
        )

        constraints_definition = problem.constraints
        if constraints_definition.reference_boundary is not None:
            self.report("Building rigid-body constraints.")
            reference_measure = create_boundary_measure(
                mesh_data=mesh_data,
                boundary=problem.boundary,
                boundary_name=constraints_definition.reference_boundary,
            )
            rigid_body = RigidBodyFormulation(
                function_space=formulation.function_space,
                reference_measure=reference_measure,
            )
            constraints = rigid_body.constraints(constraints_definition)
        else:
            constraints = []

        self.report("Creating steady-state solver.")
        if solver_type is SteadySolver:
            solver = SteadySolver(
                formulation=formulation,
                boundary_conditions=boundary_conditions,
                constraints=constraints,
                boundary=problem.boundary,
                loading=problem.loading,
                reactions=problem.output.reactions,
            )
        else:
            nonlinear_settings = problem.solver.nonlinear

            solver = NonlinearSteadySolver(
                formulation=formulation,
                boundary_conditions=boundary_conditions,
                maximum_iterations=nonlinear_settings.maximum_iterations,
                relative_tolerance=nonlinear_settings.relative_tolerance,
                absolute_tolerance=nonlinear_settings.absolute_tolerance,
                check_deformation=nonlinear_settings.check_deformation,
                deformation_quadrature_degree=(
                    nonlinear_settings.deformation_quadrature_degree
                ),
                constraints=constraints,
                boundary=problem.boundary,
                reactions=problem.output.reactions,
            )

        self.report("Starting steady-state solve.")

        if isinstance(solver, NonlinearSteadySolver):
            state = solver.create_initial_state()

            if self.output_manager is not None:
                self.output_manager.initialize(
                    mesh_data,
                    state.displacement,
                    formulation.constitutive,
                )

            if problem.loading is not None:
                load_path = None
                loading_value = None
                rigid_planes = ()

                if problem.loading.boundary is not None:
                    load_path = ProportionalLoadPath(
                        boundary=problem.loading.boundary,
                        target_value=problem.loading.value,
                    )
                    loading_value = value_functions[problem.loading.boundary]

                elif problem.loading.driver is not None:
                    if problem.loading.component not in ("x", "y", "z"):
                        raise ValueError(
                            "Driver loading component must be one of x, y, or z."
                        )

                    if problem.contact is None or not problem.contact.pairs:
                        raise ValueError(
                            "Driver loading requires at least one configured "
                            "rigid-plane contact pair."
                        )

                    x0 = np.asarray(
                        problem.geometry.parameters["x0"],
                        dtype=float,
                    )
                    x1 = np.asarray(
                        problem.geometry.parameters["x1"],
                        dtype=float,
                    )
                    cylinder_axis = x1 - x0
                    axis_length = np.linalg.norm(cylinder_axis)

                    if axis_length == 0.0:
                        raise ValueError(
                            "Cylinder axis must have nonzero length."
                        )

                    if not np.isclose(
                        abs(cylinder_axis[2]),
                        axis_length,
                    ):
                        raise NotImplementedError(
                            "The first multi-plane contact implementation "
                            "supports cylinders aligned with the global z-axis."
                        )

                    final_displacement = np.zeros(3)
                    component_index = ("x", "y", "z").index(
                        problem.loading.component
                    )
                    final_displacement[component_index] = problem.loading.value

                    plane_definitions = {
                        "domain_boundary_zp": (
                            x0 if x0[2] > x1[2] else x1,
                            np.array([0.0, 0.0, -1.0]),
                        ),
                        "domain_boundary_zm": (
                            x0 if x0[2] < x1[2] else x1,
                            np.array([0.0, 0.0, 1.0]),
                        ),
                    }

                    rigid_plane_list = []
                    seen_plane_ids = set()
                    driver_pair_count = 0

                    for contact_pair in problem.contact.pairs:
                        participants = contact_pair.participants

                        if len(participants) != 2 or len(set(participants)) != 2:
                            raise ValueError(
                                "Each contact pair must contain exactly two "
                                f"distinct participants; got {participants!r}."
                            )

                        deformable_participants = [
                            participant
                            for participant in participants
                            if participant.startswith(
                                f"{problem.geometry.name}."
                            )
                        ]
                        plane_participants = [
                            participant
                            for participant in participants
                            if participant in plane_definitions
                        ]

                        if (
                            len(deformable_participants) != 1
                            or len(plane_participants) != 1
                        ):
                            raise ValueError(
                                "Each contact pair must contain exactly one "
                                "deformable geometry boundary and one supported "
                                f"rigid plane; got {participants!r}."
                            )

                        deformable_participant = deformable_participants[0]
                        plane_id = plane_participants[0]

                        if plane_id in seen_plane_ids:
                            raise ValueError(
                                f"Rigid plane {plane_id!r} appears in more than "
                                "one contact pair; this initial implementation "
                                "requires unique plane participants."
                            )
                        seen_plane_ids.add(plane_id)

                        if plane_id == problem.loading.driver:
                            driver_pair_count += 1
                            plane_displacement = final_displacement
                        else:
                            plane_displacement = np.zeros(3)

                        initial_point, normal = plane_definitions[plane_id]
                        plane = RigidPlane(
                            initial_point=initial_point,
                            normal=normal,
                            final_displacement=plane_displacement,
                        )
                        rigid_plane_list.append(plane)

                        self._create_contact_contribution(
                            mesh_data,
                            formulation,
                            plane,
                            deformable_participant,
                            contact_pair,
                            rigid_participant=plane_id,
                        )

                    if driver_pair_count != 1:
                        raise ValueError(
                            "The loading.driver must identify exactly one "
                            "configured contact plane; "
                            f"found {driver_pair_count} matching pairs."
                        )

                    rigid_planes = tuple(rigid_plane_list)

                stepper = LoadStepper(
                    solver=solver,
                    load_path=load_path,
                    loading_value=loading_value,
                    increment=nonlinear_settings.load_factor_increment,
                    on_converged=(
                        lambda converged_state, load_factor:
                        self.output_manager.write_state(
                            converged_state.displacement,
                            load_factor,
                        )
                    ) if self.output_manager is not None else None,
                    rigid_planes=rigid_planes,
                )
                state = stepper.solve(state)
            else:
                state = solver.solve(state)

            solution = state.displacement
            constraint_multipliers = state.constraint_multipliers

        else:
            initial_displacement = fem.Function(formulation.function_space)
            if self.output_manager is not None:
                self.output_manager.initialize(
                    mesh_data,
                    initial_displacement,
                    formulation.constitutive,
                )

            solution = solver.solve()
            constraint_multipliers = solver.constraint_multipliers

        self.report("Steady-state solve completed.")

        return SolverResult(
            mesh_data=mesh_data,
            solution=solution,
            constraint_rows=solver.constraint_rows,
            constraint_multipliers=constraint_multipliers,
            reaction_history=getattr(solver, "reaction_history", None),
        )
