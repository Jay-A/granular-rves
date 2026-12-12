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
        contact_pair: Any,
    ) -> Any:
        """Create and attach the configured rigid-plane contact contribution."""
        deformable_participant = next(
            participant
            for participant in contact_pair.participants
            if participant != self.problem.loading.driver
        )

        if "." not in deformable_participant:
            raise ValueError(
                "The deformable contact participant must "
                "use the 'geometry.boundary' form; got "
                f"{deformable_participant!r}."
            )

        geometry_name, boundary_name = deformable_participant.split(".", 1)

        if geometry_name != self.problem.geometry.name:
            raise ValueError(
                f"Contact participant geometry {geometry_name!r} does not "
                f"match the configured geometry {self.problem.geometry.name!r}."
            )

        if not boundary_name or boundary_name not in self.problem.boundary.boundaries:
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

                    final_displacement = np.zeros(3)
                    component_index = ("x", "y", "z").index(
                        problem.loading.component
                    )
                    final_displacement[component_index] = problem.loading.value

                    driver_plane = RigidPlane(
                        initial_point=x1,
                        normal=-cylinder_axis / axis_length,
                        final_displacement=final_displacement,
                    )
                    rigid_planes = (driver_plane,)

                    if problem.contact is not None:
                        matching_pairs = [
                            pair
                            for pair in problem.contact.pairs
                            if problem.loading.driver in pair.participants
                        ]

                        if len(matching_pairs) > 1:
                            raise NotImplementedError(
                                "The first contact implementation supports "
                                "one contact pair per moving rigid plane."
                            )

                        if matching_pairs:
                            self._create_contact_contribution(
                                mesh_data,
                                formulation,
                                driver_plane,
                                matching_pairs[0],
                            )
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
