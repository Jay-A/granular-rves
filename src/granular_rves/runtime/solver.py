"""Application-level solver control."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from mpi4py import MPI

from granular_rves.mechanics.constitutive.linear_elastic import LinearElastic
from granular_rves.mechanics.constitutive.neo_hookean import NeoHookean
from granular_rves.mechanics.kinematics.finite_strain import FiniteStrainKinematics
from granular_rves.mechanics.kinematics.small_strain import SmallStrainKinematics
from granular_rves.numerical.boundary.dirichlet import create_dirichlet_bcs
from granular_rves.numerical.boundary.reference import create_boundary_measure
from granular_rves.numerical.formulation.elasticity import ElasticityFormulation
from granular_rves.numerical.formulation.hyperelasticity import (
    HyperelasticityFormulation,
)
from granular_rves.numerical.formulation.rigid_body import RigidBodyFormulation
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
    ) -> None:
        self.problem = problem
        self.report = report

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

        raise ValueError(
            "Unsupported mechanics combination: "
            f"{kinematics_name!r} with {constitutive_name!r}."
        )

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

        # TEMPORARY: inspect the element reported by deformation diagnostics.
        import numpy as np

        diagnostic_cell = 1379
        diagnostic_mesh = mesh_data.mesh

        if diagnostic_mesh.comm.size != 1:
            raise RuntimeError("Temporary cell inspection expects a serial run.")

        geometry_dofs = np.asarray(
            diagnostic_mesh.geometry.dofmap[diagnostic_cell],
            dtype=np.int32,
        )
        coordinates = diagnostic_mesh.geometry.x[geometry_dofs]
        centroid = np.mean(coordinates, axis=0)
        radial_distance = float(np.hypot(centroid[0], centroid[1]))

        print("\\n--- Inverted element inspection ---")
        print(f"Cell: {diagnostic_cell}")
        print(f"Geometry node coordinates:\\n{coordinates}")
        print(f"Centroid: {centroid}")
        print(f"Centroid radial distance: {radial_distance:.8f}")
        print(f"Maximum node z: {np.max(coordinates[:, 2]):.8f}")
        print(f"Minimum node z: {np.min(coordinates[:, 2]):.8f}")
        print(f"Physical groups: {mesh_data.physical_groups}")

        topology = diagnostic_mesh.topology
        tdim = topology.dim
        fdim = tdim - 1
        topology.create_connectivity(tdim, fdim)
        cell_facets = topology.connectivity(tdim, fdim).links(
            diagnostic_cell
        )

        facet_tags = mesh_data.facet_tags
        tag_by_facet = dict(zip(facet_tags.indices, facet_tags.values))
        print("Tagged boundary facets:")
        for facet in cell_facets:
            tag = tag_by_facet.get(int(facet))
            if tag is not None:
                print(f"  facet {facet}: physical tag {tag}")
        print("--- End element inspection ---\\n")

        self.report("Building mechanics formulation.")
        formulation, solver_type = self._create_mechanics(mesh_data)

        self.report("Applying Dirichlet boundary conditions.")
        value_functions = {}
        boundary_conditions = create_dirichlet_bcs(
            mesh_data=mesh_data,
            function_space=formulation.function_space,
            boundary=problem.boundary,
            values=(
                {problem.loading.boundary: problem.loading.value}
                if problem.loading is not None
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

            if problem.loading is not None:
                load_path = ProportionalLoadPath(
                    boundary=problem.loading.boundary,
                    target_value=problem.loading.value,
                )
                stepper = LoadStepper(
                    solver=solver,
                    load_path=load_path,
                    loading_value=value_functions[problem.loading.boundary],
                    increment=nonlinear_settings.load_factor_increment,
                )
                state = stepper.solve(state)
            else:
                state = solver.solve(state)

            solution = state.displacement
            constraint_multipliers = state.constraint_multipliers

        else:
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
