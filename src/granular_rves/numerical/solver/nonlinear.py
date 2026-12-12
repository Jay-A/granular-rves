
"""Newton-based solver for nonlinear steady-state finite-element problems."""

from __future__ import annotations

from typing import Any

import numpy as np
from dolfinx import default_scalar_type, fem
from dolfinx.fem import petsc
from mpi4py import MPI
from petsc4py import PETSc

from granular_rves.meshing.diagnostics.deformation import (
    DeformationReport,
    analyze_deformation,
)
from granular_rves.numerical.state import NonlinearState
from granular_rves.response.reaction import compute_participant_reaction


class InvalidDeformationError(RuntimeError):
    """Raised when a Newton state has a non-positive or non-finite J."""

    def __init__(
        self,
        iteration: int,
        report: DeformationReport,
    ) -> None:
        self.iteration = iteration
        self.report = report
        super().__init__(
            f"Invalid deformation at Newton iteration {iteration}: "
            f"minimum sampled J={report.minimum_j:.6e}, "
            f"global cell={report.minimum_cell}, "
            f"quadrature point={report.minimum_quadrature_point}, "
            f"physical point={report.minimum_point}, "
            f"invalid cells={report.invalid_cell_count}, "
            f"non-positive samples={report.nonpositive_count}, "
            f"non-finite samples={report.nonfinite_count}."
        )


class NonlinearSteadySolver:
    """Solve nonlinear steady-state problems using Newton's method.

    Constrained problems use an augmented saddle-point Newton system.
    The constrained implementation currently supports serial communicators.
    """

    def __init__(
        self,
        formulation: Any,
        boundary_conditions: list[Any] | tuple[Any, ...],
        maximum_iterations: int = 25,
        relative_tolerance: float = 1.0e-8,
        absolute_tolerance: float = 1.0e-10,
        constraints: list[Any] | tuple[Any, ...] | None = None,
        boundary: Any = None,
        reactions: list[Any] | tuple[Any, ...] | None = None,
        check_deformation: bool = False,
        deformation_quadrature_degree: int = 4,
    ) -> None:
        if maximum_iterations < 1:
            raise ValueError("maximum_iterations must be positive.")
        if relative_tolerance < 0.0:
            raise ValueError("relative_tolerance must be non-negative.")
        if absolute_tolerance < 0.0:
            raise ValueError("absolute_tolerance must be non-negative.")
        if deformation_quadrature_degree < 1:
            raise ValueError("deformation_quadrature_degree must be positive.")

        self.formulation = formulation
        self.boundary_conditions = list(boundary_conditions)
        self.constraints = [] if constraints is None else list(constraints)
        self.boundary = boundary
        self.reactions = [] if reactions is None else list(reactions)
        self.reaction_history: list[dict[str, float | int]] = []
        self.maximum_iterations = maximum_iterations
        self.relative_tolerance = relative_tolerance
        self.absolute_tolerance = absolute_tolerance
        self.check_deformation = check_deformation
        self.deformation_quadrature_degree = deformation_quadrature_degree

        self.iterations = 0
        self.residual_norm = float("inf")
        self.converged = False
        self.constraint_multipliers = np.zeros(len(self.constraints))
        self.constraint_rows: list[PETSc.Vec] = []

    def _create_homogeneous_boundary_conditions(self) -> list[Any]:
        """Create homogeneous BCs for Newton displacement increments."""
        function_space = self.formulation.function_space
        mesh = function_space.mesh
        homogeneous_bcs = []
        self._homogeneous_boundary_values = []

        for bc in self.boundary_conditions:
            dofs, _ = bc.dof_indices()
            component_path = bc.function_space.component()

            if not component_path:
                # Convert unrolled BC indices back to vector block indices.
                block_size = function_space.dofmap.index_map_bs
                block_dofs = np.unique(dofs // block_size)
                zero = fem.Function(function_space)
                homogeneous_bc = fem.dirichletbc(zero, block_dofs)
            else:
                # Component BC: use a scalar zero Constant on the
                # original component subspace, as in create_dirichlet_bcs.
                subspace = function_space
                for component in component_path:
                    subspace = subspace.sub(component)

                zero = fem.Constant(mesh, default_scalar_type(0.0))
                homogeneous_bc = fem.dirichletbc(
                    zero, dofs, subspace
                )

            self._homogeneous_boundary_values.append(zero)
            homogeneous_bcs.append(homogeneous_bc)

        return homogeneous_bcs

    def _initialize_state(self, state: fem.Function) -> None:
        """Apply prescribed displacement values to the initial state."""
        for bc in self.boundary_conditions:
            bc.set(state.x.array)

        state.x.scatter_forward()

    def _check_deformation(
        self,
        state: fem.Function,
        iteration: int,
    ) -> None:
        """Raise if the current finite-strain state has invalid J."""
        if not self.check_deformation:
            return

        report = analyze_deformation(
            self.formulation.mesh,
            state,
            quadrature_degree=self.deformation_quadrature_degree,
        )
        print(
            f"Newton {iteration}: "
            f"||u||={state.x.petsc_vec.norm():.6e}, "
            f"min J={report.minimum_j:.6e}, "
            f"invalid cells={report.invalid_cell_count}"
        )
        if not report.valid:
            raise InvalidDeformationError(iteration, report)

    def _assemble_residual(
        self,
        residual_form: Any,
        boundary_conditions: list[Any],
    ) -> PETSc.Vec:
        """Assemble the residual and impose homogeneous correction BCs."""
        residual = petsc.assemble_vector(residual_form)
        residual.ghostUpdate(
            addv=PETSc.InsertMode.ADD_VALUES,
            mode=PETSc.ScatterMode.REVERSE,
        )
        petsc.set_bc(residual, boundary_conditions)
        return residual

    def _assemble_jacobian(
        self,
        jacobian_form: Any,
        boundary_conditions: list[Any],
    ) -> PETSc.Mat:
        """Assemble the tangent matrix."""
        jacobian = petsc.assemble_matrix(
            jacobian_form,
            bcs=boundary_conditions,
        )
        jacobian.assemble()
        return jacobian

    def _assemble_constraint_rows(self) -> list[PETSc.Vec]:
        """Assemble the linear constraint functionals."""
        rows = []

        for constraint in self.constraints:
            row = petsc.assemble_vector(fem.form(constraint))
            row.ghostUpdate(
                addv=PETSc.InsertMode.ADD_VALUES,
                mode=PETSc.ScatterMode.REVERSE,
            )
            rows.append(row)

        return rows

    def _create_augmented_matrix(
        self,
        jacobian: PETSc.Mat,
        constraint_rows: list[PETSc.Vec],
        homogeneous_bcs: list[Any],
    ) -> PETSc.Mat:
        """Create the augmented matrix [K C.T; C 0].

        This implementation assumes a serial communicator.
        """
        comm = self.formulation.mesh.comm
        if comm.size != 1:
            raise NotImplementedError(
                "Constrained nonlinear Newton currently supports "
                "serial communicators only."
            )

        displacement_size = jacobian.getSize()[0]
        number_of_constraints = len(constraint_rows)
        augmented_size = displacement_size + number_of_constraints

        augmented = PETSc.Mat().createAIJ(
            [augmented_size, augmented_size],
            comm=comm,
        )
        augmented.setUp()

        fixed_dofs = set()
        for bc in homogeneous_bcs:
            dofs, _ = bc.dof_indices()
            fixed_dofs.update(int(dof) for dof in dofs)

        start, end = jacobian.getOwnershipRange()
        for row_index in range(start, end):
            columns, values = jacobian.getRow(row_index)
            if len(columns):
                augmented.setValues(row_index, columns, values)

        for constraint_index, row in enumerate(constraint_rows):
            constraint_index_global = displacement_size + constraint_index
            start, end = row.getOwnershipRange()
            columns = np.arange(start, end, dtype=PETSc.IntType)
            values = np.asarray(row.getValues(columns.tolist()))

            nonzero = np.flatnonzero(values)
            for local_index in nonzero:
                column = int(columns[local_index])
                if column in fixed_dofs:
                    continue

                value = float(values[local_index])
                augmented.setValue(
                    constraint_index_global,
                    column,
                    value,
                )
                augmented.setValue(
                    column,
                    constraint_index_global,
                    value,
                )

            # Preserve the structural zero on the multiplier diagonal.
            augmented.setValue(
                constraint_index_global,
                constraint_index_global,
                0.0,
            )

        augmented.assemble()
        return augmented

    def _combined_residual_norm(
        self,
        residual: PETSc.Vec,
        constraint_rows: list[PETSc.Vec],
        state: fem.Function,
        multipliers: np.ndarray,
    ) -> float:
        """Return the norm of equilibrium and constraint residuals."""
        equilibrium = residual.copy()
        try:
            for multiplier, row in zip(multipliers, constraint_rows):
                equilibrium.axpy(float(multiplier), row)

            norm_squared = equilibrium.norm() ** 2
            state_vector = state.x.petsc_vec

            for row in constraint_rows:
                constraint_value = row.dot(state_vector)
                norm_squared += constraint_value**2

            return float(np.sqrt(norm_squared))
        finally:
            equilibrium.destroy()

    def _create_augmented_rhs(
        self,
        matrix: PETSc.Mat,
        residual: PETSc.Vec,
        constraint_rows: list[PETSc.Vec],
        state: fem.Function,
        multipliers: np.ndarray,
    ) -> PETSc.Vec:
        """Create -[R + C.T lambda; C u]."""
        rhs, _ = matrix.createVecs()
        rhs.set(0.0)

        equilibrium = residual.copy()
        try:
            for multiplier, row in zip(multipliers, constraint_rows):
                equilibrium.axpy(float(multiplier), row)

            equilibrium.scale(-1.0)

            start, end = equilibrium.getOwnershipRange()
            indices = list(range(start, end))
            if indices:
                rhs.setValues(
                    indices,
                    equilibrium.getValues(indices),
                )

            displacement_size = residual.getSize()
            state_vector = state.x.petsc_vec

            for index, row in enumerate(constraint_rows):
                value = -row.dot(state_vector)
                rhs.setValue(displacement_size + index, value)

            rhs.assemblyBegin()
            rhs.assemblyEnd()
        finally:
            equilibrium.destroy()

        return rhs

    def _extract_augmented_increment(
        self,
        solution: PETSc.Vec,
        correction: fem.Function,
        number_of_constraints: int,
    ) -> np.ndarray:
        """Extract displacement and multiplier increments."""
        correction_vector = correction.x.petsc_vec
        start, end = correction_vector.getOwnershipRange()
        indices = list(range(start, end))

        if indices:
            values = solution.getValues(indices)
            correction_vector.setValues(indices, values)

        correction_vector.assemblyBegin()
        correction_vector.assemblyEnd()
        correction.x.scatter_forward()

        displacement_size = correction_vector.getSize()
        if number_of_constraints:
            multiplier_indices = list(
                range(
                    displacement_size,
                    displacement_size + number_of_constraints,
                )
            )
            return np.asarray(
                solution.getValues(multiplier_indices),
                dtype=float,
            )

        return np.zeros(0, dtype=float)

    def _solve_linear_system(
        self,
        ksp: PETSc.KSP,
        matrix: PETSc.Mat,
        rhs: PETSc.Vec,
        solution: PETSc.Vec,
    ) -> None:
        """Solve a Newton linear system using direct LU."""
        ksp.setOperators(matrix)
        ksp.solve(rhs, solution)

        reason = ksp.getConvergedReason()
        if reason <= 0:
            raise RuntimeError(
                "Newton linear solve failed "
                f"(reason={reason}, residual={ksp.getResidualNorm():.6e})."
            )

    def _compute_boundary_reaction(
        self,
        displacement: fem.Function,
        boundary_name: str,
        component: str,
    ) -> float:
        """Compute a boundary reaction from the unmodified residual."""
        residual = petsc.assemble_vector(
            fem.form(self.formulation.residual_form(displacement))
        )
        try:
            residual.ghostUpdate(
                addv=PETSc.InsertMode.ADD_VALUES,
                mode=PETSc.ScatterMode.REVERSE,
            )

            if boundary_name not in self.boundary.boundaries:
                raise ValueError(
                    f"Boundary {boundary_name!r} is not declared "
                    "in the boundary registry."
                )

            geometry_face = self.boundary.boundaries[boundary_name].face
            mesh_data = self.formulation.mesh_data
            mesh = mesh_data.mesh

            try:
                physical_group = mesh_data.physical_groups[geometry_face]
            except KeyError as exc:
                raise ValueError(
                    f"Geometry face {geometry_face!r}, associated with "
                    f"boundary {boundary_name!r}, is not present in "
                    "the mesh physical groups."
                ) from exc

            if physical_group.dim != mesh.topology.dim - 1:
                raise ValueError(
                    f"Geometry face {geometry_face!r} has dimension "
                    f"{physical_group.dim}; expected boundary-facet "
                    f"dimension {mesh.topology.dim - 1}."
                )

            component_indices = {"x": 0, "y": 1, "z": 2}
            if component not in component_indices:
                raise ValueError(
                    f"Unknown reaction component {component!r}. "
                    f"Expected one of {tuple(component_indices)}."
                )

            component_index = component_indices[component]
            if component_index >= mesh.geometry.dim:
                raise ValueError(
                    f"Reaction component {component!r} is not available "
                    f"on a {mesh.geometry.dim}D mesh."
                )

            facets = mesh_data.facet_tags.find(physical_group.tag)
            if facets.size == 0:
                raise ValueError(
                    f"Boundary {boundary_name!r} has no tagged facets."
                )

            subspace = self.formulation.function_space.sub(component_index)
            component_dofs = fem.locate_dofs_topological(
                subspace,
                mesh.topology.dim - 1,
                facets,
            )

            local_reaction = float(
                np.sum(residual.getValues(component_dofs.tolist()))
            )
            return float(
                self.formulation.mesh.comm.allreduce(
                    local_reaction,
                    op=MPI.SUM,
                )
            )
        finally:
            residual.destroy()

    def _append_reaction_history(
        self,
        displacement: fem.Function,
        step: int,
        time: float,
    ) -> None:
        """Append reactions for the configured physical participants."""
        if not self.reactions:
            return

        for reaction_definition in self.reactions:
            reaction = compute_participant_reaction(
                formulation=self.formulation,
                displacement=displacement,
                participant=reaction_definition.participant,
                component=reaction_definition.component,
                boundary=self.boundary,
                constraint_rows=self.constraint_rows,
                constraint_multipliers=self.constraint_multipliers,
            )
            self.reaction_history.append(
                {
                    "name": reaction_definition.name,
                    "step": step,
                    "time": time,
                    "reaction": reaction,
                }
            )

    def create_initial_state(self) -> NonlinearState:
        """Create the initial displacement and constraint-multiplier state."""
        displacement = fem.Function(self.formulation.function_space)
        displacement.x.array[:] = 0.0
        displacement.x.scatter_forward()

        return NonlinearState(
            displacement=displacement,
            constraint_multipliers=np.zeros(len(self.constraints), dtype=float),
        )

    def solve(self, state: NonlinearState) -> NonlinearState:
        """Solve from an accepted state and return an updated state.

        The supplied state is never modified. All Newton updates are applied
        to an independent working copy, which is returned only on convergence.
        """
        if not isinstance(state, NonlinearState):
            raise TypeError("state must be a NonlinearState.")

        if state.constraint_multipliers.shape != (len(self.constraints),):
            raise ValueError(
                "The state must contain one constraint multiplier per "
                f"constraint; expected {len(self.constraints)}, got "
                f"{state.constraint_multipliers.size}."
            )

        comm = self.formulation.mesh.comm
        if self.constraints and comm.size != 1:
            raise NotImplementedError(
                "Constrained nonlinear Newton currently supports "
                "serial communicators only."
            )

        working_state = state.copy()
        displacement = working_state.displacement
        multipliers = working_state.constraint_multipliers.copy()

        correction = fem.Function(self.formulation.function_space)
        self.reaction_history = []

        self._initialize_state(displacement)
        self._check_deformation(displacement, iteration=0)
        self._append_reaction_history(displacement, step=0, time=0.0)

        homogeneous_bcs = self._create_homogeneous_boundary_conditions()

        for row in self.constraint_rows:
            row.destroy()
        constraint_rows = self._assemble_constraint_rows()
        self.constraint_rows = constraint_rows

        ksp = PETSc.KSP().create(comm)
        ksp.setType(PETSc.KSP.Type.PREONLY)
        ksp.getPC().setType(PETSc.PC.Type.LU)

        residual_vector = None
        try:
            residual_vector = self._assemble_residual(
                fem.form(self.formulation.residual_form(displacement)),
                homogeneous_bcs,
            )

            if constraint_rows:
                initial_norm = self._combined_residual_norm(
                    residual_vector, constraint_rows, displacement, multipliers
                )
            else:
                initial_norm = residual_vector.norm()

            self.residual_norm = initial_norm
            self.iterations = 0
            self.converged = initial_norm <= self.absolute_tolerance

            tolerance = max(
                self.absolute_tolerance,
                self.relative_tolerance * initial_norm,
            )
            print(
                f"Newton initial residual: {initial_norm:.6e}, "
                f"effective tolerance: {tolerance:.6e}"
            )

            for iteration in range(1, self.maximum_iterations + 1):
                if self.converged:
                    break

                if iteration > 1:
                    residual_vector.destroy()
                    residual_vector = self._assemble_residual(
                        fem.form(self.formulation.residual_form(displacement)),
                        homogeneous_bcs,
                    )

                if constraint_rows:
                    self.residual_norm = self._combined_residual_norm(
                        residual_vector, constraint_rows, displacement, multipliers
                    )
                else:
                    self.residual_norm = residual_vector.norm()

                if self.residual_norm <= tolerance:
                    self.converged = True
                    break

                jacobian = self._assemble_jacobian(
                    fem.form(self.formulation.jacobian_form(displacement)),
                    homogeneous_bcs,
                )

                rhs = None
                augmented_matrix = None
                solution = None
                try:
                    if constraint_rows:
                        augmented_matrix = self._create_augmented_matrix(
                            jacobian, constraint_rows, homogeneous_bcs
                        )
                        rhs = self._create_augmented_rhs(
                            augmented_matrix,
                            residual_vector,
                            constraint_rows,
                            displacement,
                            multipliers,
                        )
                        solution, _ = augmented_matrix.createVecs()
                        solution.set(0.0)

                        self._solve_linear_system(
                            ksp, augmented_matrix, rhs, solution
                        )

                        multiplier_increment = self._extract_augmented_increment(
                            solution, correction, len(constraint_rows)
                        )
                        multipliers += multiplier_increment
                    else:
                        rhs = residual_vector.copy()
                        rhs.scale(-1.0)

                        correction.x.array[:] = 0.0
                        correction.x.scatter_forward()

                        self._solve_linear_system(
                            ksp, jacobian, rhs, correction.x.petsc_vec
                        )
                        correction.x.scatter_forward()

                    displacement.x.array[:] += correction.x.array
                    displacement.x.scatter_forward()
                    self.iterations = iteration
                    self._check_deformation(displacement, iteration=iteration)

                finally:
                    if solution is not None:
                        solution.destroy()
                    if rhs is not None:
                        rhs.destroy()
                    if augmented_matrix is not None:
                        augmented_matrix.destroy()
                    jacobian.destroy()

            if not self.converged:
                residual_vector.destroy()
                residual_vector = self._assemble_residual(
                    fem.form(self.formulation.residual_form(displacement)),
                    homogeneous_bcs,
                )

                if constraint_rows:
                    self.residual_norm = self._combined_residual_norm(
                        residual_vector, constraint_rows, displacement, multipliers
                    )
                else:
                    self.residual_norm = residual_vector.norm()

                self.converged = self.residual_norm <= tolerance

        finally:
            if residual_vector is not None:
                residual_vector.destroy()
            ksp.destroy()

        if not self.converged:
            raise RuntimeError(
                "Newton solver did not converge after "
                f"{self.iterations} iterations. "
                f"Residual norm: {self.residual_norm:.6e}."
            )

        working_state.constraint_multipliers[:] = multipliers
        self.constraint_multipliers = multipliers.copy()

        self._append_reaction_history(displacement, step=1, time=1.0)
        return working_state
