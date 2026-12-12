"""Reaction-force response evaluation."""

from __future__ import annotations

from typing import Any

import numpy as np
from dolfinx import fem
from dolfinx.fem import petsc
from mpi4py import MPI
from petsc4py import PETSc

from granular_rves.numerical.boundary.dirichlet import locate_dirichlet_dofs


def assemble_physical_residual(
    formulation: Any,
    displacement: fem.Function,
    constraint_rows: list[PETSc.Vec] | None = None,
    constraint_multipliers: np.ndarray | None = None,
) -> PETSc.Vec:
    """Assemble the physical finite-element equilibrium residual.

    The unconstrained finite-element residual is

        r = K u - f.

    Global rigid-body Lagrange-multiplier forces are then added so that the
    returned vector represents the physical residual associated with the
    Dirichlet-constrained problem.

    Parameters
    ----------
    formulation
        Finite-element formulation providing the residual form.
    displacement
        Solved displacement field.
    constraint_rows
        Assembled displacement-space constraint rows.
    constraint_multipliers
        Solved Lagrange multipliers associated with ``constraint_rows``.

    Returns
    -------
    PETSc.Vec
        Physical displacement-space residual vector.
    """
    residual_form = fem.form(
        formulation.residual_form(displacement),
    )

    residual = petsc.assemble_vector(residual_form)

    residual.ghostUpdate(
        addv=PETSc.InsertMode.ADD_VALUES,
        mode=PETSc.ScatterMode.REVERSE,
    )

    if constraint_rows and constraint_multipliers is not None:
        if len(constraint_rows) != len(constraint_multipliers):
            raise ValueError(
                "Number of constraint rows must match number of "
                "constraint multipliers.",
            )

        for row, multiplier in zip(
            constraint_rows,
            constraint_multipliers,
        ):
            residual.axpy(
                float(multiplier),
                row,
            )

        residual.ghostUpdate(
            addv=PETSc.InsertMode.ADD_VALUES,
            mode=PETSc.ScatterMode.REVERSE,
        )

    return residual


def compute_discrete_reaction(
    formulation: Any,
    displacement: fem.Function,
    mesh_data: Any,
    boundary: Any,
    boundary_name: str,
    constraint_rows: list[PETSc.Vec] | None = None,
    constraint_multipliers: np.ndarray | None = None,
) -> np.ndarray:
    """Compute the resultant reaction on a named Dirichlet boundary.

    The reaction is obtained from the physical equilibrium residual evaluated
    at the prescribed displacement degrees of freedom associated with the
    requested physical boundary.

    The returned vector contains one global resultant force component for
    each spatial direction.

    Parameters
    ----------
    formulation
        Finite-element formulation providing the residual form.
    displacement
        Solved displacement field.
    mesh_data
        Mesh data associated with the finite-element problem.
    boundary
        Problem-level boundary definitions.
    boundary_name
        Name of the physical boundary on which the reaction is evaluated.
    constraint_rows
        Assembled displacement-space constraint rows.
    constraint_multipliers
        Solved Lagrange multipliers associated with ``constraint_rows``.

    Returns
    -------
    numpy.ndarray
        Three-component global reaction-force vector.
    """
    residual = assemble_physical_residual(
        formulation=formulation,
        displacement=displacement,
        constraint_rows=constraint_rows,
        constraint_multipliers=constraint_multipliers,
    )

    located_dofs = locate_dirichlet_dofs(
        mesh_data=mesh_data,
        function_space=formulation.function_space,
        boundary=boundary,
        boundary_name=boundary_name,
    )

    reaction = np.zeros(
        formulation.mesh.geometry.dim,
        dtype=float,
    )

    for component, dofs in located_dofs:
        component_index = {"x": 0, "y": 1, "z": 2}[component]

        subspace = formulation.function_space.sub(component_index)
        owned_size = subspace.dofmap.index_map.size_local

        owned_dofs = dofs[dofs < owned_size]

        if owned_dofs.size == 0:
            continue

        local_values = residual.getValues(
            owned_dofs.tolist(),
        )

        reaction[component_index] += np.sum(local_values)

    formulation.mesh.comm.Allreduce(
        MPI.IN_PLACE,
        reaction,
        op=MPI.SUM,
    )

    return reaction


def compute_participant_reaction(
    formulation: Any,
    displacement: fem.Function,
    participant: str,
    component: str,
    boundary: Any = None,
    constraint_rows: list[PETSc.Vec] | None = None,
    constraint_multipliers: np.ndarray | None = None,
) -> float:
    """Compute the force exerted by the deformable body on a participant.

    A participant may be an analytical rigid plane, identified by its
    contact-contribution participant name, or a qualified deformable
    boundary such as ``cylinder.top``.

    Rigid-plane reactions are integrated from the exact contact traction
    and Nanson surface Jacobian used by the variational contact contribution.
    Deformable-boundary reactions are obtained from the physical residual
    on the prescribed displacement degrees of freedom.
    """
    component_indices = {"x": 0, "y": 1, "z": 2}
    if component not in component_indices:
        raise ValueError(
            f"Unknown reaction component {component!r}. "
            f"Expected one of {tuple(component_indices)}."
        )

    component_index = component_indices[component]
    if component_index >= formulation.mesh.geometry.dim:
        raise ValueError(
            f"Reaction component {component!r} is not available "
            f"on a {formulation.mesh.geometry.dim}D mesh."
        )

    contact_contributions = [
        contribution
        for contribution in getattr(formulation, "contact_contributions", [])
        if contribution.participant == participant
    ]

    if len(contact_contributions) > 1:
        raise ValueError(
            f"Participant {participant!r} matches multiple contact "
            "contributions; reaction is ambiguous."
        )

    if contact_contributions:
        contribution = contact_contributions[0]
        deformation_gradient = formulation.kinematics.deformation_gradient(
            displacement,
        )
        reaction_forms = contribution.reaction_forms(
            displacement=displacement,
            deformation_gradient=deformation_gradient,
        )
        local_reaction = fem.assemble_scalar(
            fem.form(reaction_forms[component_index]),
        )
        return float(
            formulation.mesh.comm.allreduce(
                local_reaction,
                op=MPI.SUM,
            ),
        )

    if "." not in participant:
        raise ValueError(
            f"Participant {participant!r} is not a registered rigid-plane "
            "contact participant or a qualified deformable boundary."
        )

    _, separator, boundary_name = participant.partition(".")
    if not separator or not boundary_name:
        raise ValueError(
            f"Invalid deformable participant {participant!r}; expected "
            "a qualified name such as 'cylinder.top'."
        )

    if boundary is None or boundary_name not in boundary.boundaries:
        raise ValueError(
            f"Participant {participant!r} does not identify a declared "
            "deformable boundary."
        )

    reaction = compute_discrete_reaction(
        formulation=formulation,
        displacement=displacement,
        mesh_data=formulation.mesh_data,
        boundary=boundary,
        boundary_name=boundary_name,
        constraint_rows=constraint_rows,
        constraint_multipliers=constraint_multipliers,
    )
    return float(reaction[component_index])
