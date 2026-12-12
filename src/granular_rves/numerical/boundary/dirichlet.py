"""Construction of numerical Dirichlet boundary conditions.

This module translates problem-level Dirichlet boundary definitions into
DOLFINx boundary-condition objects.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from dolfinx import default_scalar_type, fem

from granular_rves.numerical.boundary.facets import resolve_boundary_facets
from granular_rves.problem.definition import BoundaryConditionDefinition

_COMPONENT_INDICES = {
    "x": 0,
    "y": 1,
    "z": 2,
}


def locate_dirichlet_dofs(
    mesh_data: Any,
    function_space: fem.FunctionSpace,
    boundary: BoundaryConditionDefinition,
    boundary_name: str,
) -> list[tuple[str, np.ndarray]]:
    """Locate displacement DOFs prescribed on a named boundary.

    Parameters
    ----------
    mesh_data
        DOLFINx mesh data associated with the finite-element mesh.
    function_space
        Vector-valued displacement function space.
    boundary
        Problem-level boundary and Dirichlet definitions.
    boundary_name
        Name of the problem boundary.

    Returns
    -------
    list[tuple[str, numpy.ndarray]]
        Pairs containing the constrained displacement component and the
        corresponding unrolled DOF indices.
    """
    if boundary_name not in boundary.dirichlet:
        raise ValueError(
            f"Boundary {boundary_name!r} has no Dirichlet definition."
        )

    definition = boundary.dirichlet[boundary_name]
    physical_group, facets = resolve_boundary_facets(
        mesh_data,
        boundary,
        boundary_name,
    )
    mesh = mesh_data.mesh

    try:
        component = _COMPONENT_INDICES[definition.component]
    except KeyError as exc:
        raise ValueError(
            f"Unknown displacement component "
            f"{definition.component!r} for Dirichlet boundary "
            f"{boundary_name!r}. Expected one of "
            f"{tuple(_COMPONENT_INDICES)}."
        ) from exc

    if component >= mesh.geometry.dim:
        raise ValueError(
            f"Displacement component {definition.component!r} is "
            f"not available on a {mesh.geometry.dim}D mesh."
        )

    subspace = function_space.sub(component)

    dofs = fem.locate_dofs_topological(
        subspace,
        mesh.topology.dim - 1,
        facets,
    )

    return [
        (
            definition.component,
            np.asarray(dofs, dtype=np.int32),
        ),
    ]


def create_dirichlet_bcs(
    mesh_data: Any,
    function_space: fem.FunctionSpace,
    boundary: BoundaryConditionDefinition,
    values: Mapping[str, float] | None = None,
    loading: Any = None,
    value_functions: dict[str, Any] | None = None,
) -> list[Any]:
    """Create DOLFINx Dirichlet boundary conditions.

    Problem-level Dirichlet definitions identify named problem boundaries
    and displacement components. Boundary names are resolved to tagged
    mesh facets by the shared numerical boundary resolver.

    Parameters
    ----------
    mesh_data
        DOLFINx mesh data returned by the mesh-generation layer.
    function_space
        Vector-valued DOLFINx function space on ``mesh_data.mesh``.
    boundary
        Problem-level boundary and Dirichlet-condition definitions.
    values
        Current values for loading-controlled constraints. Keys are
        problem boundary names. A value is required only when the
        corresponding Dirichlet definition has ``value=None``.
    loading
        Optional displacement loading definition, treated as a
        prescribed Dirichlet condition.
    value_functions
        Optional dictionary populated with mutable DOLFINx constants
        for the prescribed boundary values.

    Returns
    -------
    list
        DOLFINx Dirichlet boundary-condition objects.

    Raises
    ------
    ValueError
        If a referenced problem boundary or geometry face is missing,
        a physical group has the wrong dimension, a displacement
        component is invalid, a loading-controlled value is missing,
        or no facets are associated with a boundary.
    """
    if values is None:
        values = {}

    mesh = mesh_data.mesh
    bcs: list[Any] = []

    definitions = dict(boundary.dirichlet)

    # A displacement loading is also a prescribed Dirichlet condition.
    # Add it when it is not already declared in boundary.dirichlet.
    if (
        loading is not None
        and loading.boundary is not None
        and loading.boundary not in definitions
    ):
        definitions[loading.boundary] = loading

    for boundary_name, definition in definitions.items():
        _, facets = resolve_boundary_facets(
            mesh_data,
            boundary,
            boundary_name,
        )

        try:
            component = _COMPONENT_INDICES[definition.component]
        except KeyError as exc:
            raise ValueError(
                f"Unknown displacement component "
                f"{definition.component!r} for Dirichlet boundary "
                f"{boundary_name!r}. Expected one of "
                f"{tuple(_COMPONENT_INDICES)}."
            ) from exc

        if component >= mesh.geometry.dim:
            raise ValueError(
                f"Displacement component {definition.component!r} is "
                f"not available on a {mesh.geometry.dim}D mesh."
            )

        if definition.value is None:
            try:
                value = values[boundary_name]
            except KeyError as exc:
                raise ValueError(
                    "No current value was supplied for "
                    f"loading-controlled Dirichlet boundary "
                    f"{boundary_name!r}."
                ) from exc
        else:
            value = definition.value

        subspace = function_space.sub(component)

        dofs = fem.locate_dofs_topological(
            subspace,
            mesh.topology.dim - 1,
            facets,
        )

        value_function = fem.Constant(
            mesh,
            default_scalar_type(value),
        )

        if value_functions is not None:
            value_functions[boundary_name] = value_function

        bcs.append(
            fem.dirichletbc(
                value_function,
                dofs,
                subspace,
            )
        )

    return bcs
