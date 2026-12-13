"""Construction of numerical Dirichlet boundary conditions."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np
from dolfinx import default_scalar_type, fem

from granular_rves.numerical.boundary.facets import resolve_region_facets
from granular_rves.problem.definition import BoundaryConditionDefinition

_COMPONENT_INDICES = {
    "x": 0,
    "y": 1,
    "z": 2,
}


def locate_dirichlet_dofs(
    mesh_data: Any,
    function_space: fem.FunctionSpace,
    region_name: str,
    component_name: str,
) -> list[tuple[str, np.ndarray]]:
    """Locate displacement DOFs on a body's local geometry region."""
    _, facets = resolve_region_facets(mesh_data, region_name)
    mesh = mesh_data.mesh

    try:
        component = _COMPONENT_INDICES[component_name]
    except KeyError:
        raise ValueError(
            f"Unknown displacement component {component_name!r}. "
            f"Expected one of {tuple(_COMPONENT_INDICES)}."
        ) from None

    if component >= mesh.geometry.dim:
        raise ValueError(
            f"Displacement component {component_name!r} is not available "
            f"on a {mesh.geometry.dim}D mesh."
        )

    subspace = function_space.sub(component)
    dofs = fem.locate_dofs_topological(
        subspace,
        mesh.topology.dim - 1,
        facets,
    )

    return [(component_name, np.asarray(dofs, dtype=np.int32))]


def create_dirichlet_bcs(
    mesh_data: Any,
    function_space: fem.FunctionSpace,
    boundary_conditions: Iterable[BoundaryConditionDefinition],
    values: Mapping[str, float] | None = None,
    value_functions: dict[str, Any] | None = None,
) -> list[Any]:
    """Create DOLFINx Dirichlet conditions for one body's mesh.

    ``values`` supplies current values for displacement conditions whose
    declared value is ``None``. Both ``values`` and ``value_functions`` are
    keyed by the body's local region name.
    """
    if values is None:
        values = {}

    mesh = mesh_data.mesh
    bcs: list[Any] = []

    for definition in boundary_conditions:
        if not isinstance(definition, BoundaryConditionDefinition):
            raise TypeError(
                "boundary_conditions must contain "
                "BoundaryConditionDefinition instances."
            )

        if definition.type != "displacement":
            raise ValueError(
                f"Unsupported Dirichlet boundary-condition type "
                f"{definition.type!r}."
            )

        region_name = definition.region
        parameters = definition.parameters
        component_name = parameters.get("component")
        if not isinstance(component_name, str):
            raise ValueError(
                f"Displacement condition on region {region_name!r} "
                "requires a string 'component' parameter."
            )

        located = locate_dirichlet_dofs(
            mesh_data,
            function_space,
            region_name,
            component_name,
        )
        _, dofs = located[0]
        component = _COMPONENT_INDICES[component_name]
        subspace = function_space.sub(component)

        declared_value = parameters.get("value")
        if declared_value is None:
            try:
                value = values[region_name]
            except KeyError:
                raise ValueError(
                    "No current value was supplied for "
                    f"loading-controlled region {region_name!r}."
                ) from None
        else:
            value = declared_value

        value_function = fem.Constant(
            mesh,
            default_scalar_type(value),
        )

        if value_functions is not None:
            value_functions[region_name] = value_function

        bcs.append(
            fem.dirichletbc(
                value_function,
                dofs,
                subspace,
            )
        )

    return bcs
