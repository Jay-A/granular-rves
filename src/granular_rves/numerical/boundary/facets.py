"""Resolution of named problem boundaries to mesh facets."""

from __future__ import annotations

from typing import Any

import numpy as np

from granular_rves.problem.definition import BoundaryConditionDefinition


def resolve_boundary_facets(
    mesh_data: Any,
    boundary: BoundaryConditionDefinition,
    boundary_name: str,
) -> tuple[Any, np.ndarray]:
    """Resolve a named problem boundary to its physical group and facets.

    Parameters
    ----------
    mesh_data
        Mesh data providing ``mesh``, ``facet_tags``, and
        ``physical_groups``.
    boundary
        Problem-level boundary definitions.
    boundary_name
        Name of the boundary in the problem boundary registry.

    Returns
    -------
    tuple
        The resolved physical-group definition and its tagged facet
        indices.

    Raises
    ------
    ValueError
        If the boundary is undeclared, its geometry face is unavailable,
        the physical group has the wrong dimension, or no facets are
        tagged for it.
    """
    try:
        problem_boundary = boundary.boundaries[boundary_name]
    except KeyError as exc:
        raise ValueError(
            f"Problem boundary {boundary_name!r} is not declared "
            "in the boundary registry."
        ) from exc

    geometry_face = problem_boundary.face
    mesh = mesh_data.mesh
    facet_tags = mesh_data.facet_tags
    physical_groups = mesh_data.physical_groups

    try:
        physical_group = physical_groups[geometry_face]
    except KeyError as exc:
        raise ValueError(
            f"Geometry face {geometry_face!r}, associated with "
            f"problem boundary {boundary_name!r}, is not present "
            "in the mesh physical groups."
        ) from exc

    expected_dimension = mesh.topology.dim - 1

    if physical_group.dim != expected_dimension:
        raise ValueError(
            f"Geometry face {geometry_face!r}, associated with "
            f"problem boundary {boundary_name!r}, has geometric "
            f"dimension {physical_group.dim}, but boundary facets "
            f"have dimension {expected_dimension}."
        )

    facets = facet_tags.find(physical_group.tag)

    if facets.size == 0:
        raise ValueError(
            f"Geometry face {geometry_face!r}, associated with "
            f"problem boundary {boundary_name!r}, has no tagged "
            "facets."
        )

    return physical_group, facets
