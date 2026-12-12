"""Construction of UFL measures on named problem boundaries.

This module resolves problem-level boundary definitions through the mesh
physical groups and constructs UFL boundary measures for numerical
formulations that require integration over a specific boundary.
"""

from __future__ import annotations

from typing import Any

import ufl

from granular_rves.numerical.boundary.facets import resolve_boundary_facets
from granular_rves.problem.definition import BoundaryConditionDefinition


def create_boundary_measure(
    mesh_data: Any,
    boundary: BoundaryConditionDefinition,
    boundary_name: str,
) -> ufl.Measure:
    """Create a UFL boundary measure for a named problem boundary.

    The problem boundary name is resolved through the generic boundary
    registry and mesh physical groups.

    Parameters
    ----------
    mesh_data
        DOLFINx mesh data returned by the mesh-generation layer.
    boundary
        Problem-level boundary definitions.
    boundary_name
        Name of the problem boundary on which the measure is defined.

    Returns
    -------
    ufl.Measure
        Boundary measure restricted to the requested problem boundary.

    Raises
    ------
    ValueError
        If the requested problem boundary cannot be resolved to tagged
        boundary facets.
    """
    physical_group, _ = resolve_boundary_facets(
        mesh_data,
        boundary,
        boundary_name,
    )

    return ufl.Measure(
        "ds",
        domain=mesh_data.mesh,
        subdomain_data=mesh_data.facet_tags,
        subdomain_id=physical_group.tag,
    )
