"""Construction of UFL measures on named local geometry regions."""

from __future__ import annotations

from typing import Any

import ufl

from granular_rves.numerical.boundary.facets import resolve_region_facets


def create_boundary_measure(
    mesh_data: Any,
    region_name: str,
) -> ufl.Measure:
    """Create a UFL boundary measure on a body's named local region."""
    physical_group, _ = resolve_region_facets(mesh_data, region_name)

    return ufl.Measure(
        "ds",
        domain=mesh_data.mesh,
        subdomain_data=mesh_data.facet_tags,
        subdomain_id=physical_group.tag,
    )
