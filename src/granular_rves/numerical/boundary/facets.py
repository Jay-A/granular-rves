"""Resolution of named local geometry regions to mesh facets."""

from __future__ import annotations

from typing import Any


def resolve_region_facets(
    mesh_data: Any,
    region_name: str,
) -> tuple[Any, Any]:
    """Resolve a body's local region name to tagged boundary facets."""
    if not isinstance(region_name, str) or not region_name:
        raise ValueError("region_name must be a non-empty string.")

    physical_groups = mesh_data.physical_groups
    try:
        physical_group = physical_groups[region_name]
    except KeyError:
        raise ValueError(
            f"Region {region_name!r} is not present in the mesh physical groups."
        ) from None

    expected_dimension = mesh_data.mesh.topology.dim - 1
    if physical_group.dim != expected_dimension:
        raise ValueError(
            f"Region {region_name!r} has dimension {physical_group.dim}; "
            f"expected boundary dimension {expected_dimension}."
        )

    facets = mesh_data.facet_tags.find(physical_group.tag)
    if facets.size == 0:
        raise ValueError(
            f"No mesh facets are associated with region {region_name!r}."
        )

    return physical_group, facets
