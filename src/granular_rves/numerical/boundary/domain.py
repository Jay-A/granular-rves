"""Resolution of global domain-boundary identifiers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from dolfinx import mesh as dmesh


_DOMAIN_BOUNDARIES = {
    "domain_boundary",
    "domain_boundary_xp",
    "domain_boundary_xm",
    "domain_boundary_yp",
    "domain_boundary_ym",
    "domain_boundary_zp",
    "domain_boundary_zm",
}

_AXIS_INDEX = {"x": 0, "y": 1, "z": 2}


@dataclass(frozen=True)
class DomainBoundaryFacets:
    """Owned exterior facets and outward normals for a domain boundary.

    Attributes
    ----------
    name
        Global domain-boundary identifier.
    facets
        Indices of selected owned exterior facets.
    normals
        Outward unit normal for each selected facet, in matching order.
    """

    name: str
    facets: np.ndarray
    normals: np.ndarray


def resolve_domain_boundary_facets(
    mesh_data,
    boundary_name: str,
) -> DomainBoundaryFacets:
    """Resolve a global domain-boundary identifier to exterior facets.

    Directional boundaries are classified by the dominant Cartesian
    component of each outward unit normal. For example, ``zm`` selects
    facets whose outward normal has a negative dominant z component.

    Parameters
    ----------
    mesh_data
        DOLFINx mesh data providing ``mesh``.
    boundary_name
        One of ``domain_boundary``, ``domain_boundary_xp``,
        ``domain_boundary_xm``, ``domain_boundary_yp``,
        ``domain_boundary_ym``, ``domain_boundary_zp``, or
        ``domain_boundary_zm``.

    Returns
    -------
    DomainBoundaryFacets
        Selected owned facets and their outward unit normals.

    Notes
    -----
    This initial implementation supports three-dimensional meshes with
    linear tetrahedral geometry. The exterior-facet query is collective:
    all MPI ranks must call this function.
    """
    if boundary_name not in _DOMAIN_BOUNDARIES:
        available = ", ".join(sorted(_DOMAIN_BOUNDARIES))
        raise ValueError(
            f"Unknown domain boundary {boundary_name!r}. "
            f"Available boundaries: {available}"
        )

    mesh = mesh_data.mesh

    if mesh.topology.dim != 3:
        raise NotImplementedError(
            "Domain-boundary resolution currently supports 3D meshes only."
        )

    if mesh.geometry.cmaps[0].degree != 1:
        raise NotImplementedError(
            "Domain-boundary resolution currently supports "
            "linear geometry only."
        )

    facet_dim = mesh.topology.dim - 1
    exterior_facets = dmesh.exterior_facet_indices(mesh.topology)

    mesh.topology.create_connectivity(facet_dim, mesh.topology.dim)
    facet_to_cell = mesh.topology.connectivity(facet_dim, mesh.topology.dim)

    facet_geometry = dmesh.entities_to_geometry(
        mesh,
        facet_dim,
        exterior_facets,
    )

    if facet_geometry.shape[1] != 3:
        raise NotImplementedError(
            "Expected three geometry nodes per linear triangular facet."
        )

    facet_coordinates = mesh.geometry.x[facet_geometry, :3]
    facet_centres = np.mean(facet_coordinates, axis=1)

    edge_a = facet_coordinates[:, 1, :] - facet_coordinates[:, 0, :]
    edge_b = facet_coordinates[:, 2, :] - facet_coordinates[:, 0, :]
    normals = np.cross(edge_a, edge_b)

    normal_lengths = np.linalg.norm(normals, axis=1)
    if np.any(normal_lengths <= np.finfo(float).eps):
        raise ValueError("Degenerate exterior facet encountered.")

    normals /= normal_lengths[:, None]

    cell_centres = np.empty_like(facet_centres)

    for index, facet in enumerate(exterior_facets):
        adjacent_cells = facet_to_cell.links(int(facet))

        if len(adjacent_cells) != 1:
            raise RuntimeError(
                "An owned exterior facet must have exactly one "
                "locally adjacent cell."
            )

        cell = int(adjacent_cells[0])
        cell_geometry = mesh.geometry.dofmaps[0][cell]

        if len(cell_geometry) != 4:
            raise NotImplementedError(
                "Expected four geometry nodes per linear tetrahedral cell."
            )

        cell_centres[index] = np.mean(
            mesh.geometry.x[cell_geometry, :3],
            axis=0,
        )

    outward_vectors = facet_centres - cell_centres
    orientation = np.einsum("ij,ij->i", normals, outward_vectors)

    normals[orientation < 0.0] *= -1.0

    if boundary_name != "domain_boundary":
        axis = _AXIS_INDEX[boundary_name[-2]]
        sign = 1.0 if boundary_name[-1] == "p" else -1.0

        dominant_axes = np.argmax(np.abs(normals), axis=1)
        selected = (
            (dominant_axes == axis)
            & (np.sign(normals[:, axis]) == sign)
        )

        exterior_facets = exterior_facets[selected]
        normals = normals[selected]

    if exterior_facets.size == 0:
        raise ValueError(
            f"Domain boundary {boundary_name!r} contains no facets."
        )

    return DomainBoundaryFacets(
        name=boundary_name,
        facets=np.asarray(exterior_facets, dtype=np.int32),
        normals=normals,
    )
