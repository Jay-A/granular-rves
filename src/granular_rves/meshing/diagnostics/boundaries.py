"""Diagnostics for named, tagged boundary facets."""

from dataclasses import dataclass

import numpy as np
from mpi4py import MPI
from dolfinx import mesh as dmesh


@dataclass(frozen=True)
class BoundaryReport:
    """Geometric summary of a tagged boundary."""

    name: str
    facet_count: int
    vertex_count: int
    minimum_facet_area: float
    maximum_facet_area: float
    mean_facet_area: float


def analyze_boundary(
    mesh,
    facet_tags,
    physical_groups,
    boundary_name: str,
) -> BoundaryReport:
    """Measure the area and discretization of a tagged 3D boundary.

    Supports linear triangular facets on a three-dimensional mesh.
    Facet counts include owned facets only; vertex counts are globally unique.
    """
    if boundary_name not in physical_groups:
        available = ", ".join(sorted(physical_groups))
        raise KeyError(
            f"Unknown boundary {boundary_name!r}. Available groups: {available}"
        )

    if facet_tags is None:
        raise ValueError("facet_tags must not be None")

    if mesh.topology.dim != 3:
        raise NotImplementedError(
            "Boundary diagnostics currently support 3D meshes only"
        )

    group = physical_groups[boundary_name]
    facet_dim = mesh.topology.dim - 1

    if group.dim != facet_dim:
        raise ValueError(
            f"Physical group {boundary_name!r} has dimension {group.dim}; "
            f"expected boundary dimension {facet_dim}"
        )

    if mesh.geometry.cmaps[0].degree != 1:
        raise NotImplementedError(
            "Boundary diagnostics currently support linear geometry only"
        )

    tagged_facets = np.asarray(
        facet_tags.find(group.tag),
        dtype=np.int32,
    )
    owned_facet_count = mesh.topology.index_map(facet_dim).size_local
    facets = tagged_facets[tagged_facets < owned_facet_count]

    mesh.topology.create_connectivity(facet_dim, mesh.topology.dim)

    geometry_dofs = dmesh.entities_to_geometry(
        mesh,
        facet_dim,
        facets,
    )

    if geometry_dofs.shape[1] != 3:
        raise NotImplementedError(
            "Expected three geometry nodes per linear triangular facet"
        )

    coordinates = mesh.geometry.x[geometry_dofs, :3]
    edge_a = coordinates[:, 1, :] - coordinates[:, 0, :]
    edge_b = coordinates[:, 2, :] - coordinates[:, 0, :]
    areas = 0.5 * np.linalg.norm(np.cross(edge_a, edge_b), axis=1)

    local_facet_count = int(facets.size)
    local_area_sum = float(np.sum(areas))
    local_minimum = float(np.min(areas)) if areas.size else np.inf
    local_maximum = float(np.max(areas)) if areas.size else -np.inf

    # Count unique global vertex IDs, avoiding duplicate shared vertices
    # across MPI partitions.
    mesh.topology.create_connectivity(facet_dim, 0)
    facet_to_vertex = mesh.topology.connectivity(facet_dim, 0)
    local_vertices = np.concatenate(
        [facet_to_vertex.links(int(facet)) for facet in facets]
    ) if facets.size else np.empty(0, dtype=np.int32)

    vertex_map = mesh.topology.index_map(0)
    global_vertex_ids = vertex_map.local_to_global(local_vertices)
    local_unique_vertices = np.unique(global_vertex_ids)
    gathered_vertices = mesh.comm.allgather(local_unique_vertices)
    if gathered_vertices:
        all_vertices = np.concatenate(gathered_vertices)
        global_vertex_count = int(np.unique(all_vertices).size)
    else:
        global_vertex_count = 0

    comm = mesh.comm
    facet_count = comm.allreduce(local_facet_count, op=MPI.SUM)
    total_area = comm.allreduce(local_area_sum, op=MPI.SUM)
    minimum_area = comm.allreduce(local_minimum, op=MPI.MIN)
    maximum_area = comm.allreduce(local_maximum, op=MPI.MAX)

    if facet_count == 0:
        minimum_area = float("nan")
        maximum_area = float("nan")
        mean_area = float("nan")
    else:
        mean_area = total_area / facet_count

    return BoundaryReport(
        name=boundary_name,
        facet_count=int(facet_count),
        vertex_count=global_vertex_count,
        minimum_facet_area=float(minimum_area),
        maximum_facet_area=float(maximum_area),
        mean_facet_area=float(mean_area),
    )
