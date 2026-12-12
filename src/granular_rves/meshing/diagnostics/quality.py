"""Geometric quality diagnostics for finite-element meshes."""

from dataclasses import dataclass

import numpy as np
from mpi4py import MPI
from dolfinx import mesh as dmesh


@dataclass(frozen=True)
class MeshQualityReport:
    """Summary of tetrahedral edge-length ratios."""

    minimum_edge_ratio: float
    maximum_edge_ratio: float
    mean_edge_ratio: float
    elements_over_threshold: int
    invalid_element_count: int
    element_count: int
    warning_threshold: float


def analyze_mesh_quality(
    mesh,
    warning_threshold: float = 5.0,
) -> MeshQualityReport:
    """Measure max(edge length) / min(edge length) for linear tetrahedra.

    This is a simple screening metric, not a complete tetrahedral quality
    measure. Curved and non-tetrahedral meshes are not supported yet.
    """
    if not np.isfinite(warning_threshold) or warning_threshold <= 0.0:
        raise ValueError("warning_threshold must be finite and positive")

    if mesh.topology.cell_type != dmesh.CellType.tetrahedron:
        raise NotImplementedError(
            "Mesh quality diagnostics currently support tetrahedra only"
        )

    if mesh.geometry.cmaps[0].degree != 1:
        raise NotImplementedError(
            "Mesh quality diagnostics currently support linear geometry only"
        )

    cell_count = mesh.topology.index_map(mesh.topology.dim).size_local
    owned_cells = np.arange(cell_count, dtype=np.int32)

    geometry_dofs = dmesh.entities_to_geometry(
        mesh,
        mesh.topology.dim,
        owned_cells,
    )

    if geometry_dofs.shape[1] != 4:
        raise NotImplementedError(
            "Expected four geometry nodes per linear tetrahedron"
        )

    coordinates = mesh.geometry.x[geometry_dofs, :3]

    edge_pairs = (
        (0, 1),
        (0, 2),
        (0, 3),
        (1, 2),
        (1, 3),
        (2, 3),
    )
    edge_lengths = np.stack(
        [
            np.linalg.norm(
                coordinates[:, first, :] - coordinates[:, second, :],
                axis=1,
            )
            for first, second in edge_pairs
        ],
        axis=1,
    )

    with np.errstate(divide="ignore", invalid="ignore"):
        edge_ratios = np.max(edge_lengths, axis=1) / np.min(
            edge_lengths, axis=1
        )

    finite_ratios = edge_ratios[np.isfinite(edge_ratios)]

    local_element_count = int(edge_ratios.size)
    local_invalid_count = int(np.count_nonzero(~np.isfinite(edge_ratios)))
    local_over_threshold = int(
        np.count_nonzero(edge_ratios > warning_threshold)
    )
    local_finite_count = int(finite_ratios.size)
    local_sum = float(np.sum(finite_ratios))

    local_minimum = (
        float(np.min(edge_ratios)) if local_element_count else np.inf
    )
    local_maximum = (
        float(np.max(edge_ratios)) if local_element_count else -np.inf
    )

    comm = mesh.comm
    element_count = comm.allreduce(local_element_count, op=MPI.SUM)
    invalid_count = comm.allreduce(local_invalid_count, op=MPI.SUM)
    over_threshold = comm.allreduce(local_over_threshold, op=MPI.SUM)
    finite_count = comm.allreduce(local_finite_count, op=MPI.SUM)
    total_sum = comm.allreduce(local_sum, op=MPI.SUM)

    minimum_ratio = comm.allreduce(local_minimum, op=MPI.MIN)
    maximum_ratio = comm.allreduce(local_maximum, op=MPI.MAX)

    if element_count == 0:
        minimum_ratio = float("nan")
        maximum_ratio = float("nan")

    mean_ratio = total_sum / finite_count if finite_count else float("nan")

    return MeshQualityReport(
        minimum_edge_ratio=float(minimum_ratio),
        maximum_edge_ratio=float(maximum_ratio),
        mean_edge_ratio=float(mean_ratio),
        elements_over_threshold=int(over_threshold),
        invalid_element_count=int(invalid_count),
        element_count=int(element_count),
        warning_threshold=float(warning_threshold),
    )
