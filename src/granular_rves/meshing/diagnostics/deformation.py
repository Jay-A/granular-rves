"""Diagnostics for deformation fields on finite-element meshes."""

from dataclasses import dataclass

import basix
import numpy as np
import ufl
from mpi4py import MPI
from granular_rves.numerical.expressions import create_compatible_expression


@dataclass(frozen=True)
class DeformationReport:
    """Summary of the deformation Jacobian sampled at quadrature points."""

    minimum_j: float
    maximum_j: float
    nonpositive_count: int
    nonfinite_count: int
    quadrature_point_count: int
    minimum_cell: int | None
    minimum_quadrature_point: int | None
    minimum_point: tuple[float, ...] | None
    invalid_cell_count: int

    @property
    def valid(self) -> bool:
        """Whether every sampled Jacobian is finite and positive."""
        return self.nonfinite_count == 0 and self.nonpositive_count == 0


def analyze_deformation(mesh, displacement, quadrature_degree=4):
    """Analyze the deformation Jacobian at cell quadrature points."""
    if quadrature_degree < 1:
        raise ValueError("quadrature_degree must be at least 1.")

    dimension = displacement.ufl_shape[0]
    F = ufl.Identity(dimension) + ufl.grad(displacement)
    jacobian = ufl.det(F)

    points, _ = basix.make_quadrature(
        mesh.basix_cell(), degree=quadrature_degree
    )
    expression = create_compatible_expression(
        jacobian, points, mesh.comm
    )

    cell_count = mesh.topology.index_map(mesh.topology.dim).size_local
    owned_cells = np.arange(cell_count, dtype=np.int32)

    # Keep cell and quadrature-point indices instead of flattening.
    values = expression.eval(mesh, owned_cells)
    values = values.reshape(cell_count, points.shape[0])

    finite = np.isfinite(values)
    invalid_cells = np.any(~finite | (values <= 0.0), axis=1)

    local_nonfinite = int(np.count_nonzero(~finite))
    local_nonpositive = int(np.count_nonzero(finite & (values <= 0.0)))
    local_invalid_cells = int(np.count_nonzero(invalid_cells))
    local_finite_count = int(np.count_nonzero(finite))
    local_point_count = int(values.size)

    comm = mesh.comm
    index_map = mesh.topology.index_map(mesh.topology.dim)
    global_cells = index_map.local_to_global(owned_cells)

    # Find this rank's minimum finite J and its cell/quadrature indices.
    candidate = None
    if local_finite_count:
        safe_values = np.where(finite, values, np.inf)
        flat_index = int(np.argmin(safe_values))
        local_cell, quadrature_index = np.unravel_index(
            flat_index, values.shape
        )
        candidate = (
            float(values[local_cell, quadrature_index]),
            int(global_cells[local_cell]),
            int(quadrature_index),
            int(comm.rank),
            int(local_cell),
        )

    candidates = [
        item for item in comm.allgather(candidate) if item is not None
    ]

    nonfinite_count = comm.allreduce(local_nonfinite, op=MPI.SUM)
    nonpositive_count = comm.allreduce(local_nonpositive, op=MPI.SUM)
    invalid_cell_count = comm.allreduce(local_invalid_cells, op=MPI.SUM)
    finite_count = comm.allreduce(local_finite_count, op=MPI.SUM)
    point_count = comm.allreduce(local_point_count, op=MPI.SUM)

    if candidates:
        # Deterministic tie-breaking across ranks.
        minimum = min(candidates, key=lambda item: item[:4])
        minimum_j = minimum[0]
        minimum_cell = minimum[1]
        minimum_quadrature_point = minimum[2]
    else:
        minimum_j = float("nan")
        minimum_cell = None
        minimum_quadrature_point = None

    local_maximum = (
        float(np.max(values[finite])) if local_finite_count else -np.inf
    )
    maximum_j = comm.allreduce(local_maximum, op=MPI.MAX)

    minimum_point = None

    # Evaluate physical coordinates only if an invalid sample exists.
    if invalid_cell_count > 0 and candidates:
        coordinate_expression = create_compatible_expression(
            ufl.SpatialCoordinate(mesh), points, comm
        )

        winning_rank = minimum[3]
        if comm.rank == winning_rank:
            local_cell = minimum[4]
            coordinate_values = coordinate_expression.eval(
                mesh, np.array([local_cell], dtype=np.int32)
            )
            minimum_point = tuple(
                float(value)
                for value in coordinate_values[
                    0, minimum_quadrature_point, :
                ]
            )

        gathered_points = comm.allgather(minimum_point)
        minimum_point = next(
            (point for point in gathered_points if point is not None),
            None,
        )

    return DeformationReport(
        minimum_j=minimum_j,
        maximum_j=maximum_j,
        nonpositive_count=nonpositive_count,
        nonfinite_count=nonfinite_count,
        quadrature_point_count=point_count,
        minimum_cell=minimum_cell,
        minimum_quadrature_point=minimum_quadrature_point,
        minimum_point=minimum_point,
        invalid_cell_count=invalid_cell_count,
    )
