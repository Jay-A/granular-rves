import numpy as np
import pytest
from mpi4py import MPI
from dolfinx import fem, mesh

from granular_rves.meshing.diagnostics.deformation import analyze_deformation


def test_analyze_deformation_reports_affine_volume_change():
    domain = mesh.create_unit_cube(MPI.COMM_WORLD, 2, 2, 2)
    displacement_space = fem.functionspace(
        domain, ("Lagrange", 1, (3,))
    )
    displacement = fem.Function(displacement_space)

    # u = (0.1 * X, 0, 0), so F = diag(1.1, 1, 1) and J = 1.1.
    displacement.interpolate(
        lambda x: np.vstack(
            (
                0.1 * x[0],
                np.zeros_like(x[0]),
                np.zeros_like(x[0]),
            )
        )
    )
    displacement.x.scatter_forward()

    report = analyze_deformation(domain, displacement)

    assert report.quadrature_point_count > 0
    assert report.minimum_j == pytest.approx(1.1)
    assert report.maximum_j == pytest.approx(1.1)
    assert report.nonpositive_count == 0
    assert report.nonfinite_count == 0
