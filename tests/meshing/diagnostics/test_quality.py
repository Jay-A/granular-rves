import numpy as np
from mpi4py import MPI
from dolfinx import mesh

from granular_rves.meshing.diagnostics.quality import analyze_mesh_quality


def test_analyze_mesh_quality_reports_tetrahedral_edge_ratios():
    domain = mesh.create_unit_cube(MPI.COMM_WORLD, 2, 2, 2)

    report = analyze_mesh_quality(domain)

    assert report.element_count > 0
    assert report.invalid_element_count == 0
    assert np.isfinite(report.minimum_edge_ratio)
    assert np.isfinite(report.maximum_edge_ratio)
    assert report.minimum_edge_ratio >= 1.0
    assert report.maximum_edge_ratio >= report.minimum_edge_ratio
    assert report.mean_edge_ratio >= 1.0
