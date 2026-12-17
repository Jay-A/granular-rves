from types import SimpleNamespace

import numpy as np
from mpi4py import MPI
from dolfinx import mesh

from granular_rves.meshing.diagnostics.boundaries import analyze_boundary


def test_analyze_boundary_reports_exterior_facets():
    domain = mesh.create_unit_cube(MPI.COMM_WORLD, 2, 2, 2)
    tdim = domain.topology.dim
    fdim = tdim - 1

    # Required by exterior_facet_indices and by the diagnostic.
    domain.topology.create_connectivity(fdim, tdim)
    domain.topology.create_connectivity(fdim, 0)

    exterior_facets = mesh.exterior_facet_indices(domain.topology)

    facet_tags = mesh.meshtags(
        domain,
        fdim,
        exterior_facets,
        np.ones(len(exterior_facets), dtype=np.int32),
    )
    physical_groups = {
        "exterior": SimpleNamespace(dim=fdim, tag=1),
    }

    report = analyze_boundary(
        domain,
        facet_tags,
        physical_groups,
        "exterior",
    )

    assert report.facet_count > 0
    assert report.vertex_count > 0
    assert report.minimum_facet_area > 0.0
    assert report.maximum_facet_area >= report.minimum_facet_area
    assert report.mean_facet_area > 0.0
