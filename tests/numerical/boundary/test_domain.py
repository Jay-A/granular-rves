"""Tests for global domain-boundary facet resolution."""

import numpy as np
import pytest
from mpi4py import MPI

from granular_rves.numerical.boundary.domain import (
    resolve_domain_boundary_facets,
)
from granular_rves.problem.geometry.geometry_types.cylinder import Cylinder
from granular_rves.problem.geometry.meshing import MeshSettings, create_mesh


@pytest.fixture
def mesh_data():
    """Create a representative cylinder mesh."""
    geometry = Cylinder(
        x0=(0.0, 0.0, 0.0),
        x1=(0.0, 0.0, 1.0),
        radius=1.0,
    )

    return create_mesh(
        geometry=[geometry],
        settings=MeshSettings(characteristic_length=0.5),
        comm=MPI.COMM_SELF,
    )


def test_resolve_complete_domain_boundary(mesh_data):
    """Resolve all owned exterior facets."""
    result = resolve_domain_boundary_facets(
        mesh_data,
        "domain_boundary",
    )

    assert result.facets.size > 0
    assert result.normals.shape == (result.facets.size, 3)
    np.testing.assert_allclose(
        np.linalg.norm(result.normals, axis=1),
        1.0,
    )


@pytest.mark.parametrize(
    ("boundary_name", "axis", "sign"),
    [
        ("domain_boundary_xp", 0, 1.0),
        ("domain_boundary_xm", 0, -1.0),
        ("domain_boundary_yp", 1, 1.0),
        ("domain_boundary_ym", 1, -1.0),
        ("domain_boundary_zp", 2, 1.0),
        ("domain_boundary_zm", 2, -1.0),
    ],
)
def test_resolve_directional_domain_boundary(
    mesh_data,
    boundary_name,
    axis,
    sign,
):
    """Check the dominant outward-normal direction of selected facets."""
    result = resolve_domain_boundary_facets(mesh_data, boundary_name)

    assert result.facets.size > 0
    dominant_axes = np.argmax(np.abs(result.normals), axis=1)

    assert np.all(dominant_axes == axis)
    assert np.all(sign * result.normals[:, axis] > 0.0)


def test_unknown_domain_boundary_is_rejected(mesh_data):
    """Reject identifiers outside the global domain-boundary vocabulary."""
    with pytest.raises(ValueError, match="Unknown domain boundary"):
        resolve_domain_boundary_facets(mesh_data, "bottom")


def test_domain_boundary_facets_are_owned(mesh_data):
    """Return only locally owned exterior facets."""
    result = resolve_domain_boundary_facets(
        mesh_data,
        "domain_boundary",
    )

    owned_count = mesh_data.mesh.topology.index_map(2).size_local
    assert np.all(result.facets < owned_count)
