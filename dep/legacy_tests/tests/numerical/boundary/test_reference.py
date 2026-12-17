"""Tests for numerical measures on local geometry regions."""

from __future__ import annotations

import pytest
from mpi4py import MPI

from granular_rves.meshing.generation import MeshSettings, create_mesh
from granular_rves.numerical.boundary.reference import create_boundary_measure
from granular_rves.problem.geometry.geometry_types.cylinder import Cylinder


def make_mesh_data():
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


def test_create_boundary_measure() -> None:
    mesh_data = make_mesh_data()

    measure = create_boundary_measure(
        mesh_data=mesh_data,
        region_name="bottom",
    )

    assert measure is not None


@pytest.mark.parametrize("region_name", ["bottom", "top", "lateral"])
def test_create_boundary_measure_for_supported_regions(
    region_name: str,
) -> None:
    mesh_data = make_mesh_data()

    measure = create_boundary_measure(
        mesh_data=mesh_data,
        region_name=region_name,
    )

    assert measure is not None


def test_unknown_region_is_rejected() -> None:
    mesh_data = make_mesh_data()

    with pytest.raises(ValueError, match="missing"):
        create_boundary_measure(
            mesh_data=mesh_data,
            region_name="missing",
        )
