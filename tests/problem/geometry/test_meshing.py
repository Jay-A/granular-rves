from __future__ import annotations

import numpy as np

from granular_rves.problem.geometry.geometry_types.cylinder import Cylinder
from granular_rves.problem.geometry.meshing import (
    MeshSettings,
    copy_mesh,
    create_mesh,
)


def test_create_mesh_cylinder() -> None:
    """Test creation of a DOLFINx mesh from a cylinder."""
    geometry = Cylinder(
        x0=(0.0, 0.0, 0.0),
        x1=(0.0, 0.0, 2.0),
        radius=1.0,
    )

    settings = MeshSettings(
        characteristic_length=0.25,
    )

    mesh_data = create_mesh(
        [geometry],
        settings,
    )

    mesh = mesh_data.mesh

    assert mesh.geometry.dim == 3
    assert mesh.topology.dim == 3

    num_cells = mesh.topology.index_map(
        mesh.topology.dim
    ).size_local

    num_vertices = mesh.topology.index_map(
        0
    ).size_local

    assert num_cells > 0
    assert num_vertices > 0

    # Verify that the geometry boundary regions were transferred
    # from Gmsh into the DOLFINx mesh metadata.
    assert mesh_data.facet_tags is not None

    physical_groups = mesh_data.physical_groups

    assert "volume" in physical_groups
    assert "top" in physical_groups
    assert "bottom" in physical_groups
    assert "lateral" in physical_groups

    assert physical_groups["volume"].dim == 3
    assert physical_groups["top"].dim == 2
    assert physical_groups["bottom"].dim == 2
    assert physical_groups["lateral"].dim == 2

    facet_tags = mesh_data.facet_tags

    top_tag = physical_groups["top"].tag
    bottom_tag = physical_groups["bottom"].tag
    lateral_tag = physical_groups["lateral"].tag

    assert facet_tags.find(top_tag).size > 0
    assert facet_tags.find(bottom_tag).size > 0
    assert facet_tags.find(lateral_tag).size > 0

    # Verify that a mesh copy preserves geometry and cell count.
    mesh_copy = copy_mesh(mesh)

    original_coordinates = mesh.geometry.x.copy()
    copied_coordinates = mesh_copy.geometry.x.copy()

    original_order = np.lexsort(original_coordinates.T[::-1])
    copied_order = np.lexsort(copied_coordinates.T[::-1])

    np.testing.assert_allclose(
        copied_coordinates[copied_order],
        original_coordinates[original_order],
    )

    original_global_cells = mesh.comm.allreduce(num_cells)
    copied_global_cells = mesh_copy.comm.allreduce(
        mesh_copy.topology.index_map(
            mesh_copy.topology.dim
        ).size_local
    )

    assert copied_global_cells == original_global_cells

    # Verify that the copied mesh has independent geometry storage.
    original_coordinates = mesh.geometry.x.copy()

    mesh_copy.geometry.x[:] += 0.1

    np.testing.assert_array_equal(
        mesh.geometry.x,
        original_coordinates,
    )


def test_create_mesh_box() -> None:
    """Test DOLFINx mesh creation and boundary tags for a box."""
    from granular_rves.problem.geometry.geometry_types.box import Box

    geometry = Box(
        x0=(0.0, 0.0, 0.0),
        x1=(2.0, 3.0, 4.0),
    )

    mesh_data = create_mesh(
        [geometry],
        MeshSettings(characteristic_length=0.5),
    )

    mesh = mesh_data.mesh

    assert mesh.geometry.dim == 3
    assert mesh.topology.dim == 3
    assert mesh_data.facet_tags is not None

    physical_groups = mesh_data.physical_groups
    face_names = ("xm", "xp", "ym", "yp", "zm", "zp")

    assert "volume" in physical_groups

    for face_name in face_names:
        assert face_name in physical_groups
        assert physical_groups[face_name].dim == 2

        face_tag = physical_groups[face_name].tag
        assert mesh_data.facet_tags.find(face_tag).size > 0

    assert physical_groups["volume"].dim == 3
