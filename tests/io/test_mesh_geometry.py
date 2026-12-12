from __future__ import annotations

import numpy as np
from dolfinx import fem

from granular_rves.io.mesh_geometry import MeshGeometryUpdater
from granular_rves.problem.geometry.geometry_types.cylinder import Cylinder
from granular_rves.problem.geometry.meshing import MeshSettings, create_mesh


def test_mesh_geometry_updater_affine_deformation_and_restore() -> None:
    """Test affine mesh deformation, repeated updates, and restoration."""
    geometry = Cylinder(
        x0=(0.0, 0.0, 0.0),
        x1=(0.0, 0.0, 2.0),
        radius=1.0,
    )
    mesh_data = create_mesh(
        [geometry],
        MeshSettings(characteristic_length=0.25),
    )
    mesh = mesh_data.mesh

    reference_coordinates = mesh.geometry.x.copy()
    updater = MeshGeometryUpdater(mesh)

    displacement_space = fem.functionspace(
        mesh,
        ("Lagrange", 1, (3,)),
    )
    displacement = fem.Function(displacement_space)

    stretch = np.array([0.1, 0.2, 0.3])
    displacement.interpolate(lambda x: stretch[:, None] * x)

    updater.update(displacement)

    expected_coordinates = reference_coordinates * (1.0 + stretch)
    np.testing.assert_allclose(
        mesh.geometry.x,
        expected_coordinates,
        rtol=1e-10,
        atol=1e-10,
    )

    # Repeated updates must not accumulate displacement.
    updater.update(displacement)
    np.testing.assert_allclose(
        mesh.geometry.x,
        expected_coordinates,
        rtol=1e-10,
        atol=1e-10,
    )

    # Interpolate the next displacement in the reference configuration.
    updater.restore()
    second_stretch = np.array([0.2, 0.1, 0.05])
    displacement.interpolate(
        lambda x: second_stretch[:, None] * x
    )
    updater.update(displacement)

    second_expected_coordinates = (
        reference_coordinates * (1.0 + second_stretch)
    )
    np.testing.assert_allclose(
        mesh.geometry.x,
        second_expected_coordinates,
        rtol=1e-10,
        atol=1e-10,
    )

    updater.restore()
    np.testing.assert_array_equal(
        mesh.geometry.x,
        reference_coordinates,
    )
