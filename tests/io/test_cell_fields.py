import numpy as np
from dolfinx import fem
import ufl

from granular_rves.io.cell_fields import create_cell_average_function
from granular_rves.mechanics.kinematics.deformation import (
    deformation_gradient,
    jacobian,
)
from granular_rves.problem.geometry.geometry_types.cylinder import Cylinder
from granular_rves.problem.geometry.meshing import MeshSettings, create_mesh


def test_cell_average_scalar_and_tensor_fields():
    mesh_data = create_mesh(
        [Cylinder(x0=(0, 0, 0), x1=(0, 0, 2), radius=1.0)],
        MeshSettings(characteristic_length=0.5),
    )
    mesh = mesh_data.mesh

    displacement = fem.Function(
        fem.functionspace(mesh, ("Lagrange", 1, (3,)))
    )
    gradient = np.array(
        [[0.1, 0.02, 0.0], [0.0, -0.05, 0.0], [0.0, 0.0, 0.03]]
    )
    displacement.interpolate(lambda x: gradient @ x)

    F = deformation_gradient(displacement)
    J = jacobian(F)

    jacobian_field = create_cell_average_function(mesh, J, "jacobian")
    gradient_field = create_cell_average_function(
        mesh, F, "deformation_gradient"
    )

    expected_F = np.eye(3) + gradient
    expected_J = np.linalg.det(expected_F)

    np.testing.assert_allclose(
        jacobian_field.x.array,
        expected_J,
        rtol=1e-10,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        gradient_field.x.array.reshape(-1, 3, 3),
        np.broadcast_to(expected_F, (len(gradient_field.x.array) // 9, 3, 3)),
        rtol=1e-10,
        atol=1e-12,
    )
