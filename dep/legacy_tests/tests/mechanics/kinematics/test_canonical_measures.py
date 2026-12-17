"""Analytical tests for canonical kinematic measures."""

import numpy as np
import ufl
from dolfinx import fem
from dolfinx.mesh import create_unit_cube
from mpi4py import MPI

from granular_rves.mechanics.kinematics import (
    deformation_gradient,
    euler_almansi_strain,
    first_invariant,
    green_lagrange_strain,
    infinitesimal_strain,
    jacobian,
    left_cauchy_green,
    right_cauchy_green,
    second_invariant,
    third_invariant,
)


def create_displacement(mesh, expression):
    """Create a displacement field from an analytical expression."""
    element = ("Lagrange", 1, (mesh.geometry.dim,))
    function_space = fem.functionspace(mesh, element)
    displacement = fem.Function(function_space)
    displacement.interpolate(expression)
    return displacement


def integrate(expression, mesh):
    """Integrate a UFL expression over the unit cube."""
    dx = ufl.Measure("dx", domain=mesh)
    return fem.assemble_scalar(fem.form(expression * dx))


def test_canonical_deformation_measures():
    """Verify deformation measures for a homogeneous deformation."""
    mesh = create_unit_cube(MPI.COMM_SELF, 1, 1, 1)

    shear = 0.2
    displacement = create_displacement(
        mesh,
        lambda x: np.vstack(
            (
                shear * x[1],
                np.zeros(x.shape[1]),
                np.zeros(x.shape[1]),
            )
        ),
    )

    deformation = deformation_gradient(displacement)
    jacobian_value = jacobian(deformation)
    right = right_cauchy_green(deformation)
    left = left_cauchy_green(deformation)
    strain = green_lagrange_strain(deformation)

    expected_f = np.array(
        [
            [1.0, shear, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    expected_c = expected_f.T @ expected_f
    expected_b = expected_f @ expected_f.T
    expected_e = 0.5 * (expected_c - np.eye(3))

    assert np.isclose(integrate(jacobian_value, mesh), 1.0)

    for i in range(3):
        for j in range(3):
            assert np.isclose(
                integrate(deformation[i, j], mesh),
                expected_f[i, j],
            )
            assert np.isclose(
                integrate(right[i, j], mesh),
                expected_c[i, j],
            )
            assert np.isclose(
                integrate(left[i, j], mesh),
                expected_b[i, j],
            )
            assert np.isclose(
                integrate(strain[i, j], mesh),
                expected_e[i, j],
            )


def test_canonical_invariants():
    """Verify principal invariants for a known diagonal tensor."""
    mesh = create_unit_cube(MPI.COMM_SELF, 1, 1, 1)

    values = (2.0, 3.0, 4.0)
    tensor = ufl.as_tensor(
        [
            [values[0], 0.0, 0.0],
            [0.0, values[1], 0.0],
            [0.0, 0.0, values[2]],
        ]
    )

    assert np.isclose(integrate(first_invariant(tensor), mesh), 9.0)
    assert np.isclose(integrate(second_invariant(tensor), mesh), 26.0)
    assert np.isclose(integrate(third_invariant(tensor), mesh), 24.0)


def test_infinitesimal_strain():
    """Verify infinitesimal strain for a homogeneous displacement."""
    mesh = create_unit_cube(MPI.COMM_SELF, 1, 1, 1)

    displacement = create_displacement(
        mesh,
        lambda x: np.vstack(
            (
                0.1 * x[0] + 0.2 * x[1],
                0.2 * x[0] - 0.1 * x[1],
                0.3 * x[2],
            )
        ),
    )

    strain = infinitesimal_strain(displacement)
    expected = np.diag([0.1, -0.1, 0.3])
    expected[0, 1] = 0.2
    expected[1, 0] = 0.2

    for i in range(3):
        for j in range(3):
            assert np.isclose(
                integrate(strain[i, j], mesh),
                expected[i, j],
            )


def test_euler_almansi_strain():
    """Verify Euler--Almansi strain for a homogeneous stretch."""
    mesh = create_unit_cube(MPI.COMM_SELF, 1, 1, 1)

    stretches = np.array([1.2, 0.9, 1.1])
    displacement = create_displacement(
        mesh,
        lambda x: np.vstack(
            (
                (stretches[0] - 1.0) * x[0],
                (stretches[1] - 1.0) * x[1],
                (stretches[2] - 1.0) * x[2],
            )
        ),
    )

    deformation = deformation_gradient(displacement)
    strain = euler_almansi_strain(deformation)

    expected = 0.5 * (
        1.0 - 1.0 / stretches**2
    )

    for i in range(3):
        assert np.isclose(
            integrate(strain[i, i], mesh),
            expected[i],
        )

    for i in range(3):
        for j in range(3):
            if i != j:
                assert np.isclose(
                    integrate(strain[i, j], mesh),
                    0.0,
                )
