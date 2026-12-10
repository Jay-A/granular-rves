"""Tests for finite-strain kinematics."""

import numpy as np
from dolfinx import fem
from dolfinx.mesh import create_unit_cube
from mpi4py import MPI

from granular_rves.mechanics.kinematics.finite_strain import (
    FiniteStrainKinematics,
)


def create_displacement(mesh, expression):
    """Create a displacement field from an analytical expression."""
    element = ("Lagrange", 1, (mesh.geometry.dim,))
    function_space = fem.functionspace(mesh, element)

    displacement = fem.Function(function_space)
    displacement.interpolate(expression)

    return displacement


def integrate(expression, mesh):
    """Integrate a UFL expression over the mesh."""
    dx = __import__("ufl").Measure("dx", domain=mesh)
    return fem.assemble_scalar(fem.form(expression * dx))


def test_finite_strain_accepts_empty_parameters() -> None:
    """Finite-strain kinematics accepts an empty parameter mapping."""
    model = FiniteStrainKinematics(parameters={})

    assert model.parameters == {}


def test_finite_strain_rejects_parameters() -> None:
    """Finite-strain kinematics rejects unsupported parameters."""
    try:
        FiniteStrainKinematics(parameters={"example": 1.0})
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError.")


def test_deformation_gradient_identity() -> None:
    """An undeformed body has an identity deformation gradient."""
    mesh = create_unit_cube(MPI.COMM_SELF, 1, 1, 1)

    displacement = create_displacement(
        mesh,
        lambda x: np.zeros((3, x.shape[1])),
    )

    model = FiniteStrainKinematics()
    deformation_gradient = model.deformation_gradient(displacement)

    assert deformation_gradient.ufl_shape == (3, 3)

    for i in range(3):
        for j in range(3):
            component = integrate(
                deformation_gradient[i, j],
                mesh,
            )

            expected = 1.0 if i == j else 0.0
            assert np.isclose(component, expected)


def test_undeformed_green_lagrange_strain() -> None:
    """An undeformed body has zero Green-Lagrange strain."""
    mesh = create_unit_cube(MPI.COMM_SELF, 1, 1, 1)

    displacement = create_displacement(
        mesh,
        lambda x: np.zeros((3, x.shape[1])),
    )

    model = FiniteStrainKinematics()
    deformation_gradient = model.deformation_gradient(displacement)
    strain = model.green_lagrange_strain(deformation_gradient)

    assert strain.ufl_shape == (3, 3)

    for i in range(3):
        for j in range(3):
            assert np.isclose(integrate(strain[i, j], mesh), 0.0)


def test_rigid_rotation_produces_zero_strain() -> None:
    """A finite rigid-body rotation produces zero Green-Lagrange strain."""
    mesh = create_unit_cube(MPI.COMM_SELF, 1, 1, 1)

    rotation = np.array(
        [
            [0.0, -1.0, 0.0],
            [1.0,  0.0, 0.0],
            [0.0,  0.0, 1.0],
        ]
    )

    identity = np.eye(3)

    displacement = create_displacement(
        mesh,
        lambda x: (rotation - identity) @ x,
    )

    model = FiniteStrainKinematics()
    deformation_gradient = model.deformation_gradient(displacement)
    strain = model.green_lagrange_strain(deformation_gradient)

    for i in range(3):
        for j in range(3):
            assert np.isclose(
                integrate(strain[i, j], mesh),
                0.0,
                atol=1.0e-12,
            )


def test_simple_shear_deformation() -> None:
    """Simple shear produces the expected deformation measures."""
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

    model = FiniteStrainKinematics()

    deformation_gradient = model.deformation_gradient(displacement)
    jacobian = model.jacobian(deformation_gradient)
    strain = model.green_lagrange_strain(deformation_gradient)

    expected_deformation_gradient = np.array(
        [
            [1.0, shear, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )

    expected_strain = np.array(
        [
            [0.0, 0.5 * shear, 0.0],
            [0.5 * shear, 0.5 * shear**2, 0.0],
            [0.0, 0.0, 0.0],
        ]
    )

    for i in range(3):
        for j in range(3):
            assert np.isclose(
                integrate(deformation_gradient[i, j], mesh),
                expected_deformation_gradient[i, j],
            )

            assert np.isclose(
                integrate(strain[i, j], mesh),
                expected_strain[i, j],
            )

    assert np.isclose(integrate(jacobian, mesh), 1.0)


def test_left_and_right_cauchy_green_shapes() -> None:
    """Cauchy-Green deformation tensors have the expected dimensions."""
    mesh = create_unit_cube(MPI.COMM_SELF, 1, 1, 1)

    displacement = create_displacement(
        mesh,
        lambda x: np.zeros((3, x.shape[1])),
    )

    model = FiniteStrainKinematics()
    deformation_gradient = model.deformation_gradient(displacement)

    right = model.right_cauchy_green(deformation_gradient)
    left = model.left_cauchy_green(deformation_gradient)

    assert right.ufl_shape == (3, 3)
    assert left.ufl_shape == (3, 3)
