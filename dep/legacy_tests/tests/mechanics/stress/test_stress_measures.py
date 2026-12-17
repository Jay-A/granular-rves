import numpy as np
import ufl
from dolfinx import fem
from dolfinx.mesh import create_unit_cube
from mpi4py import MPI

from granular_rves.mechanics import (
    cauchy_stress,
    cauchy_stress_from_first_piola,
    first_piola_kirchhoff_stress,
    first_piola_kirchhoff_stress_from_cauchy,
    kirchhoff_stress,
    kirchhoff_stress_from_cauchy,
    second_piola_kirchhoff_stress,
    second_piola_kirchhoff_stress_from_cauchy,
)


def integrate(expression, mesh):
    dx = ufl.Measure("dx", domain=mesh)
    return fem.assemble_scalar(fem.form(expression * dx))


def assert_tensor_equal(actual, expected, mesh, tolerance=1.0e-12):
    for i in range(3):
        for j in range(3):
            value = integrate(actual[i, j], mesh)
            assert np.isclose(value, expected[i, j], atol=tolerance)


def test_stress_measures_from_second_piola():
    mesh = create_unit_cube(MPI.COMM_SELF, 1, 1, 1)

    deformation = np.diag([1.2, 0.9, 1.1])
    material_stress = np.array(
        [
            [10.0, 2.0, 0.0],
            [2.0, 20.0, 1.0],
            [0.0, 1.0, 30.0],
        ]
    )

    F = ufl.as_matrix(deformation.tolist())
    S = ufl.as_matrix(material_stress.tolist())

    jacobian = np.linalg.det(deformation)
    expected_first_piola = deformation @ material_stress
    expected_kirchhoff = deformation @ material_stress @ deformation.T
    expected_cauchy = expected_kirchhoff / jacobian

    P = first_piola_kirchhoff_stress(F, S)
    tau = kirchhoff_stress(F, S)
    sigma = cauchy_stress(F, S)

    assert_tensor_equal(P, expected_first_piola, mesh)
    assert_tensor_equal(tau, expected_kirchhoff, mesh)
    assert_tensor_equal(sigma, expected_cauchy, mesh)


def test_pull_back_first_piola_to_second_piola():
    mesh = create_unit_cube(MPI.COMM_SELF, 1, 1, 1)

    deformation = np.diag([1.2, 0.9, 1.1])
    material_stress = np.array(
        [
            [10.0, 2.0, 0.0],
            [2.0, 20.0, 1.0],
            [0.0, 1.0, 30.0],
        ]
    )

    F = ufl.as_matrix(deformation.tolist())
    S = ufl.as_matrix(material_stress.tolist())
    P = first_piola_kirchhoff_stress(F, S)

    recovered_S = second_piola_kirchhoff_stress(F, P)

    assert_tensor_equal(recovered_S, material_stress, mesh)


def test_cauchy_and_first_piola_transformations():
    mesh = create_unit_cube(MPI.COMM_SELF, 1, 1, 1)

    deformation = np.diag([1.2, 0.9, 1.1])
    cauchy = np.array(
        [
            [12.0, 3.0, 0.0],
            [3.0, 18.0, 2.0],
            [0.0, 2.0, 25.0],
        ]
    )

    F = ufl.as_matrix(deformation.tolist())
    sigma = ufl.as_matrix(cauchy.tolist())

    jacobian = np.linalg.det(deformation)
    expected_P = (
        jacobian
        * cauchy
        @ np.linalg.inv(deformation).T
    )

    P = first_piola_kirchhoff_stress_from_cauchy(F, sigma)
    recovered_sigma = cauchy_stress_from_first_piola(F, P)

    assert_tensor_equal(P, expected_P, mesh)
    assert_tensor_equal(recovered_sigma, cauchy, mesh)


def test_pull_back_cauchy_to_second_piola():
    mesh = create_unit_cube(MPI.COMM_SELF, 1, 1, 1)

    deformation = np.diag([1.2, 0.9, 1.1])
    cauchy = np.array(
        [
            [12.0, 3.0, 0.0],
            [3.0, 18.0, 2.0],
            [0.0, 2.0, 25.0],
        ]
    )

    F = ufl.as_matrix(deformation.tolist())
    sigma = ufl.as_matrix(cauchy.tolist())

    jacobian = np.linalg.det(deformation)
    inverse_F = np.linalg.inv(deformation)
    expected_S = jacobian * inverse_F @ cauchy @ inverse_F.T

    S = second_piola_kirchhoff_stress_from_cauchy(F, sigma)

    assert_tensor_equal(S, expected_S, mesh)


def test_kirchhoff_stress_from_cauchy():
    mesh = create_unit_cube(MPI.COMM_SELF, 1, 1, 1)

    deformation = np.diag([1.2, 0.9, 1.1])
    cauchy = np.array(
        [
            [12.0, 3.0, 0.0],
            [3.0, 18.0, 2.0],
            [0.0, 2.0, 25.0],
        ]
    )

    F = ufl.as_matrix(deformation.tolist())
    sigma = ufl.as_matrix(cauchy.tolist())

    expected_tau = np.linalg.det(deformation) * cauchy
    tau = kirchhoff_stress_from_cauchy(F, sigma)

    assert_tensor_equal(tau, expected_tau, mesh)
