"""Tests for compressible Mooney-Rivlin hyperelasticity."""

import numpy as np
import pytest
import ufl
from dolfinx import fem
from dolfinx.mesh import create_unit_cube
from mpi4py import MPI

from granular_rves.mechanics.constitutive import MooneyRivlin


def integrate(expression, mesh):
    """Integrate a UFL expression over the mesh."""
    dx = ufl.Measure("dx", domain=mesh)
    return fem.assemble_scalar(fem.form(expression * dx))


def energy_at(deformation_gradient, model, mesh):
    """Evaluate energy for a constant deformation."""
    F = fem.Constant(mesh, deformation_gradient)
    return integrate(model.strain_energy(F), mesh)


def stress_at(deformation_gradient, model, mesh):
    """Evaluate first Piola-Kirchhoff stress for a constant deformation."""
    F = fem.Constant(mesh, deformation_gradient)
    stress = model.first_piola_kirchhoff_stress(F)

    return np.array(
        [
            [integrate(stress[i, j], mesh) for j in range(3)]
            for i in range(3)
        ]
    )


def make_model():
    """Create a representative Mooney-Rivlin material."""
    return MooneyRivlin(
        c10=2.0e5,
        c01=1.0e5,
        bulk_modulus=2.0e6,
    )


def test_mooney_rivlin_parameters():
    """Material parameters and initial shear modulus are stored."""
    model = make_model()

    assert model.c10 == 2.0e5
    assert model.c01 == 1.0e5
    assert model.bulk_modulus == 2.0e6
    assert model.initial_shear_modulus == 6.0e5


@pytest.mark.parametrize(
    ("c10", "c01", "bulk_modulus"),
    [
        (0.0, 0.0, 1.0),
        (1.0, -1.0, 1.0),
        (1.0, 1.0, 0.0),
        (1.0, 1.0, -1.0),
        (float("nan"), 1.0, 1.0),
        (1.0, float("inf"), 1.0),
    ],
)
def test_invalid_material_parameters_are_rejected(
    c10,
    c01,
    bulk_modulus,
):
    """Non-finite or inadmissible material parameters are rejected."""
    with pytest.raises(ValueError):
        MooneyRivlin(c10, c01, bulk_modulus)


def test_non_numeric_material_parameters_are_rejected():
    """Material parameters must be real numbers."""
    with pytest.raises(TypeError):
        MooneyRivlin("1.0", 1.0, 10.0)


def test_undeformed_state_has_zero_energy_and_stress():
    """The reference configuration has zero energy and stress."""
    mesh = create_unit_cube(MPI.COMM_SELF, 1, 1, 1)
    model = make_model()

    energy = energy_at(np.eye(3), model, mesh)
    stress = stress_at(np.eye(3), model, mesh)

    assert np.isclose(energy, 0.0, atol=1.0e-12)
    assert np.allclose(stress, np.zeros((3, 3)), atol=1.0e-10)


def test_rigid_rotation_has_zero_energy_and_stress():
    """A rigid-body rotation does not change energy or produce stress."""
    mesh = create_unit_cube(MPI.COMM_SELF, 1, 1, 1)
    model = make_model()
    rotation = np.array(
        [
            [0.0, -1.0, 0.0],
            [1.0,  0.0, 0.0],
            [0.0,  0.0, 1.0],
        ]
    )

    energy = energy_at(rotation, model, mesh)
    stress = stress_at(rotation, model, mesh)

    assert np.isclose(energy, 0.0, atol=1.0e-12)
    assert np.allclose(stress, np.zeros((3, 3)), atol=1.0e-10)


def test_simple_shear_has_expected_energy_and_shear_stress():
    """Simple shear gives the expected Mooney-Rivlin shear response."""
    mesh = create_unit_cube(MPI.COMM_SELF, 1, 1, 1)
    model = make_model()
    shear = 0.2

    F = np.array(
        [
            [1.0, shear, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )

    energy = energy_at(F, model, mesh)
    stress = stress_at(F, model, mesh)

    expected_energy = (model.c10 + model.c01) * shear**2
    expected_shear_stress = model.initial_shear_modulus * shear

    assert np.isclose(energy, expected_energy, rtol=1.0e-11)
    assert np.isclose(stress[0, 1], expected_shear_stress, rtol=1.0e-10)


def test_volumetric_deformation_has_expected_energy():
    """Pure dilation activates only the volumetric energy contribution."""
    mesh = create_unit_cube(MPI.COMM_SELF, 1, 1, 1)
    model = make_model()
    stretch = 1.1
    F = stretch * np.eye(3)
    J = np.linalg.det(F)

    energy = energy_at(F, model, mesh)
    expected_energy = 0.5 * model.bulk_modulus * (J - 1.0) ** 2

    assert np.isclose(energy, expected_energy, rtol=1.0e-11)


def test_first_piola_stress_matches_energy_derivative():
    """Verify P = d(Psi)/dF for a nontrivial deformation."""
    mesh = create_unit_cube(MPI.COMM_SELF, 1, 1, 1)

    deformation_values = [
        [1.2, 0.15, 0.0],
        [0.0, 0.9, 0.1],
        [0.0, 0.0, 1.1],
    ]
    deformation_gradient = ufl.variable(
        ufl.as_matrix(deformation_values)
    )

    model = make_model()
    energy = model.strain_energy(deformation_gradient)
    analytical_stress = model.first_piola_kirchhoff_stress(
        deformation_gradient
    )
    energy_derivative = ufl.diff(energy, deformation_gradient)

    for i in range(3):
        for j in range(3):
            expected = integrate(energy_derivative[i, j], mesh)
            actual = integrate(analytical_stress[i, j], mesh)

            assert np.isclose(
                actual,
                expected,
                rtol=1.0e-11,
                atol=1.0e-9,
            ), (
                f"Stress component ({i}, {j}) does not match "
                f"the strain-energy derivative: "
                f"stress={actual}, derivative={expected}"
            )


def test_two_dimensional_deformation_gradient_is_rejected():
    """The three-dimensional model rejects a 2x2 deformation gradient."""
    model = make_model()
    deformation_gradient = ufl.as_matrix(
        [[1.0, 0.0], [0.0, 1.0]]
    )

    with pytest.raises(ValueError, match="3x3"):
        model.strain_energy(deformation_gradient)
