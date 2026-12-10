"""Tests for compressible Neo-Hookean hyperelasticity."""

import numpy as np
import ufl
from dolfinx import fem
from dolfinx.mesh import create_unit_cube
from mpi4py import MPI

from granular_rves.mechanics.constitutive.neo_hookean import NeoHookean


def integrate(expression, mesh):
    """Integrate a UFL expression over the mesh."""
    dx = ufl.Measure("dx", domain=mesh)
    return fem.assemble_scalar(fem.form(expression * dx))


def energy_at(deformation_gradient, model, mesh):
    """Evaluate the Neo-Hookean energy for a constant deformation."""
    F = fem.Constant(mesh, deformation_gradient)
    energy = model.strain_energy(F)

    return integrate(energy, mesh)


def stress_at(deformation_gradient, model, mesh):
    """Evaluate the first Piola-Kirchhoff stress for a constant deformation."""
    F = fem.Constant(mesh, deformation_gradient)
    stress = model.first_piola_kirchhoff_stress(F)

    return np.array(
        [
            [
                integrate(stress[i, j], mesh)
                for j in range(3)
            ]
            for i in range(3)
        ]
    )


def test_neo_hookean_parameters() -> None:
    """Neo-Hookean material parameters are stored correctly."""
    model = NeoHookean(
        youngs_modulus=1.0e6,
        poisson_ratio=0.3,
    )

    assert model.youngs_modulus == 1.0e6
    assert model.poisson_ratio == 0.3

    expected_shear_modulus = 1.0e6 / (2.0 * (1.0 + 0.3))

    expected_lame_first_parameter = (
        1.0e6 * 0.3
        / ((1.0 + 0.3) * (1.0 - 2.0 * 0.3))
    )

    assert np.isclose(
        model.shear_modulus,
        expected_shear_modulus,
    )

    assert np.isclose(
        model.lame_first_parameter,
        expected_lame_first_parameter,
    )


def test_neo_hookean_rejects_nonpositive_youngs_modulus() -> None:
    """Neo-Hookean elasticity rejects a nonpositive Young's modulus."""
    try:
        NeoHookean(
            youngs_modulus=0.0,
            poisson_ratio=0.3,
        )
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError.")


def test_neo_hookean_rejects_invalid_poisson_ratio() -> None:
    """Neo-Hookean elasticity rejects inadmissible Poisson's ratios."""
    for poisson_ratio in (-1.0, 0.5, 1.0):
        try:
            NeoHookean(
                youngs_modulus=1.0e6,
                poisson_ratio=poisson_ratio,
            )
        except ValueError:
            pass
        else:
            raise AssertionError("Expected ValueError.")


def test_undeformed_state() -> None:
    """The undeformed state has zero energy and stress."""
    mesh = create_unit_cube(MPI.COMM_SELF, 1, 1, 1)

    model = NeoHookean(
        youngs_modulus=1.0e6,
        poisson_ratio=0.3,
    )

    F = np.eye(3)

    energy = energy_at(F, model, mesh)
    stress = stress_at(F, model, mesh)

    assert np.isclose(energy, 0.0, atol=1.0e-12)
    assert np.allclose(stress, np.zeros((3, 3)), atol=1.0e-12)


def test_rigid_rotation_produces_zero_stress_and_energy() -> None:
    """A rigid-body rotation produces zero energy and stress."""
    mesh = create_unit_cube(MPI.COMM_SELF, 1, 1, 1)

    model = NeoHookean(
        youngs_modulus=1.0e6,
        poisson_ratio=0.3,
    )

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
    assert np.allclose(stress, np.zeros((3, 3)), atol=1.0e-12)


def test_simple_shear_produces_nonzero_stress() -> None:
    """Simple shear produces the expected first Piola-Kirchhoff stress."""
    mesh = create_unit_cube(MPI.COMM_SELF, 1, 1, 1)

    model = NeoHookean(
        youngs_modulus=1.0e6,
        poisson_ratio=0.3,
    )

    shear = 0.2

    F = np.array(
        [
            [1.0, shear, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )

    stress = stress_at(F, model, mesh)

    expected_shear_stress = model.shear_modulus * shear

    assert np.isclose(stress[0, 1], expected_shear_stress)
    assert np.isclose(stress[1, 0], expected_shear_stress)

    assert np.isclose(stress[0, 0], 0.0)
    assert np.isclose(stress[1, 1], 0.0)
    assert np.isclose(stress[2, 2], 0.0)


def test_volumetric_deformation_has_finite_energy_and_stress() -> None:
    """A positive volumetric deformation produces finite energy and stress."""
    mesh = create_unit_cube(MPI.COMM_SELF, 1, 1, 1)

    model = NeoHookean(
        youngs_modulus=1.0e6,
        poisson_ratio=0.3,
    )

    stretch = 1.1
    F = stretch * np.eye(3)

    energy = energy_at(F, model, mesh)
    stress = stress_at(F, model, mesh)

    assert np.linalg.det(F) > 0.0
    assert np.isfinite(energy)
    assert np.all(np.isfinite(stress))


def test_stress_matches_energy_derivative() -> None:
    """First Piola-Kirchhoff stress agrees with the energy derivative."""
    mesh = create_unit_cube(MPI.COMM_SELF, 1, 1, 1)

    model = NeoHookean(
        youngs_modulus=1.0e6,
        poisson_ratio=0.3,
    )

    F = np.array(
        [
            [1.10, 0.08, 0.00],
            [0.00, 0.97, 0.00],
            [0.00, 0.00, 1.02],
        ]
    )

    analytical_stress = stress_at(F, model, mesh)

    step = 1.0e-6

    for i, j in ((0, 0), (0, 1), (1, 1), (2, 2)):
        perturbation = np.zeros((3, 3))
        perturbation[i, j] = step

        energy_plus = energy_at(
            F + perturbation,
            model,
            mesh,
        )

        energy_minus = energy_at(
            F - perturbation,
            model,
            mesh,
        )

        numerical_derivative = (
            energy_plus - energy_minus
        ) / (2.0 * step)

        assert np.isclose(
            analytical_stress[i, j],
            numerical_derivative,
            rtol=1.0e-5,
            atol=1.0e-5,
        )
