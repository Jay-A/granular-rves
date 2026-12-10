import numpy as np
import ufl
from dolfinx import fem
from dolfinx.mesh import create_unit_cube
from mpi4py import MPI

from granular_rves.mechanics.elasticity import (
    bulk_modulus_from_youngs_modulus,
    isotropic_elasticity_tensor,
    isotropic_linear_elastic_stress,
    lame_first_parameter_from_youngs_modulus,
    shear_modulus_from_youngs_modulus,
)


def integrate(expression, mesh):
    dx = ufl.Measure("dx", domain=mesh)
    return fem.assemble_scalar(fem.form(expression * dx))


def test_isotropic_elastic_parameter_conversions():
    youngs_modulus = 210000.0
    poisson_ratio = 0.3

    expected_shear = youngs_modulus / (2.0 * (1.0 + poisson_ratio))
    expected_lame = (
        youngs_modulus * poisson_ratio
        / ((1.0 + poisson_ratio) * (1.0 - 2.0 * poisson_ratio))
    )
    expected_bulk = youngs_modulus / (3.0 * (1.0 - 2.0 * poisson_ratio))

    assert np.isclose(
        shear_modulus_from_youngs_modulus(youngs_modulus, poisson_ratio),
        expected_shear,
    )
    assert np.isclose(
        lame_first_parameter_from_youngs_modulus(
            youngs_modulus,
            poisson_ratio,
        ),
        expected_lame,
    )
    assert np.isclose(
        bulk_modulus_from_youngs_modulus(youngs_modulus, poisson_ratio),
        expected_bulk,
    )


def test_isotropic_parameter_conversions_reject_invalid_values():
    for function in (
        shear_modulus_from_youngs_modulus,
        lame_first_parameter_from_youngs_modulus,
        bulk_modulus_from_youngs_modulus,
    ):
        for youngs_modulus, poisson_ratio in (
            (0.0, 0.3),
            (-1.0, 0.3),
            (1000.0, -1.0),
            (1000.0, 0.5),
        ):
            try:
                function(youngs_modulus, poisson_ratio)
            except ValueError:
                pass
            else:
                raise AssertionError("Expected ValueError.")


def test_isotropic_linear_elastic_stress_analytical_value():
    mesh = create_unit_cube(MPI.COMM_SELF, 1, 1, 1)

    lame_parameter = 100.0
    shear = 50.0

    strain_values = np.array(
        [
            [0.01, 0.02, 0.00],
            [0.02, -0.01, 0.01],
            [0.00, 0.01, 0.03],
        ]
    )
    strain = ufl.as_matrix(strain_values.tolist())

    expected = (
        lame_parameter * np.trace(strain_values) * np.eye(3)
        + 2.0 * shear * strain_values
    )

    stress = isotropic_linear_elastic_stress(
        strain,
        lame_parameter,
        shear,
    )

    for i in range(3):
        for j in range(3):
            assert np.isclose(
                integrate(stress[i, j], mesh),
                expected[i, j],
                atol=1.0e-12,
            )


def test_isotropic_elasticity_tensor_shape_and_contraction():
    mesh = create_unit_cube(MPI.COMM_SELF, 1, 1, 1)

    lame_parameter = 100.0
    shear = 50.0

    strain_values = np.array(
        [
            [0.01, 0.02, 0.00],
            [0.02, -0.01, 0.01],
            [0.00, 0.01, 0.03],
        ]
    )
    strain = ufl.as_matrix(strain_values.tolist())

    elasticity = isotropic_elasticity_tensor(
        lame_parameter,
        shear,
        dimension=3,
    )

    assert elasticity.ufl_shape == (3, 3, 3, 3)

    i, j, k, l = ufl.indices(4)
    contracted_stress = ufl.as_tensor(
        elasticity[i, j, k, l] * strain[k, l],
        (i, j),
    )

    direct_stress = isotropic_linear_elastic_stress(
        strain,
        lame_parameter,
        shear,
    )

    for i in range(3):
        for j in range(3):
            contracted = integrate(contracted_stress[i, j], mesh)
            direct = integrate(direct_stress[i, j], mesh)

            assert np.isclose(contracted, direct, atol=1.0e-12)
