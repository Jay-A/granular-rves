import numpy as np
import ufl
from dolfinx import fem
from dolfinx.mesh import create_unit_cube
from mpi4py import MPI

from granular_rves.mechanics.constitutive import NeoHookean


def integrate(expression, mesh):
    dx = ufl.Measure("dx", domain=mesh)
    return fem.assemble_scalar(fem.form(expression * dx))


def test_first_piola_stress_is_energy_derivative():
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

    material = NeoHookean(
        youngs_modulus=210000.0,
        poisson_ratio=0.3,
    )

    energy = material.strain_energy(deformation_gradient)
    analytical_stress = material.first_piola_kirchhoff_stress(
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
                atol=1.0e-11,
            ), (
                f"Stress component ({i}, {j}) does not match "
                "the strain-energy derivative: "
                f"stress={actual}, derivative={expected}"
            )
