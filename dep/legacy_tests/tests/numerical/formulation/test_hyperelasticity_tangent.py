"""Directional-derivative verification for hyperelasticity tangents."""

import numpy as np
import ufl
from dolfinx import fem, la, mesh
from mpi4py import MPI

from granular_rves.mechanics.constitutive.neo_hookean import NeoHookean
from granular_rves.mechanics.kinematics.finite_strain import (
    FiniteStrainKinematics,
)
from granular_rves.numerical.formulation.hyperelasticity import (
    HyperelasticityFormulation,
)


def create_test_problem():
    """Create a small, admissible hyperelastic test problem."""
    domain = mesh.create_unit_square(MPI.COMM_SELF, 4, 4)
    mesh_data = type("MeshData", (), {"mesh": domain})()

    formulation = HyperelasticityFormulation(
        mesh_data=mesh_data,
        kinematics=FiniteStrainKinematics(),
        constitutive=NeoHookean(
            youngs_modulus=1.0e6,
            poisson_ratio=0.3,
        ),
    )

    displacement = fem.Function(formulation.function_space)
    direction = fem.Function(formulation.function_space)

    # A small, nonuniform displacement field.
    displacement.interpolate(
        lambda x: np.vstack(
            (
                0.02 * x[0] + 0.01 * x[1],
                -0.015 * x[0] + 0.025 * x[1],
            )
        )
    )

    # A separate perturbation direction.
    direction.interpolate(
        lambda x: np.vstack(
            (
                0.1 * x[0] * x[1],
                -0.08 * x[0] * x[1],
            )
        )
    )

    displacement.x.scatter_forward()
    direction.x.scatter_forward()

    return formulation, displacement, direction


def assemble_vector(form):
    """Assemble a UFL linear form into a distributed vector."""
    vector = fem.assemble_vector(fem.form(form))
    vector.scatter_reverse(la.InsertMode.add)
    return vector.array.copy()


def test_consistent_tangent_matches_finite_difference():
    """Compare the tangent action with a centered finite difference."""
    formulation, displacement, direction = create_test_problem()

    # Construct the nonlinear residual and its consistent tangent.
    residual = formulation.residual_form(displacement)
    jacobian = formulation.jacobian_form(displacement)

    # Apply the tangent to the chosen displacement direction.
    directional_form = ufl.action(jacobian, direction)
    tangent_action = assemble_vector(directional_form)

    # Save the original state before perturbing it.
    original_state = displacement.x.array.copy()
    perturbation = 1.0e-5

    try:
        # Evaluate R(u + h * direction).
        displacement.x.array[:] = (
            original_state + perturbation * direction.x.array
        )
        displacement.x.scatter_forward()
        residual_plus = assemble_vector(residual)

        # Evaluate R(u - h * direction).
        displacement.x.array[:] = (
            original_state - perturbation * direction.x.array
        )
        displacement.x.scatter_forward()
        residual_minus = assemble_vector(residual)

    finally:
        # Restore the original displacement field.
        displacement.x.array[:] = original_state
        displacement.x.scatter_forward()

    # Centered finite-difference approximation of D R(u)[direction].
    finite_difference = (
        residual_plus - residual_minus
    ) / (2.0 * perturbation)

    # Compare the finite-difference and UFL tangent actions.
    error = np.linalg.norm(finite_difference - tangent_action)
    reference = np.linalg.norm(tangent_action)

    relative_error = error / max(reference, 1.0e-14)

    assert relative_error < 1.0e-6, (
        f"Consistent tangent verification failed: "
        f"relative error = {relative_error:.3e}"
    )
