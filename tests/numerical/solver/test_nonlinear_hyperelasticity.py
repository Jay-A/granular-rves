"""Integration tests for nonlinear hyperelastic finite-element solves."""

import numpy as np
import pytest
from dolfinx import fem, mesh
from mpi4py import MPI

from granular_rves.mechanics.constitutive.neo_hookean import NeoHookean
from granular_rves.mechanics.kinematics.finite_strain import (
    FiniteStrainKinematics,
)
from granular_rves.numerical.formulation.hyperelasticity import (
    HyperelasticityFormulation,
)
from granular_rves.numerical.solver.nonlinear import (
    InvalidDeformationError,
    NonlinearSteadySolver,
)


def create_hyperelastic_problem():
    """Create a two-dimensional Neo-Hookean test problem."""
    domain = mesh.create_unit_square(MPI.COMM_WORLD, 8, 8)

    mesh_data = type("MeshData", (), {"mesh": domain})()

    return HyperelasticityFormulation(
        mesh_data=mesh_data,
        kinematics=FiniteStrainKinematics(),
        constitutive=NeoHookean(
            youngs_modulus=1.0e6,
            poisson_ratio=0.3,
        ),
    )


def test_nonlinear_solver_converges_for_neo_hookean_material():
    """Verify Newton convergence under prescribed axial extension."""
    formulation = create_hyperelastic_problem()
    V = formulation.function_space

    zero = fem.Function(V)

    prescribed = fem.Function(V)
    prescribed.interpolate(
        lambda x: np.vstack((
            0.05 * np.ones(x.shape[1]),
            np.zeros(x.shape[1]),
        ))
    )

    left_dofs = fem.locate_dofs_geometrical(
        V,
        lambda x: np.isclose(x[0], 0.0),
    )
    right_dofs = fem.locate_dofs_geometrical(
        V,
        lambda x: np.isclose(x[0], 1.0),
    )

    boundary_conditions = [
        fem.dirichletbc(zero, left_dofs),
        fem.dirichletbc(prescribed, right_dofs),
    ]

    solver = NonlinearSteadySolver(
        formulation=formulation,
        boundary_conditions=boundary_conditions,
        maximum_iterations=25,
        relative_tolerance=1.0e-8,
        absolute_tolerance=1.0e-10,
    )

    state = solver.create_initial_state()
    state = solver.solve(state)
    solution = state.displacement

    assert isinstance(solution, fem.Function)
    assert solver.converged
    assert solver.iterations > 0
    assert np.all(np.isfinite(solution.x.array))

    block_size = V.dofmap.index_map_bs
    left_scalar_dofs = (
        block_size * left_dofs[:, None]
        + np.arange(block_size)[None, :]
    ).ravel()
    right_scalar_dofs = (
        block_size * right_dofs[:, None]
        + np.arange(block_size)[None, :]
    ).ravel()

    assert np.allclose(solution.x.array[left_scalar_dofs], 0.0)
    assert np.allclose(
        solution.x.array[right_scalar_dofs],
        prescribed.x.array[right_scalar_dofs],
    )



def test_nonlinear_solver_rejects_invalid_initial_deformation():
    """Reject an initial state with non-positive sampled Jacobian."""
    formulation = create_hyperelastic_problem()
    V = formulation.function_space

    zero = fem.Function(V)
    prescribed = fem.Function(V)
    prescribed.interpolate(
        lambda x: np.vstack(
            (
                -1.1 * np.ones(x.shape[1]),
                np.zeros(x.shape[1]),
            )
        )
    )

    left_dofs = fem.locate_dofs_geometrical(
        V, lambda x: np.isclose(x[0], 0.0)
    )
    right_dofs = fem.locate_dofs_geometrical(
        V, lambda x: np.isclose(x[0], 1.0)
    )

    solver = NonlinearSteadySolver(
        formulation=formulation,
        boundary_conditions=[
            fem.dirichletbc(zero, left_dofs),
            fem.dirichletbc(prescribed, right_dofs),
        ],
        check_deformation=True,
    )

    state = solver.create_initial_state()
    original_displacement = state.displacement.x.array.copy()
    original_multipliers = state.constraint_multipliers.copy()

    with pytest.raises(InvalidDeformationError) as error:
        solver.solve(state)

    np.testing.assert_array_equal(
        state.displacement.x.array, original_displacement
    )
    np.testing.assert_array_equal(
        state.constraint_multipliers, original_multipliers
    )
    assert error.value.iteration == 0
    assert error.value.report.nonpositive_count > 0
    assert not error.value.report.valid
