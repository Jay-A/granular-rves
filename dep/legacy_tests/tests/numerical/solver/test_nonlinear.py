"""Tests for the nonlinear steady-state finite-element solver."""

import numpy as np
import ufl
from dolfinx import fem, mesh
from mpi4py import MPI

from granular_rves.numerical.solver.nonlinear import NonlinearSteadySolver


class _NonlinearTestFormulation:
    """Scalar nonlinear diffusion-reaction problem."""

    def __init__(self):
        self.mesh = mesh.create_unit_square(MPI.COMM_WORLD, 4, 4)
        self.function_space = fem.functionspace(self.mesh, ("Lagrange", 1))

    def residual_form(self, state):
        test = ufl.TestFunction(self.function_space)
        return (
            ufl.inner(ufl.grad(state), ufl.grad(test))
            + state**3 * test
        ) * ufl.dx(domain=self.mesh)

    def jacobian_form(self, state):
        increment = ufl.TrialFunction(self.function_space)
        return ufl.derivative(self.residual_form(state), state, increment)


def test_nonlinear_solver_converges_with_prescribed_displacement():
    """Verify Newton convergence with nonzero Dirichlet data."""
    formulation = _NonlinearTestFormulation()
    V = formulation.function_space

    prescribed = fem.Function(V)
    prescribed.interpolate(lambda x: 0.1 + 0.1 * x[0])

    boundary_dofs = fem.locate_dofs_geometrical(
        V, lambda x: np.isclose(x[0], 0.0)
    )
    boundary_condition = fem.dirichletbc(prescribed, boundary_dofs)

    solver = NonlinearSteadySolver(
        formulation=formulation,
        boundary_conditions=[boundary_condition],
    )

    state = solver.create_initial_state()
    state = solver.solve(state)
    solution = state.displacement

    assert isinstance(solution, fem.Function)
    assert solver.converged
    assert solver.iterations > 0
    assert np.all(np.isfinite(solution.x.array))
    assert np.allclose(
        solution.x.array[boundary_dofs],
        prescribed.x.array[boundary_dofs],
    )
