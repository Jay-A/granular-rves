"""Tests for nonlinear solver state."""

import numpy as np
import pytest
from dolfinx import fem, mesh
from mpi4py import MPI

from granular_rves.numerical.state import NonlinearState


@pytest.fixture
def nonlinear_state():
    domain = mesh.create_unit_square(MPI.COMM_SELF, 2, 2)
    function_space = fem.functionspace(
        domain,
        ("Lagrange", 1, (2,)),
    )

    displacement = fem.Function(function_space)
    displacement.x.array[:] = np.arange(
        displacement.x.array.size,
        dtype=float,
    )
    displacement.x.scatter_forward()

    return NonlinearState(
        displacement=displacement,
        constraint_multipliers=np.array([1.5, -2.0]),
    )


def test_copy_preserves_state(nonlinear_state):
    copied = nonlinear_state.copy()

    np.testing.assert_array_equal(
        copied.displacement.x.array,
        nonlinear_state.displacement.x.array,
    )
    np.testing.assert_array_equal(
        copied.constraint_multipliers,
        nonlinear_state.constraint_multipliers,
    )


def test_copy_is_independent(nonlinear_state):
    copied = nonlinear_state.copy()

    copied.displacement.x.array[:] = 0.0
    copied.constraint_multipliers[:] = 0.0

    assert not np.array_equal(
        copied.displacement.x.array,
        nonlinear_state.displacement.x.array,
    )
    assert not np.array_equal(
        copied.constraint_multipliers,
        nonlinear_state.constraint_multipliers,
    )
