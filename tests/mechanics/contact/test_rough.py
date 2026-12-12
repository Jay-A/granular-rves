"""Tests for perfectly rough penalty contact."""

import basix
import numpy as np
import pytest
import ufl
from dolfinx import default_scalar_type, fem, mesh
from mpi4py import MPI

from granular_rves.mechanics.contact.rough import RoughContact
from granular_rves.numerical.expressions import create_compatible_expression


@pytest.fixture
def domain():
    """Create a small three-dimensional evaluation mesh."""
    return mesh.create_unit_cube(MPI.COMM_SELF, 1, 1, 1)


def evaluate_expression(expression, domain):
    """Evaluate a UFL expression at a reference-cell quadrature point."""
    points, _ = basix.make_quadrature(domain.basix_cell(), degree=1)
    evaluator = create_compatible_expression(
        expression,
        points,
        domain.comm,
    )
    cells = np.array([0], dtype=np.int32)
    return evaluator.eval(domain, cells)[0, 0]


@pytest.fixture
def contact():
    """Create a rough contact law with known penalty parameters."""
    return RoughContact(
        penalty_stiffness=100.0,
        tangential_penalty_stiffness=200.0,
    )


def test_normal_pressure(domain, contact):
    """Verify unilateral compressive normal pressure."""
    one = fem.Constant(domain, default_scalar_type(1.0))

    cases = (
        (0.2, 0.0),
        (0.0, 0.0),
        (-0.1, 10.0),
        (-0.5, 50.0),
    )

    for gap_value, expected_pressure in cases:
        gap = fem.Constant(
            domain,
            default_scalar_type(gap_value),
        )
        pressure = contact.normal_pressure(gap)

        assert evaluate_expression(
            pressure,
            domain,
        ) == pytest.approx(expected_pressure)


def test_tangential_traction_opposes_relative_displacement(domain, contact):
    """Verify that sticking traction opposes tangential displacement."""
    one = fem.Constant(domain, default_scalar_type(1.0))
    gap = -0.1 * one

    tangential_displacement = ufl.as_vector(
        (0.03 * one, -0.02 * one, 0.0 * one)
    )

    traction = contact.tangential_traction(
        gap,
        tangential_displacement,
    )

    np.testing.assert_allclose(
        evaluate_expression(traction, domain),
        (-6.0, 4.0, 0.0),
    )


def test_tangential_traction_is_zero_when_separated(domain, contact):
    """Verify that tangential sticking is inactive while separated."""
    one = fem.Constant(domain, default_scalar_type(1.0))
    gap = 0.1 * one

    tangential_displacement = ufl.as_vector(
        (0.03 * one, -0.02 * one, 0.0 * one)
    )

    traction = contact.tangential_traction(
        gap,
        tangential_displacement,
    )

    np.testing.assert_allclose(
        evaluate_expression(traction, domain),
        (0.0, 0.0, 0.0),
        atol=1.0e-12,
    )



def test_tangential_traction_is_active_at_zero_gap(domain, contact):
    """Verify sticking stiffness is active at initial contact."""
    one = fem.Constant(domain, default_scalar_type(1.0))
    gap = 0.0 * one
    tangential_displacement = ufl.as_vector(
        (0.03 * one, -0.02 * one, 0.0 * one)
    )

    traction = contact.tangential_traction(
        gap,
        tangential_displacement,
    )

    np.testing.assert_allclose(
        evaluate_expression(traction, domain),
        (-6.0, 4.0, 0.0),
    )

def test_combined_traction(domain, contact):
    """Verify combined normal and tangential contact traction."""
    one = fem.Constant(domain, default_scalar_type(1.0))
    gap = -0.1 * one

    normal = ufl.as_vector(
        (0.0 * one, 0.0 * one, -one)
    )
    tangential_displacement = ufl.as_vector(
        (0.03 * one, -0.02 * one, 0.0 * one)
    )

    traction = contact.traction(
        gap,
        normal,
        tangential_displacement,
    )

    np.testing.assert_allclose(
        evaluate_expression(traction, domain),
        (-6.0, 4.0, -10.0),
    )


@pytest.mark.parametrize(
    "penalty_stiffness",
    [
        0.0,
        -1.0,
        float("inf"),
        float("-inf"),
        float("nan"),
        True,
        "100.0",
    ],
)
def test_invalid_normal_penalty_stiffness(penalty_stiffness):
    """Reject invalid normal penalty stiffness values."""
    with pytest.raises(ValueError, match="penalty_stiffness"):
        RoughContact(
            penalty_stiffness=penalty_stiffness,
            tangential_penalty_stiffness=200.0,
        )


@pytest.mark.parametrize(
    "tangential_penalty_stiffness",
    [
        0.0,
        -1.0,
        float("inf"),
        float("-inf"),
        float("nan"),
        True,
        "200.0",
    ],
)
def test_invalid_tangential_penalty_stiffness(
    tangential_penalty_stiffness,
):
    """Reject invalid tangential penalty stiffness values."""
    with pytest.raises(ValueError, match="tangential_penalty_stiffness"):
        RoughContact(
            penalty_stiffness=100.0,
            tangential_penalty_stiffness=tangential_penalty_stiffness,
        )


def test_penalty_stiffnesses_are_stored_as_floats():
    """Normalize valid penalty stiffnesses to floats."""
    contact = RoughContact(
        penalty_stiffness=100,
        tangential_penalty_stiffness=200,
    )

    assert contact.penalty_stiffness == 100.0
    assert isinstance(contact.penalty_stiffness, float)

    assert contact.tangential_penalty_stiffness == 200.0
    assert isinstance(contact.tangential_penalty_stiffness, float)
