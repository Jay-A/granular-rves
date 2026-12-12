"""Tests for frictionless penalty contact."""

import basix
import numpy as np
import pytest
import ufl
from dolfinx import default_scalar_type, fem, mesh
from mpi4py import MPI

from granular_rves.mechanics.contact.frictionless import FrictionlessContact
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


@pytest.mark.parametrize(
    ("gap_value", "expected_pressure"),
    [
        (0.2, 0.0),
        (0.0, 0.0),
        (-0.1, 10.0),
        (-0.5, 50.0),
    ],
)
def test_normal_pressure(domain, gap_value, expected_pressure):
    """Verify unilateral compressive penalty pressure."""
    contact = FrictionlessContact(penalty_stiffness=100.0)
    one = fem.Constant(domain, default_scalar_type(1.0))
    gap = fem.Constant(domain, default_scalar_type(gap_value))

    pressure = contact.normal_pressure(gap)

    assert evaluate_expression(pressure, domain) == pytest.approx(
        expected_pressure,
    )


def test_traction_follows_contact_normal(domain):
    """Verify contact traction acts along the supplied normal."""
    contact = FrictionlessContact(penalty_stiffness=100.0)
    one = fem.Constant(domain, default_scalar_type(1.0))

    gap = -0.1 * one
    normal = ufl.as_vector((0.0 * one, 0.0 * one, one))

    traction = contact.traction(gap, normal)

    np.testing.assert_allclose(
        evaluate_expression(traction, domain),
        (0.0, 0.0, 10.0),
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
def test_invalid_penalty_stiffness(penalty_stiffness):
    """Reject invalid penalty stiffness values."""
    with pytest.raises(ValueError, match="penalty_stiffness"):
        FrictionlessContact(penalty_stiffness)


def test_penalty_stiffness_is_stored_as_float():
    """Normalize a valid penalty stiffness to float."""
    contact = FrictionlessContact(100)

    assert contact.penalty_stiffness == 100.0
    assert isinstance(contact.penalty_stiffness, float)


def test_frictionless_traction_has_no_tangential_component(domain):
    """Verify that frictionless contact transmits no tangential traction."""
    contact = FrictionlessContact(penalty_stiffness=100.0)

    one = fem.Constant(domain, default_scalar_type(1.0))
    gap = -0.1 * one

    normal = ufl.as_vector((0.0 * one, 0.0 * one, one))
    tangent = ufl.as_vector((one, 0.0 * one, 0.0 * one))

    traction = contact.traction(gap, normal)
    tangential_traction = ufl.dot(traction, tangent)

    assert evaluate_expression(
        tangential_traction,
        domain,
    ) == pytest.approx(0.0, abs=1.0e-12)
