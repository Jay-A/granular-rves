"""Tests for contact kinematic quantities."""

import basix
import numpy as np
import pytest
import ufl
from dolfinx import default_scalar_type, fem, mesh
from mpi4py import MPI

from granular_rves.mechanics.contact.kinematics import (
    normal_gap,
    tangential_relative_displacement,
)
from granular_rves.numerical.expressions import create_compatible_expression


@pytest.fixture
def domain():
    return mesh.create_unit_cube(MPI.COMM_SELF, 1, 1, 1)


def evaluate_expression(expression, domain):
    """Evaluate a UFL expression at reference-cell quadrature points."""
    points, _ = basix.make_quadrature(domain.basix_cell(), degree=1)
    evaluator = create_compatible_expression(
        expression,
        points,
        domain.comm,
    )
    cells = np.array([0], dtype=np.int32)
    return evaluator.eval(domain, cells)[0, 0]


def test_normal_gap(domain):
    """Verify signed normal separation."""
    one = fem.Constant(domain, default_scalar_type(1.0))
    normal = ufl.as_vector((0.0 * one, 0.0 * one, one))

    separated = normal_gap(
        ufl.as_vector((0.0 * one, 0.0 * one, 0.2 * one)),
        normal,
    )
    penetrating = normal_gap(
        ufl.as_vector((0.0 * one, 0.0 * one, -0.1 * one)),
        normal,
    )

    assert evaluate_expression(separated, domain) == pytest.approx(0.2)
    assert evaluate_expression(penetrating, domain) == pytest.approx(-0.1)


def test_tangential_relative_displacement(domain):
    """Verify projection onto the contact tangent plane."""
    one = fem.Constant(domain, default_scalar_type(1.0))
    normal = ufl.as_vector((0.0 * one, 0.0 * one, one))
    relative_displacement = ufl.as_vector(
        (0.3 * one, 0.4 * one, 0.5 * one)
    )

    tangential = tangential_relative_displacement(
        relative_displacement,
        normal,
    )

    np.testing.assert_allclose(
        evaluate_expression(tangential, domain),
        (0.3, 0.4, 0.0),
    )
