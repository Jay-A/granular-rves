"""Tests for consistent linearization of variational residuals."""

from mpi4py import MPI
from dolfinx import fem, mesh
import ufl

from granular_rves.numerical.formulation.linearization import ConsistentTangent


def create_test_problem():
    """Create a vector-valued finite-element space and nonlinear residual."""
    domain = mesh.create_unit_square(MPI.COMM_SELF, 2, 2)

    function_space = fem.functionspace(
        domain,
        ("Lagrange", 1, (domain.geometry.dim,)),
    )

    displacement = fem.Function(function_space)
    test_function = ufl.TestFunction(function_space)

    # Nonlinear residual with an explicit dependence on displacement.
    residual = ufl.inner(
        (1.0 + ufl.inner(displacement, displacement)) * displacement,
        test_function,
    ) * ufl.dx(domain=domain)

    return function_space, displacement, residual


def test_consistent_tangent_returns_ufl_form():
    """The tangent evaluator should return a valid UFL form."""
    _, displacement, residual = create_test_problem()

    tangent = ConsistentTangent(residual, displacement)

    tangent_form = tangent.form()

    assert isinstance(tangent_form, ufl.Form)


def test_consistent_tangent_has_bilinear_arguments():
    """The tangent should contain test and trial arguments."""
    _, displacement, residual = create_test_problem()

    tangent_form = ConsistentTangent(residual, displacement).form()

    arguments = tangent_form.arguments()

    assert len(arguments) == 2
    assert {argument.number() for argument in arguments} == {0, 1}


def test_consistent_tangent_depends_on_nonlinear_state():
    """The nonlinear state should remain a coefficient in the tangent."""
    _, displacement, residual = create_test_problem()

    tangent_form = ConsistentTangent(residual, displacement).form()

    assert displacement in tangent_form.coefficients()


def test_consistent_tangent_uses_expected_function_space():
    """The tangent arguments should belong to the state function space."""
    function_space, displacement, residual = create_test_problem()

    tangent_form = ConsistentTangent(residual, displacement).form()

    for argument in tangent_form.arguments():
        assert argument.ufl_function_space() == function_space


