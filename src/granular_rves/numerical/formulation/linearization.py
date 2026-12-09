"""Consistent linearization utilities for variational formulations.

This module provides tools for deriving a consistent tangent operator
from a nonlinear variational residual using UFL automatic differentiation.
"""

import ufl


class ConsistentTangent:
    """Construct the consistent tangent of a variational residual.

    The tangent is obtained by differentiating a residual form with respect
    to its nonlinear state variable in the direction of a trial function.

    Parameters
    ----------
    residual : ufl.Form
        Nonlinear variational residual, including its test function.
    state : dolfinx.fem.Function
        Current nonlinear solution field with respect to which the residual
        is differentiated.

    Notes
    -----
    This class constructs the symbolic UFL Jacobian. It does not assemble
    the Jacobian into a PETSc matrix or apply boundary conditions. Those
    operations belong to the nonlinear solver.

    The resulting tangent is consistent with the supplied residual,
    provided that the residual correctly represents the governing equations
    and constitutive response.
    """

    def __init__(self, residual, state):
        """Initialize the consistent tangent evaluator."""
        self.residual = residual
        self.state = state

    def form(self):
        """Return the symbolic consistent tangent form.

        Returns
        -------
        ufl.Form
            Derivative of the residual with respect to the state variable,
            evaluated in the direction of a trial function.
        """
        increment = ufl.TrialFunction(self.state.function_space)
        return ufl.derivative(self.residual, self.state, increment)
