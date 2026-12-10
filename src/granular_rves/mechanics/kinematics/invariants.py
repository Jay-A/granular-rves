"""Principal invariants of second-order tensors."""

from __future__ import annotations

from typing import Any

import ufl


def first_invariant(tensor: Any) -> Any:
    """Compute the first principal invariant of a second-order tensor.

    .. math::

        I_1 = \\operatorname{tr}(\\mathbf{A})

    Parameters
    ----------
    tensor
        Second-order tensor :math:`\\mathbf{A}` represented as a UFL
        expression.

    Returns
    -------
    ufl.core.expr.Expr
        Scalar trace :math:`I_1`.

    Notes
    -----
    When applied to the right Cauchy--Green tensor, this is the first
    invariant commonly used in isotropic hyperelasticity.
    """
    return ufl.tr(tensor)


def second_invariant(tensor: Any) -> Any:
    """Compute the second principal invariant of a second-order tensor.

    .. math::

        I_2
        = \\frac{1}{2}
          \\left[
              (\\operatorname{tr}\\mathbf{A})^2
              - \\operatorname{tr}(\\mathbf{A}^2)
          \\right]

    Parameters
    ----------
    tensor
        Second-order tensor :math:`\\mathbf{A}` represented as a UFL
        expression.

    Returns
    -------
    ufl.core.expr.Expr
        Scalar second invariant :math:`I_2`.

    Notes
    -----
    For a three-dimensional tensor, this is the sum of the three
    pairwise products of its eigenvalues. For a symmetric tensor,
    it is independent of the choice of orthonormal basis.
    """
    trace = ufl.tr(tensor)

    return 0.5 * (trace**2 - ufl.tr(tensor * tensor))


def third_invariant(tensor: Any) -> Any:
    """Compute the third principal invariant of a second-order tensor.

    .. math::

        I_3 = \\det(\\mathbf{A})

    Parameters
    ----------
    tensor
        Second-order tensor :math:`\\mathbf{A}` represented as a UFL
        expression.

    Returns
    -------
    ufl.core.expr.Expr
        Scalar determinant :math:`I_3`.

    Notes
    -----
    When applied to the right Cauchy--Green tensor,
    :math:`I_3=J^2`, where :math:`J=\\det(\\mathbf{F})`.
    """
    return ufl.det(tensor)
