"""Canonical strain measures for continuum mechanics.

The functions in this module construct symbolic UFL expressions.
"""

from __future__ import annotations

from typing import Any

import ufl

from granular_rves.mechanics.kinematics.deformation import (
    left_cauchy_green,
    right_cauchy_green,
)


def infinitesimal_strain(displacement: Any) -> Any:
    """Compute the infinitesimal (small) strain tensor.

    The infinitesimal strain is the symmetric part of the displacement
    gradient.

    .. math::

        \\boldsymbol{\\varepsilon}
        = \\frac{1}{2}
          \\left(
              \\operatorname{grad}\\mathbf{u}
              + \\operatorname{grad}\\mathbf{u}^{T}
          \\right)

    Parameters
    ----------
    displacement
        Displacement field represented as a UFL vector expression.
        The gradient is taken with respect to the coordinates used by
        the supplied function space.

    Returns
    -------
    ufl.core.expr.Expr
        Symmetric second-order infinitesimal strain tensor
        :math:`\\boldsymbol{\\varepsilon}`.

    Notes
    -----
    This measure is appropriate for infinitesimal displacement gradients.
    It is not objective under finite rigid-body rotations.
    """
    return ufl.sym(ufl.grad(displacement))


def green_lagrange_strain(deformation_gradient: Any) -> Any:
    """Compute the Green--Lagrange strain tensor.

    The Green--Lagrange strain measures deformation relative to the
    reference configuration and is work-conjugate to the second
    Piola--Kirchhoff stress.

    .. math::

        \\mathbf{E}
        = \\frac{1}{2}(\\mathbf{C}-\\mathbf{I})
        = \\frac{1}{2}
          (\\mathbf{F}^{T}\\mathbf{F}-\\mathbf{I})

    Parameters
    ----------
    deformation_gradient
        Deformation-gradient tensor :math:`\\mathbf{F}`.

    Returns
    -------
    ufl.core.expr.Expr
        Material strain tensor :math:`\\mathbf{E}`.

    Notes
    -----
    This measure is objective under superposed rigid-body rotations.
    The function accepts :math:`\\mathbf{F}`, not :math:`\\mathbf{C}`.
    """
    dimension = deformation_gradient.ufl_shape[0]
    identity = ufl.Identity(dimension)
    right_tensor = right_cauchy_green(deformation_gradient)

    return 0.5 * (right_tensor - identity)


def euler_almansi_strain(deformation_gradient: Any) -> Any:
    """Compute the Euler--Almansi strain tensor.

    The Euler--Almansi strain is a finite-strain measure expressed in
    the current configuration.

    .. math::

        \\mathbf{e}
        = \\frac{1}{2}
          (\\mathbf{I}-\\mathbf{b}^{-1})

    where :math:`\\mathbf{b}=\\mathbf{F}\\mathbf{F}^{T}` is the left
    Cauchy--Green tensor.

    Parameters
    ----------
    deformation_gradient
        Invertible deformation-gradient tensor :math:`\\mathbf{F}`.

    Returns
    -------
    ufl.core.expr.Expr
        Spatial strain tensor :math:`\\mathbf{e}`.

    Notes
    -----
    The deformation gradient must be nonsingular for this expression
    to be defined. This function constructs a symbolic inverse and
    does not check nonsingularity at runtime.
    """
    dimension = deformation_gradient.ufl_shape[0]
    identity = ufl.Identity(dimension)
    left_tensor = left_cauchy_green(deformation_gradient)

    return 0.5 * (identity - ufl.inv(left_tensor))
