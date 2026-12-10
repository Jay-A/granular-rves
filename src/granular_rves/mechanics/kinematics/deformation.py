"""Canonical deformation measures for continuum mechanics.

All functions in this module construct symbolic UFL expressions. They do
not evaluate fields or assemble finite-element forms.
"""

from __future__ import annotations

from typing import Any

import ufl


def deformation_gradient(displacement: Any) -> Any:
    """Compute the deformation gradient.

    The deformation gradient maps material line elements in the reference
    configuration to line elements in the current configuration.

    .. math::

        \\mathbf{F} = \\mathbf{I} + \\operatorname{Grad}_X \\mathbf{u}

    Parameters
    ----------
    displacement
        Displacement field :math:`\\mathbf{u}=\\mathbf{x}-\\mathbf{X}`,
        represented as a UFL vector expression. Its gradient is taken
        with respect to reference coordinates.

    Returns
    -------
    ufl.core.expr.Expr
        Second-order deformation-gradient tensor :math:`\\mathbf{F}`.

    Notes
    -----
    This is a symbolic operation. It does not check whether the resulting
    deformation is orientation-preserving or whether its Jacobian is
    positive. Those conditions must be enforced by the formulation and
    nonlinear solution procedure.
    """
    dimension = displacement.ufl_shape[0]
    identity = ufl.Identity(dimension)

    return identity + ufl.grad(displacement)


def jacobian(deformation_gradient: Any) -> Any:
    """Compute the Jacobian of the deformation.

    The Jacobian is the local volume ratio between the current and
    reference configurations.

    .. math::

        J = \\det(\\mathbf{F})
          = \\frac{\\mathrm{d}v}{\\mathrm{d}V}

    Parameters
    ----------
    deformation_gradient
        Deformation-gradient tensor :math:`\\mathbf{F}`.

    Returns
    -------
    ufl.core.expr.Expr
        Scalar Jacobian :math:`J`.

    Notes
    -----
    An orientation-preserving deformation requires :math:`J>0`.
    This function constructs the determinant expression but does not
    enforce that inequality.
    """
    return ufl.det(deformation_gradient)


def right_cauchy_green(deformation_gradient: Any) -> Any:
    """Compute the right Cauchy--Green deformation tensor.

    The right Cauchy--Green tensor describes deformation relative to the
    reference configuration.

    .. math::

        \\mathbf{C} = \\mathbf{F}^{T}\\mathbf{F}

    Parameters
    ----------
    deformation_gradient
        Deformation-gradient tensor :math:`\\mathbf{F}`.

    Returns
    -------
    ufl.core.expr.Expr
        Symmetric, material deformation tensor :math:`\\mathbf{C}`.

    Notes
    -----
    For an invertible deformation gradient, :math:`\\mathbf{C}` is
    positive definite.
    """
    return ufl.transpose(deformation_gradient) * deformation_gradient


def left_cauchy_green(deformation_gradient: Any) -> Any:
    """Compute the left Cauchy--Green deformation tensor.

    The left Cauchy--Green tensor describes deformation relative to the
    current configuration.

    .. math::

        \\mathbf{b} = \\mathbf{F}\\mathbf{F}^{T}

    Parameters
    ----------
    deformation_gradient
        Deformation-gradient tensor :math:`\\mathbf{F}`.

    Returns
    -------
    ufl.core.expr.Expr
        Symmetric, spatial deformation tensor :math:`\\mathbf{b}`.

    Notes
    -----
    For an invertible deformation gradient, :math:`\\mathbf{b}` is
    positive definite.
    """
    return deformation_gradient * ufl.transpose(deformation_gradient)
