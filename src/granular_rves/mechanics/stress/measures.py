"""Canonical stress measures and transformations for continuum mechanics."""

import ufl


def first_piola_kirchhoff_stress(
    deformation_gradient: ufl.core.expr.Expr,
    second_piola_kirchhoff_stress: ufl.core.expr.Expr,
) -> ufl.core.expr.Expr:
    r"""Return the first Piola–Kirchhoff stress.

    The first Piola–Kirchhoff stress is the two-point stress measure
    mapping reference-configuration area vectors to current-configuration
    force vectors.

    It is obtained from the second Piola–Kirchhoff stress by

    .. math::

        P = F S.

    Parameters
    ----------
    deformation_gradient
        Deformation gradient :math:`F`, mapping reference to current
        configuration.
    second_piola_kirchhoff_stress
        Second Piola–Kirchhoff stress :math:`S`, expressed in the
        reference configuration.

    Returns
    -------
    ufl.core.expr.Expr
        First Piola–Kirchhoff stress :math:`P`.
    """
    return deformation_gradient * second_piola_kirchhoff_stress


def second_piola_kirchhoff_stress(
    deformation_gradient: ufl.core.expr.Expr,
    first_piola_kirchhoff_stress: ufl.core.expr.Expr,
) -> ufl.core.expr.Expr:
    r"""Return the second Piola–Kirchhoff stress from the first Piola stress.

    The second Piola–Kirchhoff stress is a material stress measure,
    expressed in the reference configuration.

    It is obtained from the first Piola–Kirchhoff stress by

    .. math::

        S = F^{-1} P.

    Parameters
    ----------
    deformation_gradient
        Deformation gradient :math:`F`.
    first_piola_kirchhoff_stress
        First Piola–Kirchhoff stress :math:`P`.

    Returns
    -------
    ufl.core.expr.Expr
        Second Piola–Kirchhoff stress :math:`S`.
    """
    return ufl.inv(deformation_gradient) * first_piola_kirchhoff_stress


def kirchhoff_stress(
    deformation_gradient: ufl.core.expr.Expr,
    second_piola_kirchhoff_stress: ufl.core.expr.Expr,
) -> ufl.core.expr.Expr:
    r"""Return the Kirchhoff stress from the second Piola–Kirchhoff stress.

    The Kirchhoff stress is a spatial stress measure related to the
    second Piola–Kirchhoff stress by push-forward:

    .. math::

        \tau = F S F^T.

    It is also related to the Cauchy stress by :math:`\tau = J\sigma`.

    Parameters
    ----------
    deformation_gradient
        Deformation gradient :math:`F`.
    second_piola_kirchhoff_stress
        Second Piola–Kirchhoff stress :math:`S`.

    Returns
    -------
    ufl.core.expr.Expr
        Kirchhoff stress :math:`\tau`.
    """
    return (
        deformation_gradient
        * second_piola_kirchhoff_stress
        * ufl.transpose(deformation_gradient)
    )


def cauchy_stress(
    deformation_gradient: ufl.core.expr.Expr,
    second_piola_kirchhoff_stress: ufl.core.expr.Expr,
) -> ufl.core.expr.Expr:
    r"""Return the Cauchy stress from the second Piola–Kirchhoff stress.

    The Cauchy stress is the spatial stress measure, defined as force
    per unit current area. It is the push-forward of the second
    Piola–Kirchhoff stress divided by the volume ratio:

    .. math::

        \sigma = \frac{1}{J} F S F^T,

    where :math:`J = \det F`.

    Parameters
    ----------
    deformation_gradient
        Deformation gradient :math:`F`.
    second_piola_kirchhoff_stress
        Second Piola–Kirchhoff stress :math:`S`.

    Returns
    -------
    ufl.core.expr.Expr
        Cauchy stress :math:`\sigma`.
    """
    jacobian = ufl.det(deformation_gradient)
    return (
        deformation_gradient
        * second_piola_kirchhoff_stress
        * ufl.transpose(deformation_gradient)
        / jacobian
    )


def cauchy_stress_from_first_piola(
    deformation_gradient: ufl.core.expr.Expr,
    first_piola_kirchhoff_stress: ufl.core.expr.Expr,
) -> ufl.core.expr.Expr:
    r"""Return the Cauchy stress from the first Piola–Kirchhoff stress.

    The transformation is

    .. math::

        \sigma = \frac{1}{J} P F^T.

    Parameters
    ----------
    deformation_gradient
        Deformation gradient :math:`F`.
    first_piola_kirchhoff_stress
        First Piola–Kirchhoff stress :math:`P`.

    Returns
    -------
    ufl.core.expr.Expr
        Cauchy stress :math:`\sigma`.
    """
    jacobian = ufl.det(deformation_gradient)
    return (
        first_piola_kirchhoff_stress
        * ufl.transpose(deformation_gradient)
        / jacobian
    )


def first_piola_kirchhoff_stress_from_cauchy(
    deformation_gradient: ufl.core.expr.Expr,
    cauchy_stress: ufl.core.expr.Expr,
) -> ufl.core.expr.Expr:
    r"""Return the first Piola–Kirchhoff stress from the Cauchy stress.

    The pull-back transformation is

    .. math::

        P = J \sigma F^{-T}.

    Parameters
    ----------
    deformation_gradient
        Deformation gradient :math:`F`.
    cauchy_stress
        Cauchy stress :math:`\sigma`, expressed in the current
        configuration.

    Returns
    -------
    ufl.core.expr.Expr
        First Piola–Kirchhoff stress :math:`P`.
    """
    jacobian = ufl.det(deformation_gradient)
    return (
        jacobian
        * cauchy_stress
        * ufl.transpose(ufl.inv(deformation_gradient))
    )


def second_piola_kirchhoff_stress_from_cauchy(
    deformation_gradient: ufl.core.expr.Expr,
    cauchy_stress: ufl.core.expr.Expr,
) -> ufl.core.expr.Expr:
    r"""Return the second Piola–Kirchhoff stress from the Cauchy stress.

    The pull-back transformation is

    .. math::

        S = J F^{-1} \sigma F^{-T}.

    Parameters
    ----------
    deformation_gradient
        Deformation gradient :math:`F`.
    cauchy_stress
        Cauchy stress :math:`\sigma`, expressed in the current
        configuration.

    Returns
    -------
    ufl.core.expr.Expr
        Second Piola–Kirchhoff stress :math:`S`.
    """
    inverse_deformation_gradient = ufl.inv(deformation_gradient)
    jacobian = ufl.det(deformation_gradient)
    return (
        jacobian
        * inverse_deformation_gradient
        * cauchy_stress
        * ufl.transpose(inverse_deformation_gradient)
    )


def kirchhoff_stress_from_cauchy(
    deformation_gradient: ufl.core.expr.Expr,
    cauchy_stress: ufl.core.expr.Expr,
) -> ufl.core.expr.Expr:
    r"""Return the Kirchhoff stress from the Cauchy stress.

    The relationship is

    .. math::

        \tau = J \sigma.

    Parameters
    ----------
    deformation_gradient
        Deformation gradient :math:`F`, used to calculate :math:`J`.
    cauchy_stress
        Cauchy stress :math:`\sigma`.

    Returns
    -------
    ufl.core.expr.Expr
        Kirchhoff stress :math:`\tau`.
    """
    return ufl.det(deformation_gradient) * cauchy_stress


def von_mises_stress(cauchy_stress: ufl.core.expr.Expr) -> ufl.core.expr.Expr:
    r"""Return the von Mises equivalent stress from Cauchy stress.

    The von Mises stress is the scalar equivalent stress associated with
    the deviatoric part of the three-dimensional Cauchy stress tensor.

    .. math::

        \sigma_\mathrm{vm}
        = \sqrt{\frac{3}{2}\operatorname{dev}(\sigma):
          \operatorname{dev}(\sigma)}

    Parameters
    ----------
    cauchy_stress
        Three-dimensional Cauchy stress tensor.

    Returns
    -------
    ufl.core.expr.Expr
        Scalar von Mises equivalent stress.
    """
    if cauchy_stress.ufl_shape != (3, 3):
        raise ValueError("Von Mises stress requires a 3D stress tensor.")

    deviatoric_stress = ufl.dev(cauchy_stress)
    return ufl.sqrt(1.5 * ufl.inner(deviatoric_stress, deviatoric_stress))
