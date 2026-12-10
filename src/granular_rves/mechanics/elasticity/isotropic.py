"""Canonical isotropic linear-elastic constitutive operations."""

import ufl


def isotropic_linear_elastic_stress(
    strain: ufl.core.expr.Expr,
    lame_first_parameter: float,
    shear_modulus: float,
) -> ufl.core.expr.Expr:
    r"""Calculate isotropic linear-elastic stress from infinitesimal strain.

    The constitutive equation is

    .. math::

        \boldsymbol{\sigma}
        = \lambda\,\operatorname{tr}(\boldsymbol{\varepsilon})\mathbf{I}
          + 2G\boldsymbol{\varepsilon}.

    The stress is the Cauchy stress in the infinitesimal-strain
    approximation.

    Parameters
    ----------
    strain
        Infinitesimal strain tensor :math:`\boldsymbol{\varepsilon}`.
    lame_first_parameter
        First Lamé parameter :math:`\lambda`.
    shear_modulus
        Shear modulus :math:`G`.

    Returns
    -------
    ufl.core.expr.Expr
        Cauchy stress tensor :math:`\boldsymbol{\sigma}`.
    """
    dimension = strain.ufl_shape[0]
    identity = ufl.Identity(dimension)

    return (
        lame_first_parameter * ufl.tr(strain) * identity
        + 2.0 * shear_modulus * strain
    )


def isotropic_elasticity_tensor(
    lame_first_parameter: float,
    shear_modulus: float,
    dimension: int,
) -> ufl.core.expr.Expr:
    r"""Construct the fourth-order isotropic elasticity tensor.

    The components are

    .. math::

        \mathbb{C}_{ijkl}
        = \lambda\delta_{ij}\delta_{kl}
          + G(\delta_{ik}\delta_{jl}+\delta_{il}\delta_{jk}).

    This tensor maps a symmetric infinitesimal strain tensor to
    Cauchy stress through
    :math:`\sigma_{ij}=\mathbb{C}_{ijkl}\varepsilon_{kl}`.

    Parameters
    ----------
    lame_first_parameter
        First Lamé parameter :math:`\lambda`.
    shear_modulus
        Shear modulus :math:`G`.
    dimension
        Spatial dimension of the tensor.

    Returns
    -------
    ufl.core.expr.Expr
        Rank-four UFL elasticity tensor with shape
        ``(dimension, dimension, dimension, dimension)``.
    """
    identity = ufl.Identity(dimension)
    i, j, k, l = ufl.indices(4)

    return ufl.as_tensor(
        lame_first_parameter * identity[i, j] * identity[k, l]
        + shear_modulus
        * (
            identity[i, k] * identity[j, l]
            + identity[i, l] * identity[j, k]
        ),
        (i, j, k, l),
    )
