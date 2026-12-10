"""Canonical parameter conversions for isotropic linear elasticity."""


def _validate_youngs_modulus_and_poisson_ratio(
    youngs_modulus: float,
    poisson_ratio: float,
) -> None:
    """Validate three-dimensional isotropic elastic parameters."""
    if not isinstance(youngs_modulus, (int, float)):
        raise TypeError("youngs_modulus must be a real number.")

    if not isinstance(poisson_ratio, (int, float)):
        raise TypeError("poisson_ratio must be a real number.")

    if youngs_modulus <= 0.0:
        raise ValueError("youngs_modulus must be positive.")

    if not -1.0 < poisson_ratio < 0.5:
        raise ValueError(
            "poisson_ratio must satisfy -1 < poisson_ratio < 0.5."
        )


def shear_modulus_from_youngs_modulus(
    youngs_modulus: float,
    poisson_ratio: float,
) -> float:
    r"""Calculate the shear modulus from Young's modulus and Poisson's ratio.

    For three-dimensional isotropic linear elasticity,

    .. math::

        G = \frac{E}{2(1+\nu)}.

    Parameters
    ----------
    youngs_modulus
        Young's modulus :math:`E`. Must be positive.
    poisson_ratio
        Poisson's ratio :math:`\nu`. Must satisfy
        :math:`-1 < \nu < 0.5`.

    Returns
    -------
    float
        Shear modulus :math:`G`.
    """
    _validate_youngs_modulus_and_poisson_ratio(
        youngs_modulus,
        poisson_ratio,
    )
    return youngs_modulus / (2.0 * (1.0 + poisson_ratio))


def lame_first_parameter_from_youngs_modulus(
    youngs_modulus: float,
    poisson_ratio: float,
) -> float:
    r"""Calculate the first Lamé parameter from :math:`E` and :math:`\nu`.

    For three-dimensional isotropic linear elasticity,

    .. math::

        \lambda =
        \frac{E\nu}{(1+\nu)(1-2\nu)}.

    Parameters
    ----------
    youngs_modulus
        Young's modulus :math:`E`. Must be positive.
    poisson_ratio
        Poisson's ratio :math:`\nu`. Must satisfy
        :math:`-1 < \nu < 0.5`.

    Returns
    -------
    float
        First Lamé parameter :math:`\lambda`.
    """
    _validate_youngs_modulus_and_poisson_ratio(
        youngs_modulus,
        poisson_ratio,
    )
    return (
        youngs_modulus
        * poisson_ratio
        / (
            (1.0 + poisson_ratio)
            * (1.0 - 2.0 * poisson_ratio)
        )
    )


def bulk_modulus_from_youngs_modulus(
    youngs_modulus: float,
    poisson_ratio: float,
) -> float:
    r"""Calculate the bulk modulus from :math:`E` and :math:`\nu`.

    For three-dimensional isotropic linear elasticity,

    .. math::

        K = \frac{E}{3(1-2\nu)}.

    Parameters
    ----------
    youngs_modulus
        Young's modulus :math:`E`. Must be positive.
    poisson_ratio
        Poisson's ratio :math:`\nu`. Must satisfy
        :math:`-1 < \nu < 0.5`.

    Returns
    -------
    float
        Bulk modulus :math:`K`.
    """
    _validate_youngs_modulus_and_poisson_ratio(
        youngs_modulus,
        poisson_ratio,
    )
    return youngs_modulus / (3.0 * (1.0 - 2.0 * poisson_ratio))
