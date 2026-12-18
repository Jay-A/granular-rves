from __future__ import annotations

from typing import Any

from granular_rves.mechanics.constitutive.base import SmallStrainElasticMaterial
from granular_rves.mechanics.elasticity import (
    isotropic_linear_elastic_stress,
    lame_first_parameter_from_youngs_modulus,
    shear_modulus_from_youngs_modulus,
)


class LinearElastic(SmallStrainElasticMaterial):
    r"""Isotropic linear-elastic constitutive model.

    The model relates the infinitesimal strain tensor to the Cauchy
    stress tensor according to

    .. math::

        \boldsymbol{\sigma}
        = \lambda\operatorname{tr}(\boldsymbol{\varepsilon})\mathbf{I}
          + 2G\boldsymbol{\varepsilon}.

    Parameters
    ----------
    youngs_modulus
        Young's modulus of the material. Must be positive.
    poisson_ratio
        Poisson's ratio of the material. Must satisfy
        :math:`-1 < \nu < 0.5`.

    Raises
    ------
    TypeError
        If either material parameter is not a real number.
    ValueError
        If the material parameters are outside their physically admissible
        ranges.

    Notes
    -----
    This is a three-dimensional isotropic small-strain constitutive model.
    The displacement field and strain tensor are supplied by other parts
    of the mechanics framework. This class does not create function spaces,
    displacement fields, meshes, or variational problems.
    """

    def __init__(
        self,
        youngs_modulus: float,
        poisson_ratio: float,
    ) -> None:
        """Initialize the linear-elastic material model."""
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

        self.youngs_modulus = float(youngs_modulus)
        self.poisson_ratio = float(poisson_ratio)

        self.shear_modulus = shear_modulus_from_youngs_modulus(
            self.youngs_modulus,
            self.poisson_ratio,
        )
        self.lame_first_parameter = (
            lame_first_parameter_from_youngs_modulus(
                self.youngs_modulus,
                self.poisson_ratio,
            )
        )

    def stress(self, strain: Any) -> Any:
        r"""Compute Cauchy stress from the infinitesimal strain tensor.

        Parameters
        ----------
        strain
            Infinitesimal strain tensor represented as a UFL expression.

        Returns
        -------
        ufl.core.expr.Expr
            Cauchy stress tensor represented as a UFL expression.
        """
        return isotropic_linear_elastic_stress(
            strain,
            self.lame_first_parameter,
            self.shear_modulus,
        )
