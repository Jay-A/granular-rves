"""Compressible Neo-Hookean hyperelastic constitutive model."""

from __future__ import annotations

from typing import Any

import ufl

from granular_rves.mechanics.constitutive.base import HyperelasticMaterial
from granular_rves.mechanics.kinematics.deformation import (
    jacobian,
    right_cauchy_green,
)
from granular_rves.mechanics.stress import first_piola_kirchhoff_stress


class NeoHookean(HyperelasticMaterial):
    r"""Compressible Neo-Hookean hyperelastic constitutive model.

    The strain-energy density per unit reference volume is

    .. math::

        \Psi(\mathbf{F})
        = \frac{\mu}{2}
          \left(\operatorname{tr}(\mathbf{C})-d\right)
          - \mu\ln J
          + \frac{\lambda}{2}(\ln J)^2,

    where :math:`\mathbf{C}=\mathbf{F}^{T}\mathbf{F}`,
    :math:`J=\det\mathbf{F}`, and :math:`d` is the spatial dimension.

    The second Piola--Kirchhoff stress is

    .. math::

        \mathbf{S}
        = \mu(\mathbf{I}-\mathbf{C}^{-1})
          + \lambda\ln(J)\mathbf{C}^{-1}.

    The first Piola--Kirchhoff stress is obtained by push-forward:

    .. math::

        \mathbf{P} = \mathbf{F}\mathbf{S}.

    Parameters
    ----------
    youngs_modulus
        Young's modulus. Must be positive.
    poisson_ratio
        Poisson's ratio. Must satisfy :math:`-1<\nu<0.5`.

    Raises
    ------
    TypeError
        If either material parameter is not a real number.
    ValueError
        If either material parameter is outside its admissible range.

    Notes
    -----
    This model describes isotropic, compressible, reversible
    hyperelasticity in a total-Lagrangian formulation. It has no
    material history variables.

    A positive deformation Jacobian is required because the energy
    contains :math:`\ln J`. This class does not enforce that condition
    during nonlinear solution.
    """

    def __init__(
        self,
        youngs_modulus: float,
        poisson_ratio: float,
    ) -> None:
        """Initialize the Neo-Hookean material model."""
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

        self.shear_modulus = (
            self.youngs_modulus
            / (2.0 * (1.0 + self.poisson_ratio))
        )

        self.lame_first_parameter = (
            self.youngs_modulus
            * self.poisson_ratio
            / (
                (1.0 + self.poisson_ratio)
                * (1.0 - 2.0 * self.poisson_ratio)
            )
        )

    def strain_energy(self, deformation_gradient: Any) -> Any:
        r"""Evaluate the stored strain-energy density.

        Parameters
        ----------
        deformation_gradient
            Deformation-gradient tensor :math:`\mathbf{F}` represented
            as a UFL expression.

        Returns
        -------
        ufl.core.expr.Expr
            Strain-energy density per unit reference volume.
        """
        dimension = deformation_gradient.ufl_shape[0]
        right_tensor = right_cauchy_green(deformation_gradient)
        deformation_jacobian = jacobian(deformation_gradient)
        log_jacobian = ufl.ln(deformation_jacobian)

        return (
            0.5
            * self.shear_modulus
            * (ufl.tr(right_tensor) - dimension)
            - self.shear_modulus * log_jacobian
            + 0.5
            * self.lame_first_parameter
            * log_jacobian**2
        )

    def first_piola_kirchhoff_stress(
        self,
        deformation_gradient: Any,
    ) -> Any:
        r"""Evaluate the first Piola--Kirchhoff stress tensor.

        The material stress is first evaluated as the second
        Piola--Kirchhoff stress,

        .. math::

            \mathbf{S}
            = \mu(\mathbf{I}-\mathbf{C}^{-1})
              + \lambda\ln(J)\mathbf{C}^{-1},

        and then pushed forward using :math:`\mathbf{P}=\mathbf{F}\mathbf{S}`.

        Parameters
        ----------
        deformation_gradient
            Deformation-gradient tensor :math:`\mathbf{F}` represented
            as a UFL expression.

        Returns
        -------
        ufl.core.expr.Expr
            First Piola--Kirchhoff stress tensor :math:`\mathbf{P}`,
            expressed relative to the reference configuration.
        """
        dimension = deformation_gradient.ufl_shape[0]
        right_tensor = right_cauchy_green(deformation_gradient)
        deformation_jacobian = jacobian(deformation_gradient)

        inverse_right_tensor = ufl.inv(right_tensor)
        log_jacobian = ufl.ln(deformation_jacobian)

        second_piola_stress = (
            self.shear_modulus
            * (ufl.Identity(dimension) - inverse_right_tensor)
            + self.lame_first_parameter
            * log_jacobian
            * inverse_right_tensor
        )

        return first_piola_kirchhoff_stress(
            deformation_gradient,
            second_piola_stress,
        )
