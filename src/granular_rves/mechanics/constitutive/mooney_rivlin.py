"""Compressible Mooney-Rivlin hyperelastic constitutive model."""

from __future__ import annotations

import math
from numbers import Real
from typing import Any

import ufl

from granular_rves.mechanics.constitutive.base import HyperelasticMaterial
from granular_rves.mechanics.kinematics.deformation import (
    jacobian,
    right_cauchy_green,
)
from granular_rves.mechanics.kinematics.invariants import (
    first_invariant,
    second_invariant,
)
from granular_rves.mechanics.stress import first_piola_kirchhoff_stress


class MooneyRivlin(HyperelasticMaterial):
    r"""Three-dimensional compressible Mooney-Rivlin hyperelastic material.

    The strain-energy density is defined by a decoupled isochoric-volumetric
    split:

    .. math::

        \Psi(\mathbf F)
        = C_{10}(\bar I_1 - 3)
        + C_{01}(\bar I_2 - 3)
        + \frac{K}{2}(J-1)^2,

    where

    .. math::

        \mathbf C = \mathbf F^T\mathbf F,\qquad
        J = \det\mathbf F,\qquad
        \bar{\mathbf C}=J^{-2/3}\mathbf C,

        \qquad
        \bar I_1=\operatorname{tr}(\bar{\mathbf C}),\qquad
        \bar I_2=\frac12\left[
            (\operatorname{tr}\bar{\mathbf C})^2
            -\operatorname{tr}(\bar{\mathbf C}^2)
        \right].

    The material parameters :math:`C_{10}` and :math:`C_{01}` control the
    isochoric response. The bulk modulus :math:`K` controls the volumetric
    response. The initial infinitesimal shear modulus is

    .. math::

        \mu_0 = 2(C_{10}+C_{01}).

    The first Piola-Kirchhoff stress is obtained from the energy derivative:

    .. math::

        \mathbf P = \frac{\partial\Psi}{\partial\mathbf F}
                  = \mathbf F\mathbf S,\qquad
        \mathbf S=2\frac{\partial\Psi}{\partial\mathbf C}.

    This implementation is three-dimensional and assumes orientation-
    preserving deformations (:math:`J>0`).

    Parameters
    ----------
    c10
        First Mooney-Rivlin isochoric material parameter.
    c01
        Second Mooney-Rivlin isochoric material parameter.
    bulk_modulus
        Positive bulk modulus controlling volumetric stiffness.
    """

    def __init__(
        self,
        c10: float,
        c01: float,
        bulk_modulus: float,
    ) -> None:
        parameters = {
            "c10": c10,
            "c01": c01,
            "bulk_modulus": bulk_modulus,
        }

        for name, value in parameters.items():
            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(f"{name} must be a real number.")
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite.")

        if bulk_modulus <= 0.0:
            raise ValueError("bulk_modulus must be positive.")

        if c10 + c01 <= 0.0:
            raise ValueError(
                "c10 + c01 must be positive to give a positive "
                "initial shear modulus."
            )

        self.c10 = float(c10)
        self.c01 = float(c01)
        self.bulk_modulus = float(bulk_modulus)
        self.initial_shear_modulus = 2.0 * (self.c10 + self.c01)

    @staticmethod
    def _validate_deformation_gradient(deformation_gradient: Any) -> None:
        """Require a three-dimensional deformation gradient."""
        if deformation_gradient.ufl_shape != (3, 3):
            raise ValueError(
                "MooneyRivlin requires a 3x3 deformation gradient."
            )

    def strain_energy(self, deformation_gradient: Any) -> Any:
        r"""Evaluate the compressible Mooney-Rivlin strain-energy density.

        Parameters
        ----------
        deformation_gradient
            Three-dimensional deformation gradient :math:`\mathbf F`.

        Returns
        -------
        ufl.core.expr.Expr
            Strain-energy density per unit reference volume.
        """
        self._validate_deformation_gradient(deformation_gradient)

        C = right_cauchy_green(deformation_gradient)
        J = jacobian(deformation_gradient)
        C_bar = J ** (-2.0 / 3.0) * C

        I1_bar = first_invariant(C_bar)
        I2_bar = second_invariant(C_bar)

        isochoric_energy = (
            self.c10 * (I1_bar - 3.0)
            + self.c01 * (I2_bar - 3.0)
        )
        volumetric_energy = 0.5 * self.bulk_modulus * (J - 1.0) ** 2

        return isochoric_energy + volumetric_energy

    def first_piola_kirchhoff_stress(
        self,
        deformation_gradient: Any,
    ) -> Any:
        r"""Evaluate the first Piola-Kirchhoff stress.

        The second Piola-Kirchhoff stress is calculated analytically as
        :math:`\mathbf S=2\,\partial\Psi/\partial\mathbf C`, then pushed
        forward using :math:`\mathbf P=\mathbf F\mathbf S`.

        Parameters
        ----------
        deformation_gradient
            Three-dimensional deformation gradient :math:`\mathbf F`.

        Returns
        -------
        ufl.core.expr.Expr
            First Piola-Kirchhoff stress in the reference configuration.
        """
        self._validate_deformation_gradient(deformation_gradient)

        C = right_cauchy_green(deformation_gradient)
        J = jacobian(deformation_gradient)
        C_inverse = ufl.inv(C)

        J_power = J ** (-2.0 / 3.0)
        C_bar = J_power * C

        I1_bar = first_invariant(C_bar)
        I2_bar = second_invariant(C_bar)

        identity = ufl.Identity(3)

        dI1_dC = J_power * identity - (I1_bar / 3.0) * C_inverse

        dI2_dC = (
            J_power * (I1_bar * identity - C_bar)
            - (2.0 / 3.0) * I2_bar * C_inverse
        )
        dW_vol_dC = (
            self.bulk_modulus * J * (J - 1.0) * C_inverse
        )

        second_piola_stress = (
            2.0 * self.c10 * dI1_dC
            + 2.0 * self.c01 * dI2_dC
            + dW_vol_dC
        )

        return first_piola_kirchhoff_stress(
            deformation_gradient,
            second_piola_stress,
        )
