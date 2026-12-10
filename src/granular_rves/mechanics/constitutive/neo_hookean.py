from __future__ import annotations

from typing import Any

import ufl

from granular_rves.mechanics.constitutive.base import HyperelasticMaterial


class NeoHookean(HyperelasticMaterial):
    """Compressible Neo-Hookean hyperelastic constitutive model.

    This model describes isotropic, compressible hyperelastic material
    behaviour using a strain-energy density function defined in the
    reference configuration.

    Kinematic input
    ---------------
    Deformation gradient:

        F = I + Grad_X(u)

    where Grad_X denotes the gradient with respect to reference
    coordinates.

    Derived deformation measures
    -----------------------------
    Right Cauchy-Green deformation tensor:

        C = F.T * F

    Jacobian of deformation:

        J = det(F)

    Stored energy
    -------------
    The strain-energy density per unit reference volume is:

        Psi(F) = (mu / 2) * (tr(C) - 3)
                 - mu * ln(J)
                 + (lambda / 2) * ln(J)**2

    Stress output
    -------------
    First Piola-Kirchhoff stress tensor:

        P = mu * (F - F**(-T))
            + lambda * ln(J) * F**(-T)

    Configuration
    -------------
    Total-Lagrangian material description.

    Constitutive assumptions
    ------------------------
    - Isotropic material response.
    - Compressible hyperelasticity.
    - Reversible elastic deformation.
    - No material history or internal state variables.
    - Positive deformation Jacobian is required.

    Parameters
    ----------
    youngs_modulus
        Young's modulus of the material. Must be positive.
    poisson_ratio
        Poisson's ratio of the material. Must satisfy
        -1 < poisson_ratio < 0.5.

    Raises
    ------
    TypeError
        If either material parameter is not a real number.
    ValueError
        If the material parameters are outside their physically
        admissible ranges.

    Notes
    -----
    This class evaluates symbolic UFL expressions. It does not create
    meshes, function spaces, displacement fields, or variational
    problems.

    The positive-Jacobian condition must also be enforced during
    nonlinear solution. This constitutive model does not itself
    guarantee that an arbitrary deformation remains admissible.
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
        """Evaluate the stored strain-energy density.

        Parameters
        ----------
        deformation_gradient
            Deformation gradient F represented as a UFL expression.

        Returns
        -------
        Any
            Strain-energy density per unit reference volume.
        """
        dimension = deformation_gradient.ufl_shape[0]

        right_cauchy_green = (
            ufl.transpose(deformation_gradient)
            * deformation_gradient
        )

        jacobian = ufl.det(deformation_gradient)

        return (
            0.5
            * self.shear_modulus
            * (ufl.tr(right_cauchy_green) - dimension)
            - self.shear_modulus * ufl.ln(jacobian)
            + 0.5
            * self.lame_first_parameter
            * ufl.ln(jacobian) ** 2
        )

    def first_piola_kirchhoff_stress(
        self,
        deformation_gradient: Any,
    ) -> Any:
        """Evaluate the first Piola-Kirchhoff stress tensor.

        Parameters
        ----------
        deformation_gradient
            Deformation gradient F represented as a UFL expression.

        Returns
        -------
        Any
            First Piola-Kirchhoff stress tensor P, expressed relative
            to the reference configuration.
        """
        jacobian = ufl.det(deformation_gradient)
        inverse_transpose = ufl.transpose(
            ufl.inv(deformation_gradient)
        )

        return (
            self.shear_modulus
            * (deformation_gradient - inverse_transpose)
            + self.lame_first_parameter
            * ufl.ln(jacobian)
            * inverse_transpose
        )
