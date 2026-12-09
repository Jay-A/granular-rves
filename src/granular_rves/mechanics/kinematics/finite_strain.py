from __future__ import annotations

from typing import Any

import ufl


class FiniteStrainKinematics:
    """Finite-strain kinematics for a displacement field.

    This class computes deformation measures from a displacement field
    defined relative to the reference configuration.

    Kinematic input
    ---------------
    Displacement field:

        u = x - X

    where X denotes reference coordinates and x denotes current
    coordinates.

    Deformation measures
    --------------------
    Deformation gradient:

        F = I + Grad_X(u)

    Jacobian of deformation:

        J = det(F)

    Right Cauchy-Green deformation tensor:

        C = F.T * F

    Left Cauchy-Green deformation tensor:

        b = F * F.T

    Green-Lagrange strain tensor:

        E = 0.5 * (C - I)

    Configuration
    -------------
    Total-Lagrangian material description.

    Notes
    -----
    This class evaluates symbolic UFL expressions. It does not create
    meshes, function spaces, displacement fields, or variational
    problems.

    The displacement field and its associated function space are
    supplied by the numerical problem layer.
    """

    def __init__(self, parameters: dict[str, Any] | None = None) -> None:
        """Initialize the finite-strain kinematics model."""
        if parameters is None:
            parameters = {}

        if not isinstance(parameters, dict):
            raise TypeError("parameters must be a dictionary.")

        if parameters:
            raise ValueError(
                "Finite-strain kinematics does not accept parameters."
            )

        self.parameters = parameters

    def deformation_gradient(self, displacement: Any) -> Any:
        """Compute the deformation gradient.

        Parameters
        ----------
        displacement
            Displacement field represented as a UFL expression.

        Returns
        -------
        Any
            Deformation gradient F relative to the reference
            configuration.
        """
        dimension = displacement.ufl_shape[0]
        identity = ufl.Identity(dimension)

        return identity + ufl.grad(displacement)

    def jacobian(self, deformation_gradient: Any) -> Any:
        """Compute the Jacobian of deformation.

        Parameters
        ----------
        deformation_gradient
            Deformation gradient F represented as a UFL expression.

        Returns
        -------
        Any
            Determinant of F.
        """
        return ufl.det(deformation_gradient)

    def right_cauchy_green(
        self,
        deformation_gradient: Any,
    ) -> Any:
        """Compute the right Cauchy-Green deformation tensor.

        Parameters
        ----------
        deformation_gradient
            Deformation gradient F represented as a UFL expression.

        Returns
        -------
        Any
            Right Cauchy-Green deformation tensor C.
        """
        return (
            ufl.transpose(deformation_gradient)
            * deformation_gradient
        )

    def left_cauchy_green(
        self,
        deformation_gradient: Any,
    ) -> Any:
        """Compute the left Cauchy-Green deformation tensor.

        Parameters
        ----------
        deformation_gradient
            Deformation gradient F represented as a UFL expression.

        Returns
        -------
        Any
            Left Cauchy-Green deformation tensor b.
        """
        return (
            deformation_gradient
            * ufl.transpose(deformation_gradient)
        )

    def green_lagrange_strain(
        self,
        deformation_gradient: Any,
    ) -> Any:
        """Compute the Green-Lagrange strain tensor.

        Parameters
        ----------
        deformation_gradient
            Deformation gradient F represented as a UFL expression.

        Returns
        -------
        Any
            Green-Lagrange strain tensor E.
        """
        dimension = deformation_gradient.ufl_shape[0]
        identity = ufl.Identity(dimension)

        right_cauchy_green = self.right_cauchy_green(
            deformation_gradient
        )

        return 0.5 * (right_cauchy_green - identity)
