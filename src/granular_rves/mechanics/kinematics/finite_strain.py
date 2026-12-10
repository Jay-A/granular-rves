"""Finite-strain kinematics model interface."""

from __future__ import annotations

from typing import Any

from granular_rves.mechanics.kinematics.deformation import (
    deformation_gradient,
    jacobian,
    left_cauchy_green,
    right_cauchy_green,
)
from granular_rves.mechanics.kinematics.strains import (
    green_lagrange_strain,
)


class FiniteStrainKinematics:
    """Finite-strain kinematics for a displacement field.

    This model provides an object-oriented interface to the canonical
    finite-strain functions in :mod:`granular_rves.mechanics.kinematics`.

    The displacement field is defined by
    :math:`\\mathbf{u}=\\mathbf{x}-\\mathbf{X}`, where :math:`\\mathbf{X}`
    and :math:`\\mathbf{x}` denote reference and current coordinates.

    The model uses a total-Lagrangian description. Its methods construct
    symbolic UFL expressions and do not create meshes, function spaces,
    displacement fields, or variational problems.

    Parameters
    ----------
    parameters
        Optional model parameter mapping. Finite-strain kinematics
        currently accepts no parameters.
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
        """Compute the deformation gradient from displacement."""
        return deformation_gradient(displacement)

    def jacobian(self, deformation_gradient: Any) -> Any:
        """Compute the deformation Jacobian."""
        return jacobian(deformation_gradient)

    def right_cauchy_green(self, deformation_gradient: Any) -> Any:
        """Compute the right Cauchy--Green deformation tensor."""
        return right_cauchy_green(deformation_gradient)

    def left_cauchy_green(self, deformation_gradient: Any) -> Any:
        """Compute the left Cauchy--Green deformation tensor."""
        return left_cauchy_green(deformation_gradient)

    def green_lagrange_strain(self, deformation_gradient: Any) -> Any:
        """Compute the Green--Lagrange strain tensor."""
        return green_lagrange_strain(deformation_gradient)
