"""Small-strain kinematics model interface."""

from __future__ import annotations

from typing import Any

from granular_rves.mechanics.kinematics.strains import (
    infinitesimal_strain,
)


class SmallStrainKinematics:
    """Small-strain kinematics for a displacement field.

    This model provides an object-oriented interface to the canonical
    infinitesimal-strain function.

    The infinitesimal strain is the symmetric part of the displacement
    gradient:

    .. math::

        \\boldsymbol{\\varepsilon}
        = \\operatorname{sym}(\\operatorname{grad}\\mathbf{u})

    Parameters
    ----------
    parameters
        Optional model parameter mapping. Small-strain kinematics
        currently accepts no parameters.

    Notes
    -----
    This class does not create a function space or displacement field.
    The displacement field is supplied to :meth:`strain` by the
    numerical problem layer.
    """

    def __init__(self, parameters: dict[str, Any] | None = None) -> None:
        """Initialize the small-strain kinematics model."""
        if parameters is None:
            parameters = {}

        if not isinstance(parameters, dict):
            raise TypeError("parameters must be a dictionary.")

        if parameters:
            raise ValueError(
                "Small-strain kinematics does not accept parameters."
            )

        self.parameters = parameters

    def strain(self, displacement: Any) -> Any:
        """Compute the infinitesimal strain tensor."""
        return infinitesimal_strain(displacement)
