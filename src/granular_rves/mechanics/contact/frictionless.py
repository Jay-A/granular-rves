"""Frictionless unilateral contact interaction law."""

from __future__ import annotations

import math
from numbers import Real
from typing import Any

import ufl

from granular_rves.mechanics.contact.base import ContactLaw


class FrictionlessContact(ContactLaw):
    """Frictionless unilateral contact enforced by a penalty law.

    The interface transmits compressive normal traction when the
    contact gap is negative. It transmits no tensile traction and
    permits unrestricted tangential sliding.

    Parameters
    ----------
    penalty_stiffness
        Positive normal penalty stiffness.

    Notes
    -----
    The contact gap is positive when the surfaces are separated,
    zero when they touch, and negative when they penetrate.

    The contact normal points from the rigid surface toward the
    deformable body.

    The resulting spatial traction acting on the deformable body is

    .. math::

        \\mathbf{t}_c =
        k_n \\langle -g \\rangle_+ \\mathbf{n}.

    This law defines the mechanical response independently of
    the finite-element integration and enforcement formulation.
    """

    def __init__(self, penalty_stiffness: float) -> None:
        if (
            isinstance(penalty_stiffness, bool)
            or not isinstance(penalty_stiffness, Real)
            or not math.isfinite(penalty_stiffness)
            or penalty_stiffness <= 0.0
        ):
            raise ValueError(
                "penalty_stiffness must be a positive finite number."
            )

        self.penalty_stiffness = float(penalty_stiffness)

    def normal_pressure(self, gap: Any) -> Any:
        """Return the compressive contact pressure.

        Parameters
        ----------
        gap
            Signed normal gap between the deformable body and
            the opposing rigid surface.

        Returns
        -------
        Any
            Non-negative contact pressure, represented as a UFL
            expression when the gap is symbolic.
        """
        return self.penalty_stiffness * ufl.max_value(-gap, 0.0)

    def traction(self, gap: Any, normal: Any) -> Any:
        """Return the spatial contact traction on the deformable body.

        Parameters
        ----------
        gap
            Signed normal contact gap.
        normal
            Unit contact normal pointing toward the deformable body.

        Returns
        -------
        Any
            Spatial contact traction vector.
        """
        return self.normal_pressure(gap) * normal
