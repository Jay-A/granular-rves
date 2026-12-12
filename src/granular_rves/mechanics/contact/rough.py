"""Perfectly rough unilateral contact interaction law."""

from __future__ import annotations

import math
from numbers import Real
from typing import Any

import ufl

from granular_rves.mechanics.contact.base import ContactLaw


class RoughContact(ContactLaw):
    """Perfectly rough contact enforced by normal and tangential penalties.

    The interface transmits compressive normal traction when the gap
    is negative and resists relative tangential displacement when the
    gap is less than or equal to 1.0e-28.

    Parameters
    ----------
    penalty_stiffness
        Positive finite normal penalty stiffness.
    tangential_penalty_stiffness
        Positive finite tangential penalty stiffness.

    Notes
    -----
    Positive gap denotes separation; negative gap denotes penetration.
    The contact normal points from the rigid surface toward the
    deformable body.

    The normal pressure is

    .. math::

        p = k_n \\langle -g \\rangle_+.

    The tangential traction is

    .. math::

        \\mathbf t_t = -k_t \\mathbf g_t

    while the gap is less than or equal to the numerical activation
    threshold, and zero otherwise.

    This is a penalty approximation to perfect sticking, not a
    Coulomb stick-slip law.
    """

    def __init__(
        self,
        penalty_stiffness: float,
        tangential_penalty_stiffness: float,
    ) -> None:
        self.penalty_stiffness = self._validate_stiffness(
            penalty_stiffness,
            "penalty_stiffness",
        )
        self.tangential_penalty_stiffness = self._validate_stiffness(
            tangential_penalty_stiffness,
            "tangential_penalty_stiffness",
        )

    @staticmethod
    def _validate_stiffness(value: Any, name: str) -> float:
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not math.isfinite(value)
            or value <= 0.0
        ):
            raise ValueError(f"{name} must be a positive finite number.")

        return float(value)

    def normal_pressure(self, gap: Any) -> Any:
        """Return the compressive unilateral contact pressure."""
        return self.penalty_stiffness * ufl.max_value(-gap, 0.0)

    def tangential_traction(
        self,
        gap: Any,
        tangential_relative_displacement: Any,
    ) -> Any:
        """Return the sticking penalty traction while contact is active."""
        return ufl.conditional(
            ufl.le(gap, 1.0e-28),
            -self.tangential_penalty_stiffness
            * tangential_relative_displacement,
            ufl.zero(tangential_relative_displacement.ufl_shape),
        )

    def traction(
        self,
        gap: Any,
        normal: Any,
        tangential_relative_displacement: Any,
    ) -> Any:
        """Return the combined normal and tangential contact traction."""
        return (
            self.normal_pressure(gap) * normal
            + self.tangential_traction(
                gap,
                tangential_relative_displacement,
            )
        )
