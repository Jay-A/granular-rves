"""Base interfaces for contact interaction laws.

This module defines the common interface for physical contact laws,
independently of their numerical enforcement and finite-element
discretization.
"""

from abc import ABC


class ContactLaw(ABC):
    """Common base class for physical contact interaction laws.

    Contact laws describe the mechanical behavior of an interface
    between two contacting participants.

    They are independent of the numerical method used to enforce
    contact constraints, such as penalty, augmented Lagrangian,
    or mortar formulations.

    Notes
    -----
    This is a marker base class. It intentionally does not prescribe
    a universal response method because different interface behaviors
    may impose traction conditions, kinematic constraints, or
    history-dependent evolution.
    """
