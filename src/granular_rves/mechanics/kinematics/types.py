"""Type definitions for continuum kinematics."""

from enum import Enum


class ContinuumKinematicsType(str, Enum):
    """Kinematic theory used to describe continuum deformation."""

    SMALL_STRAIN = "small_strain"
    FINITE_STRAIN = "finite_strain"
