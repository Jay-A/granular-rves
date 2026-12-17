"""Shared type definitions used across the package."""

from enum import Enum


class FieldShape(str, Enum):
    """Value shape of a discrete physical field."""

    SCALAR = "scalar"
    VECTOR = "vector"
    TENSOR = "tensor"
