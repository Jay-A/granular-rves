"""Declarative definitions for physical geometry objects."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class RegionDefinition:
    """Declarative description of a named geometric region."""

    type: str
    parameters: Mapping[str, Any]

    def __post_init__(self) -> None:
        """Validate the region declaration."""
        if not isinstance(self.type, str):
            raise TypeError("type must be a string.")
        if not self.type.strip():
            raise ValueError("type must not be empty.")
        if not isinstance(self.parameters, Mapping):
            raise TypeError("parameters must be a mapping.")


@dataclass(frozen=True)
class GeometryDefinition:
    """Declarative description of a physical geometry shape."""

    type: str
    parameters: Mapping[str, Any]
    regions: Mapping[str, RegionDefinition] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate the geometry declaration."""
        if not isinstance(self.type, str):
            raise TypeError("type must be a string.")
        if not self.type.strip():
            raise ValueError("type must not be empty.")
        if not isinstance(self.parameters, Mapping):
            raise TypeError("parameters must be a mapping.")
        if not isinstance(self.regions, Mapping):
            raise TypeError("regions must be a mapping.")

        for name, region in self.regions.items():
            if not isinstance(name, str):
                raise TypeError("region names must be strings.")
            if not name.strip():
                raise ValueError("region names must not be empty.")
            if not isinstance(region, RegionDefinition):
                raise TypeError("region values must be RegionDefinition instances.")
