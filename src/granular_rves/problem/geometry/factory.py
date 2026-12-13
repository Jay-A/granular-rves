from __future__ import annotations

from typing import Any

from granular_rves.problem.geometry.definition import GeometryDefinition
from granular_rves.problem.geometry.geometry_types import Box, Cylinder


_GEOMETRY_TYPES: dict[str, type] = {
    "box": Box,
    "cylinder": Cylinder,
}


def create_geometry(definition: GeometryDefinition) -> Any:
    """Construct a concrete geometry from its declarative definition.

    Parameters
    ----------
    definition
        Geometry type and constructor parameters.

    Returns
    -------
    Any
        Concrete buildable geometry object.

    Raises
    ------
    TypeError
        If the definition is not a GeometryDefinition.
    ValueError
        If the geometry type is not registered.
    """
    if not isinstance(definition, GeometryDefinition):
        raise TypeError("definition must be a GeometryDefinition.")

    try:
        geometry_type = _GEOMETRY_TYPES[definition.type]
    except KeyError:
        supported = ", ".join(sorted(_GEOMETRY_TYPES))
        raise ValueError(
            f"Unsupported geometry type {definition.type!r}. "
            f"Supported types are: {supported}."
        ) from None

    return geometry_type(**definition.parameters)
