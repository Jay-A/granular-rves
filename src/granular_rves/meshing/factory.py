from __future__ import annotations

from granular_rves.problem.definition import DiscretizationDefinition
from granular_rves.meshing.generation import MeshSettings


def create_mesh_settings(
    definition: DiscretizationDefinition,
) -> MeshSettings:
    """Create finite-element mesh settings from a body discretization."""
    if not isinstance(definition, DiscretizationDefinition):
        raise TypeError(
            "definition must be a DiscretizationDefinition."
        )

    if definition.type != "finite_element":
        raise ValueError(
            f"Unsupported discretization type {definition.type!r}."
        )

    parameters = definition.parameters
    unknown = set(parameters) - {"size", "order"}
    if unknown:
        names = ", ".join(sorted(unknown))
        raise ValueError(
            f"Unsupported finite_element parameters: {names}."
        )

    if "size" not in parameters:
        raise ValueError(
            "finite_element discretization requires a 'size' parameter."
        )

    return MeshSettings(
        characteristic_length=float(parameters["size"]),
        order=int(parameters.get("order", 1)),
    )
