"""Runtime representations and lookup for composed physical bodies."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from granular_rves.meshing.generation import MeshSettings, create_mesh
from granular_rves.problem.definition import BodyDefinition
from granular_rves.problem.geometry.factory import create_geometry


@dataclass
class BodyRuntime:
    """Instantiated state belonging to one physical body."""

    name: str
    definition: BodyDefinition
    geometry: Any
    mesh_data: Any | None = None
    formulation: Any | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("Body runtime name must be a non-empty string.")
        if not isinstance(self.definition, BodyDefinition):
            raise TypeError("definition must be a BodyDefinition.")

    @property
    def facet_names(self) -> frozenset[str]:
        """Return this body's available named boundary facets."""
        if self.mesh_data is not None:
            mesh = self.mesh_data.mesh
            physical_groups = self.mesh_data.physical_groups
            facet_dim = mesh.topology.dim - 1
            return frozenset(
                name
                for name, group in physical_groups.items()
                if group.dim == facet_dim
            )

        names = getattr(self.geometry, "facet_names", None)
        if names is None:
            raise ValueError(
                f"Geometry for body {self.name!r} does not expose facet names."
            )
        return frozenset(names)


class BodyRegistry:
    """Registry of body runtimes with body-scoped region resolution."""

    def __init__(self, bodies: Mapping[str, BodyRuntime]) -> None:
        if not isinstance(bodies, Mapping):
            raise TypeError("bodies must be a mapping.")

        self._bodies = dict(bodies)

        for name, body in self._bodies.items():
            if not isinstance(name, str) or not name:
                raise ValueError("Body registry keys must be non-empty strings.")
            if not isinstance(body, BodyRuntime):
                raise TypeError(
                    f"Body registry entry {name!r} must be a BodyRuntime."
                )
            if body.name != name:
                raise ValueError(
                    f"Registry key {name!r} does not match "
                    f"runtime body name {body.name!r}."
                )

    @property
    def bodies(self) -> Mapping[str, BodyRuntime]:
        return self._bodies.copy()

    def get_body(self, body_name: str) -> BodyRuntime:
        """Return a body by its unique registry name."""
        try:
            return self._bodies[body_name]
        except KeyError:
            raise ValueError(f"Unknown body {body_name!r}.") from None

    def resolve_region(self, reference: str) -> tuple[BodyRuntime, str]:
        """Resolve a qualified body.region reference."""
        if not isinstance(reference, str) or not reference:
            raise ValueError("Region reference must be a non-empty string.")

        body_name, separator, region_name = reference.partition(".")
        if not separator or not body_name or not region_name or "." in region_name:
            raise ValueError(
                f"Invalid region reference {reference!r}; "
                "expected 'body.region'."
            )

        body = self.get_body(body_name)

        if region_name not in body.facet_names:
            available = ", ".join(sorted(body.facet_names))
            raise ValueError(
                f"Body {body_name!r} has no facet {region_name!r}. "
                f"Available facets: {available}"
            )

        return body, region_name

    def resolve_participant(
        self, reference: str
    ) -> tuple[BodyRuntime, str | None]:
        """Resolve either a whole-body or a body.region participant."""
        if not isinstance(reference, str) or not reference:
            raise ValueError("Participant reference must be a non-empty string.")

        if "." not in reference:
            return self.get_body(reference), None

        return self.resolve_region(reference)



def _create_mesh_settings(definition) -> MeshSettings:
    """Translate a finite-element discretization definition into mesh settings."""
    if definition.type != "finite_element":
        raise ValueError(
            f"Unsupported discretization type {definition.type!r}; "
            "supported types are: finite_element."
        )

    parameters = definition.parameters
    unknown = set(parameters) - {"size", "order"}
    if unknown:
        raise ValueError(
            "Unsupported finite_element discretization parameters: "
            + ", ".join(sorted(unknown))
        )

    if "size" not in parameters:
        raise ValueError(
            "finite_element discretization requires a 'size' parameter."
        )

    size = parameters["size"]
    if isinstance(size, bool) or not isinstance(size, (int, float)):
        raise TypeError("finite_element discretization size must be numeric.")

    order = parameters.get("order", 1)
    if isinstance(order, bool) or not isinstance(order, int):
        raise TypeError("finite_element discretization order must be an integer.")

    return MeshSettings(characteristic_length=float(size), order=order)


def create_body_registry(definitions: Mapping[str, BodyDefinition], comm=None) -> BodyRegistry:
    """Instantiate each body and create one mesh per deformable body.

    Rigid bodies receive a geometry instance but no finite-element mesh.
    """
    if not isinstance(definitions, Mapping):
        raise TypeError("definitions must be a mapping.")

    bodies = {}
    for name, definition in definitions.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Body definition keys must be non-empty strings.")
        if not isinstance(definition, BodyDefinition):
            raise TypeError(f"Body definition {name!r} must be a BodyDefinition.")

        mesh_settings = None
        if definition.type == "deformable":
            if definition.discretization is None:
                raise ValueError(
                    f"Deformable body {name!r} requires a discretization."
                )
            mesh_settings = _create_mesh_settings(definition.discretization)
        elif definition.discretization is not None:
            raise ValueError(
                f"Rigid body {name!r} cannot have a finite-element discretization."
            )

        geometry = create_geometry(definition.geometry)
        mesh_data = None
        if mesh_settings is not None:
            mesh_data = create_mesh([geometry], mesh_settings, comm=comm)

        bodies[name] = BodyRuntime(
            name=name,
            definition=definition,
            geometry=geometry,
            mesh_data=mesh_data,
        )

    return BodyRegistry(bodies)
