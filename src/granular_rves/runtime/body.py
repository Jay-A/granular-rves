"""Runtime representations and registry for physical bodies."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from dolfinx import fem

from granular_rves.meshing.generation import MeshSettings, create_mesh
from granular_rves.problem.definition import BodyDefinition
from granular_rves.problem.geometry.factory import create_geometry


class BodyKinematicType(str, Enum):
    """Kinematic description used to represent a body."""

    RIGID = "rigid"
    LAGRANGIAN = "lagrangian"
    EULERIAN = "eulerian"
    # ALE = "ale"  # Future


@dataclass
class BodyGeometry:
    """Concrete geometry and its named geometric regions."""

    geometry: Any
    region_names: frozenset[str] = field(init=False)

    def __post_init__(self) -> None:
        names = getattr(self.geometry, "facet_names", ())
        self.region_names = frozenset(names)


@dataclass
class BodyMesh:
    """Mesh and mesh-associated tags belonging to a body."""

    mesh_data: Any

    @property
    def mesh(self) -> Any:
        return self.mesh_data.mesh

    @property
    def physical_groups(self) -> Mapping[str, Any]:
        return self.mesh_data.physical_groups

    @property
    def cell_tags(self) -> Any:
        return self.mesh_data.cell_tags

    @property
    def facet_tags(self) -> Any:
        return self.mesh_data.facet_tags

    @property
    def facet_names(self) -> frozenset[str]:
        facet_dim = self.mesh.topology.dim - 1
        return frozenset(
            name
            for name, group in self.physical_groups.items()
            if group.dim == facet_dim
        )


@dataclass
class BodyDiscretization:
    """Finite-element discretization and persistent fields for a body."""

    mesh: BodyMesh
    function_spaces: dict[str, Any] = field(default_factory=dict)
    fields: dict[str, Any] = field(default_factory=dict)


@dataclass
class Body:
    """Complete runtime representation of one physical body."""

    name: str
    definition: BodyDefinition
    body_kinematic_type: BodyKinematicType
    geometry: BodyGeometry
    discretization: BodyDiscretization | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Body name must be a non-empty string.")

        if not isinstance(self.definition, BodyDefinition):
            raise TypeError("definition must be a BodyDefinition.")

        if not isinstance(self.body_kinematic_type, BodyKinematicType):
            raise TypeError(
                "body_kinematic_type must be a BodyKinematicType."
            )

        if not isinstance(self.geometry, BodyGeometry):
            raise TypeError("geometry must be a BodyGeometry.")

        if self.body_kinematic_type is BodyKinematicType.RIGID:
            if self.discretization is not None:
                raise ValueError(
                    "Rigid bodies cannot have a finite-element discretization."
                )

        elif self.body_kinematic_type is BodyKinematicType.LAGRANGIAN:
            if not isinstance(self.discretization, BodyDiscretization):
                raise ValueError(
                    "Lagrangian bodies require a BodyDiscretization."
                )

        else:
            raise NotImplementedError(
                f"Body kinematic type "
                f"{self.body_kinematic_type.value!r} is not yet supported."
            )

    @property
    def region_names(self) -> frozenset[str]:
        """Return the named boundary regions available for resolution."""
        if self.discretization is not None:
            return self.discretization.mesh.facet_names

        return self.geometry.region_names


class BodyRegistry:
    """Authoritative collection and lookup of instantiated bodies."""

    def __init__(self, bodies: Mapping[str, Body]) -> None:
        if not isinstance(bodies, Mapping):
            raise TypeError("bodies must be a mapping.")

        self._bodies = dict(bodies)

        for name, body in self._bodies.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError(
                    "Body registry keys must be non-empty strings."
                )

            if not isinstance(body, Body):
                raise TypeError(
                    f"Registry entry {name!r} must be a Body."
                )

            if body.name != name:
                raise ValueError(
                    f"Registry key {name!r} does not match "
                    f"body name {body.name!r}."
                )

    @property
    def bodies(self) -> Mapping[str, Body]:
        """Return a copy of the body mapping."""
        return self._bodies.copy()

    def __len__(self) -> int:
        return len(self._bodies)

    def __iter__(self):
        return iter(self._bodies.values())

    def get_body(self, body_name: str) -> Body:
        """Return a body by its registered name."""
        try:
            return self._bodies[body_name]
        except KeyError:
            raise ValueError(
                f"Unknown body {body_name!r}."
            ) from None

    def resolve_region(self, reference: str) -> tuple[Body, str]:
        """Resolve a qualified body.region reference."""
        if not isinstance(reference, str) or not reference:
            raise ValueError(
                "Region reference must be a non-empty string."
            )

        body_name, separator, region_name = reference.partition(".")

        if (
            not separator
            or not body_name
            or not region_name
            or "." in region_name
        ):
            raise ValueError(
                f"Invalid region reference {reference!r}; "
                "expected 'body.region'."
            )

        body = self.get_body(body_name)
        available = body.region_names

        if region_name not in available:
            raise ValueError(
                f"Body {body_name!r} has no region {region_name!r}. "
                f"Available regions: {', '.join(sorted(available))}"
            )

        return body, region_name

    def resolve_participant(
        self,
        reference: str,
    ) -> tuple[Body, str | None]:
        """Resolve either a whole-body or body.region participant."""
        if not isinstance(reference, str) or not reference:
            raise ValueError(
                "Participant reference must be a non-empty string."
            )

        if "." not in reference:
            return self.get_body(reference), None

        return self.resolve_region(reference)


def _create_mesh_settings(definition: Any) -> MeshSettings:
    """Translate a finite-element discretization definition to mesh settings."""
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
        raise TypeError(
            "finite_element discretization size must be numeric."
        )

    if size <= 0:
        raise ValueError(
            "finite_element discretization size must be positive."
        )

    order = parameters.get("order", 1)
    if isinstance(order, bool) or not isinstance(order, int):
        raise TypeError(
            "finite_element discretization order must be an integer."
        )

    if order < 1:
        raise ValueError(
            "finite_element discretization order must be positive."
        )

    return MeshSettings(
        characteristic_length=float(size),
        order=order,
    )


def _create_lagrangian_discretization(
    definition: BodyDefinition,
    geometry: Any,
    comm: Any | None,
) -> BodyDiscretization:
    """Create a Lagrangian mesh, displacement space, and persistent field."""
    if definition.discretization is None:
        raise ValueError(
            "Lagrangian bodies require a discretization definition."
        )

    mesh_settings = _create_mesh_settings(definition.discretization)
    mesh_data = create_mesh([geometry], mesh_settings, comm=comm)
    body_mesh = BodyMesh(mesh_data)

    mesh = body_mesh.mesh
    displacement_space = fem.functionspace(
        mesh,
        ("Lagrange", 1, (mesh.geometry.dim,)),
    )

    displacement = fem.Function(displacement_space)
    displacement.name = "displacement"

    return BodyDiscretization(
        mesh=body_mesh,
        function_spaces={
            "displacement": displacement_space,
        },
        fields={
            "displacement": displacement,
        },
    )


def _create_body(
    name: str,
    definition: BodyDefinition,
    comm: Any | None,
) -> Body:
    """Construct one body and its Stage 1.1 infrastructure."""
    geometry = BodyGeometry(
        geometry=create_geometry(definition.geometry),
    )

    if definition.type == "rigid":
        if definition.discretization is not None:
            raise ValueError(
                f"Rigid body {name!r} cannot have a "
                "finite-element discretization."
            )

        return Body(
            name=name,
            definition=definition,
            body_kinematic_type=BodyKinematicType.RIGID,
            geometry=geometry,
        )

    if definition.type == "deformable":
        discretization = _create_lagrangian_discretization(
            definition,
            geometry.geometry,
            comm,
        )

        return Body(
            name=name,
            definition=definition,
            body_kinematic_type=BodyKinematicType.LAGRANGIAN,
            geometry=geometry,
            discretization=discretization,
        )

    raise ValueError(
        f"Unsupported body definition type {definition.type!r} "
        f"for body {name!r}."
    )


def create_body_registry(
    definitions: Mapping[str, BodyDefinition],
    comm: Any | None = None,
) -> BodyRegistry:
    """Construct the Stage 1.1 body registry and its body representations."""
    if not isinstance(definitions, Mapping):
        raise TypeError("definitions must be a mapping.")

    bodies: dict[str, Body] = {}

    for name, definition in definitions.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError(
                "Body definition keys must be non-empty strings."
            )

        if not isinstance(definition, BodyDefinition):
            raise TypeError(
                f"Body definition {name!r} must be a BodyDefinition."
            )

        bodies[name] = _create_body(name, definition, comm)

    return BodyRegistry(bodies)
