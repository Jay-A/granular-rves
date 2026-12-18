"""Runtime loading configuration and target resolution."""

from __future__ import annotations

from dataclasses import dataclass

from granular_rves.problem.definition import LoadingDefinition
from granular_rves.runtime.body import Body, BodyRegistry
from granular_rves.runtime.boundary import ResolvedBoundary, resolve_boundary


@dataclass(frozen=True)
class ResolvedLoading:
    """A loading definition resolved against a registered body."""

    definition: LoadingDefinition
    body: Body
    boundary: ResolvedBoundary | None = None


def resolve_loading(
    definition: LoadingDefinition | None,
    body_registry: BodyRegistry,
) -> ResolvedLoading | None:
    """Resolve a loading target against the body registry.

    Driver loading targets a rigid body directly and does not require
    a contact interaction.

    Body/region loading targets a resolved boundary selection.
    """

    if definition is None:
        return None

    if definition.driver is not None:
        body = body_registry.get_body(definition.driver)

        if body.definition.type != "rigid":
            raise ValueError(
                f"Loading driver {definition.driver!r} must reference "
                "a rigid body."
            )

        return ResolvedLoading(
            definition=definition,
            body=body,
        )

    if definition.body is None or definition.region is None:
        raise ValueError(
            "Loading must specify either a driver or a body and region."
        )

    boundary = resolve_boundary(
        body_registry=body_registry,
        body_name=definition.body,
        region_name=definition.region,
    )

    return ResolvedLoading(
        definition=definition,
        body=boundary.body,
        boundary=boundary,
    )
