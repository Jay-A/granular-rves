"""Runtime boundary selections and boundary-condition resolution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Iterator

from granular_rves.problem.definition import BoundaryConditionDefinition
from granular_rves.runtime.body import Body, BodyRegistry


@dataclass(frozen=True)
class ResolvedBoundary:
    """A resolved selection of a body's exterior boundary or named region.

    region_name=None selects the body's full exterior boundary.
    A string selects one named geometric surface region.
    """

    body: Body
    region_name: str | None = None


@dataclass(frozen=True)
class ResolvedBoundaryCondition:
    """A boundary-condition definition resolved against a registered body."""

    definition: BoundaryConditionDefinition
    boundary: ResolvedBoundary


class BoundaryConditionRegistry:
    """Ordered collection of resolved boundary conditions."""

    def __init__(
        self,
        conditions: Iterable[ResolvedBoundaryCondition] = (),
    ) -> None:
        self._conditions = tuple(conditions)

        if not all(
            isinstance(condition, ResolvedBoundaryCondition)
            for condition in self._conditions
        ):
            raise TypeError(
                "BoundaryConditionRegistry entries must be "
                "ResolvedBoundaryCondition instances."
            )

    @property
    def conditions(self) -> tuple[ResolvedBoundaryCondition, ...]:
        return self._conditions

    def __iter__(self) -> Iterator[ResolvedBoundaryCondition]:
        return iter(self._conditions)

    def __len__(self) -> int:
        return len(self._conditions)


def resolve_boundary(
    body_registry: BodyRegistry,
    body_name: str,
    region_name: str | None = None,
) -> ResolvedBoundary:
    """Resolve a full-body or named-region boundary selection."""

    body = body_registry.get_body(body_name)

    if region_name is None:
        return ResolvedBoundary(body=body)

    resolved_body, resolved_region = body_registry.resolve_region(
        f"{body_name}.{region_name}"
    )

    return ResolvedBoundary(
        body=resolved_body,
        region_name=resolved_region,
    )


def create_boundary_condition_registry(
    definitions: Iterable[BoundaryConditionDefinition],
    body_registry: BodyRegistry,
) -> BoundaryConditionRegistry:
    """Resolve boundary-condition definitions against the body registry."""

    resolved_conditions = []

    for definition in definitions:
        boundary = resolve_boundary(
            body_registry=body_registry,
            body_name=definition.body,
            region_name=definition.region,
        )

        resolved_conditions.append(
            ResolvedBoundaryCondition(
                definition=definition,
                boundary=boundary,
            )
        )

    return BoundaryConditionRegistry(resolved_conditions)
