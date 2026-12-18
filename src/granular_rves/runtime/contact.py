"""Runtime contact-pair resolution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

from granular_rves.mechanics.contact.base import ContactLaw
from granular_rves.mechanics.contact.factory import create_contact_law
from granular_rves.problem.definition import ContactDefinition, ContactPairDefinition
from granular_rves.runtime.body import BodyRegistry
from granular_rves.runtime.boundary import ResolvedBoundary, resolve_boundary


@dataclass(frozen=True)
class ResolvedContactPair:
    """A contact pair resolved against registered bodies."""

    definition: ContactPairDefinition
    participants: tuple[ResolvedBoundary, ResolvedBoundary]
    law: ContactLaw


class ContactRegistry:
    """Ordered collection of resolved contact pairs."""

    def __init__(
        self,
        pairs: tuple[ResolvedContactPair, ...] = (),
    ) -> None:
        if not all(isinstance(pair, ResolvedContactPair) for pair in pairs):
            raise TypeError(
                "ContactRegistry entries must be ResolvedContactPair instances."
            )
        self._pairs = tuple(pairs)

    @property
    def pairs(self) -> tuple[ResolvedContactPair, ...]:
        return self._pairs

    def __iter__(self) -> Iterator[ResolvedContactPair]:
        return iter(self._pairs)

    def __len__(self) -> int:
        return len(self._pairs)


def _resolve_participant(
    body_registry: BodyRegistry,
    reference: str,
) -> ResolvedBoundary:
    """Resolve a whole-body or named-region contact participant."""
    body, region_name = body_registry.resolve_participant(reference)
    return resolve_boundary(
        body_registry=body_registry,
        body_name=body.name,
        region_name=region_name,
    )


def create_contact_registry(
    definition: ContactDefinition | None,
    body_registry: BodyRegistry,
) -> ContactRegistry:
    """Resolve configured contact pairs against registered bodies."""
    if definition is None:
        return ContactRegistry()

    resolved_pairs = []

    for pair_definition in definition.pairs:
        participants = tuple(
            _resolve_participant(body_registry, reference)
            for reference in pair_definition.participants
        )

        law = create_contact_law(pair_definition.law)

        resolved_pairs.append(
            ResolvedContactPair(
                definition=pair_definition,
                participants=participants,
                law=law,
            )
        )

    return ContactRegistry(tuple(resolved_pairs))
