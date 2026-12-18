"""Tests for Stage 1.5 contact interaction resolution."""

from types import SimpleNamespace
from pathlib import Path

import pytest
import yaml

from granular_rves.mechanics.contact.rough import RoughContact
from granular_rves.mechanics.definitions import KinematicsDefinition
from granular_rves.problem.definition import (
    BodyDefinition,
    ContactDefinition,
    ContactPairDefinition,
    DiscretizationDefinition,
)
from granular_rves.problem.geometry.definition import GeometryDefinition
from granular_rves.runtime.body import (
    Body,
    BodyDiscretization,
    BodyGeometry,
    BodyKinematicType,
    BodyMesh,
    BodyRegistry,
)
from granular_rves.runtime.contact import (
    ContactRegistry,
    ResolvedContactPair,
    create_contact_registry,
)


class FakeGeometry:
    def __init__(self, facet_names=()):
        self.facet_names = tuple(facet_names)


def make_mesh_data():
    mesh = SimpleNamespace(
        topology=SimpleNamespace(dim=3),
        geometry=SimpleNamespace(dim=3),
    )
    physical_groups = {
        "volume": SimpleNamespace(dim=3),
        "top": SimpleNamespace(dim=2),
        "bottom": SimpleNamespace(dim=2),
    }
    return SimpleNamespace(
        mesh=mesh,
        physical_groups=physical_groups,
        cell_tags=object(),
        facet_tags=object(),
    )


def make_body(name, *, rigid=False):
    geometry_definition = GeometryDefinition(
        type="fake",
        parameters={},
    )

    if rigid:
        definition = BodyDefinition(
            type="rigid",
            geometry=geometry_definition,
        )
        return Body(
            name=name,
            definition=definition,
            body_kinematic_type=BodyKinematicType.RIGID,
            geometry=BodyGeometry(FakeGeometry()),
            discretization=None,
        )

    definition = BodyDefinition(
        type="deformable",
        geometry=geometry_definition,
        discretization=DiscretizationDefinition(
            type="finite_element",
            parameters={"size": 0.1},
        ),
        material=object(),
        kinematics=KinematicsDefinition(type="finite_strain", parameters={}),
    )

    return Body(
        name=name,
        definition=definition,
        body_kinematic_type=BodyKinematicType.LAGRANGIAN,
        geometry=BodyGeometry(
            FakeGeometry(("top", "bottom"))
        ),
        discretization=BodyDiscretization(
            mesh=BodyMesh(make_mesh_data())
        ),
    )


@pytest.fixture
def multibody_registry():
    return BodyRegistry({
        "displacement_driver": make_body(
            "displacement_driver",
            rigid=True,
        ),
        "upper_platen": make_body("upper_platen"),
        "specimen": make_body("specimen"),
        "lower_platen": make_body("lower_platen"),
    })


def rough_law():
    return {
        "type": "rough",
        "penalty_stiffness": 65000.0,
        "tangential_penalty_stiffness": 65000.0,
    }


def test_multibody_compaction_contact_pairs(multibody_registry):
    """Resolve the three configured contact pairs in the example."""

    example_path = (
        Path(__file__).resolve().parents[2]
        / "examples"
        / "multibody_compaction.yaml"
    )

    with example_path.open(encoding="utf-8") as stream:
        configuration = yaml.safe_load(stream)

    contact_config = configuration["contact"]

    pair_definitions = tuple(
        ContactPairDefinition(
            participants=tuple(pair["participants"]),
            law=pair["law"],
            name=pair.get("name"),
        )
        for pair in contact_config["pairs"]
    )
    definition = ContactDefinition(pairs=pair_definitions)

    registry = create_contact_registry(
        definition=definition,
        body_registry=multibody_registry,
    )

    assert isinstance(registry, ContactRegistry)
    assert len(registry) == 3

    expected = (
        (
            ("displacement_driver", None),
            ("upper_platen", "top"),
        ),
        (
            ("upper_platen", "bottom"),
            ("specimen", "top"),
        ),
        (
            ("specimen", "bottom"),
            ("lower_platen", "top"),
        ),
    )

    for pair, expected_participants in zip(registry, expected):
        assert isinstance(pair, ResolvedContactPair)
        assert tuple(
            (participant.body.name, participant.region_name)
            for participant in pair.participants
        ) == expected_participants
        assert isinstance(pair.law, RoughContact)

    assert multibody_registry.get_body(
        "displacement_driver"
    ).discretization is None


def test_no_contact_definition_returns_empty_registry(multibody_registry):
    registry = create_contact_registry(
        definition=None,
        body_registry=multibody_registry,
    )

    assert isinstance(registry, ContactRegistry)
    assert len(registry) == 0
    assert registry.pairs == ()


def test_contact_pair_preserves_definition(multibody_registry):
    definition = ContactDefinition(
        pairs=(
            ContactPairDefinition(
                participants=(
                    "upper_platen.bottom",
                    "specimen.top",
                ),
                law=rough_law(),
            ),
        ),
    )

    registry = create_contact_registry(definition, multibody_registry)

    assert registry.pairs[0].definition is definition.pairs[0]


def test_unknown_body_participant_rejected(multibody_registry):
    definition = ContactDefinition(
        pairs=(
            ContactPairDefinition(
                participants=("missing_body", "specimen.top"),
                law=rough_law(),
            ),
        ),
    )

    with pytest.raises(ValueError, match="Unknown body"):
        create_contact_registry(definition, multibody_registry)


def test_unknown_region_participant_rejected(multibody_registry):
    definition = ContactDefinition(
        pairs=(
            ContactPairDefinition(
                participants=("specimen.unknown", "lower_platen.top"),
                law=rough_law(),
            ),
        ),
    )

    with pytest.raises(ValueError, match="has no region"):
        create_contact_registry(definition, multibody_registry)


def test_contact_law_is_constructed_from_definition(multibody_registry):
    definition = ContactDefinition(
        pairs=(
            ContactPairDefinition(
                participants=(
                    "upper_platen.bottom",
                    "specimen.top",
                ),
                law=rough_law(),
            ),
        ),
    )

    registry = create_contact_registry(definition, multibody_registry)
    law = registry.pairs[0].law

    assert isinstance(law, RoughContact)
    assert law.penalty_stiffness == 65000.0
    assert law.tangential_penalty_stiffness == 65000.0
