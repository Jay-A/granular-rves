"""Tests for Stage 1.3 boundary selection and resolution."""

from types import SimpleNamespace

import pytest

from granular_rves.mechanics.definitions import KinematicsDefinition
from granular_rves.problem.definition import (
    BodyDefinition,
    BoundaryConditionDefinition,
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
from granular_rves.runtime.boundary import (
    BoundaryConditionRegistry,
    ResolvedBoundary,
    create_boundary_condition_registry,
    resolve_boundary,
)


class FakeGeometry:
    facet_names = ("top", "bottom", "lateral")


def make_mesh_data(regions):
    mesh = SimpleNamespace(
        topology=SimpleNamespace(dim=3),
        geometry=SimpleNamespace(dim=3),
    )
    physical_groups = {
        "volume": SimpleNamespace(dim=3),
        **{
            name: SimpleNamespace(dim=2)
            for name in regions
        },
    }
    return SimpleNamespace(
        mesh=mesh,
        physical_groups=physical_groups,
        cell_tags=object(),
        facet_tags=object(),
    )


def make_body(name, *, rigid=True, regions=("top", "bottom", "lateral")):
    geometry_definition = GeometryDefinition(type="fake", parameters={})
    geometry = BodyGeometry(FakeGeometry())

    if rigid:
        definition = BodyDefinition(
            type="rigid",
            geometry=geometry_definition,
        )
        kinematic_type = BodyKinematicType.RIGID
        discretization = None
    else:
        definition = BodyDefinition(
            type="deformable",
            geometry=geometry_definition,
            discretization=DiscretizationDefinition(
                type="finite_element",
                parameters={"size": 0.1},
            ),
            material=object(),
            kinematics=KinematicsDefinition(
                type="finite_strain",
                parameters={},
            ),
        )
        kinematic_type = BodyKinematicType.LAGRANGIAN
        discretization = BodyDiscretization(
            mesh=BodyMesh(make_mesh_data(regions))
        )

    return Body(
        name=name,
        definition=definition,
        body_kinematic_type=kinematic_type,
        geometry=geometry,
        discretization=discretization,
    )


def make_definition(body, region=None, component="z", value=0.0):
    return BoundaryConditionDefinition(
        body=body,
        region=region,
        type="displacement",
        parameters={"component": component, "value": value},
    )


@pytest.fixture
def body_registry():
    return BodyRegistry({
        "driver": make_body("driver"),
        "platen": make_body("platen", rigid=False),
    })


def test_resolve_full_rigid_body_boundary_without_mesh(body_registry):
    body = body_registry.get_body("driver")
    boundary = resolve_boundary(body_registry, body_name="driver")

    assert isinstance(boundary, ResolvedBoundary)
    assert boundary.body is body
    assert boundary.region_name is None
    assert body.discretization is None


def test_resolve_named_deformable_body_region(body_registry):
    body = body_registry.get_body("platen")
    boundary = resolve_boundary(
        body_registry,
        body_name="platen",
        region_name="top",
    )

    assert boundary.body is body
    assert boundary.region_name == "top"


def test_unknown_body_rejected(body_registry):
    with pytest.raises(ValueError, match="Unknown body"):
        resolve_boundary(body_registry, body_name="missing")


def test_unknown_region_rejected(body_registry):
    with pytest.raises(ValueError, match="has no region"):
        resolve_boundary(
            body_registry,
            body_name="platen",
            region_name="inside",
        )


def test_boundary_condition_registry_preserves_order(body_registry):
    definitions = (
        make_definition("driver"),
        make_definition("platen", region="top"),
        make_definition("platen", region="bottom"),
    )

    registry = create_boundary_condition_registry(definitions, body_registry)

    assert isinstance(registry, BoundaryConditionRegistry)
    assert len(registry) == 3
    assert [item.definition for item in registry] == list(definitions)
    assert [item.boundary.body.name for item in registry] == [
        "driver", "platen", "platen"
    ]
    assert [item.boundary.region_name for item in registry] == [
        None, "top", "bottom"
    ]


def test_registry_rejects_invalid_entries():
    with pytest.raises(TypeError, match="ResolvedBoundaryCondition"):
        BoundaryConditionRegistry([object()])
