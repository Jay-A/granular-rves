"""Tests for Stage 1.4 loading target resolution."""

from types import SimpleNamespace

import pytest

from granular_rves.mechanics.definitions import KinematicsDefinition
from granular_rves.problem.definition import (
    BodyDefinition,
    DiscretizationDefinition,
    LoadingDefinition,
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
from granular_rves.runtime.boundary import ResolvedBoundary
from granular_rves.runtime.loading import ResolvedLoading, resolve_loading


class FakeGeometry:
    facet_names = ("top", "bottom", "lateral")


def make_mesh_data():
    mesh = SimpleNamespace(
        topology=SimpleNamespace(dim=3),
        geometry=SimpleNamespace(dim=3),
    )
    physical_groups = {
        "volume": SimpleNamespace(dim=3),
        "top": SimpleNamespace(dim=2),
        "bottom": SimpleNamespace(dim=2),
        "lateral": SimpleNamespace(dim=2),
    }
    return SimpleNamespace(
        mesh=mesh,
        physical_groups=physical_groups,
        cell_tags=object(),
        facet_tags=object(),
    )


def make_body(name, *, rigid=True):
    geometry_definition = GeometryDefinition(
        type="fake",
        parameters={},
    )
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
            mesh=BodyMesh(make_mesh_data())
        )

    return Body(
        name=name,
        definition=definition,
        body_kinematic_type=kinematic_type,
        geometry=geometry,
        discretization=discretization,
    )


@pytest.fixture
def body_registry():
    return BodyRegistry({
        "driver": make_body("driver"),
        "platen": make_body("platen", rigid=False),
    })


def test_resolve_rigid_driver_without_contact_or_boundary(body_registry):
    driver = body_registry.get_body("driver")
    definition = LoadingDefinition(
        type="displacement",
        component="z",
        value=-0.05,
        driver="driver",
    )

    resolved = resolve_loading(definition, body_registry)

    assert isinstance(resolved, ResolvedLoading)
    assert resolved.definition is definition
    assert resolved.body is driver
    assert resolved.boundary is None
    assert driver.discretization is None


def test_resolve_body_region_loading(body_registry):
    platen = body_registry.get_body("platen")
    definition = LoadingDefinition(
        type="traction",
        component="z",
        value=-1.0,
        body="platen",
        region="top",
    )

    resolved = resolve_loading(definition, body_registry)

    assert isinstance(resolved, ResolvedLoading)
    assert resolved.definition is definition
    assert resolved.body is platen
    assert isinstance(resolved.boundary, ResolvedBoundary)
    assert resolved.boundary.body is platen
    assert resolved.boundary.region_name == "top"


def test_no_loading_returns_none(body_registry):
    assert resolve_loading(None, body_registry) is None


def test_unknown_driver_rejected(body_registry):
    definition = LoadingDefinition(
        type="displacement",
        component="z",
        value=-0.05,
        driver="missing",
    )

    with pytest.raises(ValueError, match="Unknown body"):
        resolve_loading(definition, body_registry)


def test_deformable_body_cannot_be_loading_driver(body_registry):
    definition = LoadingDefinition(
        type="displacement",
        component="z",
        value=-0.05,
        driver="platen",
    )

    with pytest.raises(ValueError, match="must reference a rigid body"):
        resolve_loading(definition, body_registry)
