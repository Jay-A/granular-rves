"""Tests for Stage 1.1 body construction and registry."""

from types import SimpleNamespace

import pytest

import granular_rves.runtime.body as body_module
from granular_rves.runtime.body import (
    Body,
    BodyDiscretization,
    BodyGeometry,
    BodyKinematicType,
    BodyMesh,
    BodyRegistry,
    _create_mesh_settings,
    _create_lagrangian_discretization,
    _create_body,
    create_body_registry,
)
from granular_rves.mechanics.definitions import KinematicsDefinition
from granular_rves.problem.definition import (
    BodyDefinition,
    DiscretizationDefinition,
)
from granular_rves.problem.geometry.definition import GeometryDefinition


class FakeGeometry:
    """Minimal buildable geometry for isolated body tests."""

    facet_names = ("left", "right", "top")


class FakeMesh:
    """Minimal mesh interface used by BodyMesh."""

    def __init__(self):
        self.topology = SimpleNamespace(dim=3)
        self.geometry = SimpleNamespace(dim=3)


class FakeFunction:
    """Minimal persistent FE field."""

    def __init__(self, space):
        self.function_space = space
        self.name = None


@pytest.fixture
def fake_geometry():
    return FakeGeometry()


@pytest.fixture
def rigid_definition():
    return BodyDefinition(
        type="rigid",
        geometry=GeometryDefinition(
            type="fake",
            parameters={},
        ),
    )


@pytest.fixture
def lagrangian_definition():
    return BodyDefinition(
        type="deformable",
        geometry=GeometryDefinition(
            type="fake",
            parameters={},
        ),
        discretization=DiscretizationDefinition(
            type="finite_element",
            parameters={"size": 0.25},
        ),
        # BodyDefinition currently checks presence, not concrete material type.
        material=object(),
        kinematics=KinematicsDefinition(
            type="finite_strain",
            parameters={},
        ),
    )


@pytest.fixture
def fake_mesh_data():
    mesh = FakeMesh()

    physical_groups = {
        "volume": SimpleNamespace(dim=3),
        "left": SimpleNamespace(dim=2),
        "right": SimpleNamespace(dim=2),
        "top": SimpleNamespace(dim=2),
    }

    return SimpleNamespace(
        mesh=mesh,
        physical_groups=physical_groups,
        cell_tags=object(),
        facet_tags=object(),
    )


@pytest.fixture
def mock_geometry_factory(monkeypatch, fake_geometry):
    monkeypatch.setattr(
        body_module,
        "create_geometry",
        lambda definition: fake_geometry,
    )


@pytest.fixture
def mock_fem(monkeypatch):
    """Replace FE construction while preserving construction flow."""

    function_spaces = []

    def functionspace(mesh, element):
        space = SimpleNamespace(mesh=mesh, element=element)
        function_spaces.append(space)
        return space

    monkeypatch.setattr(
        body_module.fem,
        "functionspace",
        functionspace,
    )
    monkeypatch.setattr(
        body_module.fem,
        "Function",
        FakeFunction,
    )

    return function_spaces


def test_rigid_body_construction(
    rigid_definition,
    mock_geometry_factory,
):
    registry = create_body_registry(
        {"indenter": rigid_definition},
    )

    body = registry.get_body("indenter")

    assert isinstance(body, Body)
    assert body.name == "indenter"
    assert body.body_kinematic_type is BodyKinematicType.RIGID
    assert isinstance(body.geometry, BodyGeometry)
    assert body.discretization is None


def test_rigid_body_does_not_require_volumetric_mesh(
    rigid_definition,
    mock_geometry_factory,
    monkeypatch,
):
    def fail_if_meshed(*args, **kwargs):
        pytest.fail("Rigid body construction must not generate a mesh.")

    monkeypatch.setattr(body_module, "create_mesh", fail_if_meshed)

    registry = create_body_registry(
        {"indenter": rigid_definition},
    )

    body = registry.get_body("indenter")

    assert body.body_kinematic_type is BodyKinematicType.RIGID
    assert body.discretization is None
    assert body.region_names == frozenset({"left", "right", "top"})


def test_lagrangian_body_construction(
    lagrangian_definition,
    mock_geometry_factory,
    fake_mesh_data,
    monkeypatch,
    mock_fem,
):
    mesh_calls = []

    def fake_create_mesh(geometry, settings, comm=None):
        mesh_calls.append((geometry, settings, comm))
        return fake_mesh_data

    monkeypatch.setattr(
        body_module,
        "create_mesh",
        fake_create_mesh,
    )

    registry = create_body_registry(
        {"specimen": lagrangian_definition},
    )

    body = registry.get_body("specimen")

    assert body.body_kinematic_type is BodyKinematicType.LAGRANGIAN
    assert isinstance(body.discretization, BodyDiscretization)
    assert isinstance(body.discretization.mesh, BodyMesh)

    assert len(mesh_calls) == 1
    assert mesh_calls[0][0] == [body.geometry.geometry]

    assert set(body.discretization.function_spaces) == {"displacement"}
    assert set(body.discretization.fields) == {"displacement"}

    displacement = body.discretization.fields["displacement"]
    assert displacement.name == "displacement"

    assert len(mock_fem) == 1
    assert mock_fem[0].element == (
        "Lagrange",
        1,
        (fake_mesh_data.mesh.geometry.dim,),
    )


def test_body_mesh_exposes_mesh_and_tags(fake_mesh_data):
    mesh = BodyMesh(fake_mesh_data)

    assert mesh.mesh is fake_mesh_data.mesh
    assert mesh.physical_groups is fake_mesh_data.physical_groups
    assert mesh.cell_tags is fake_mesh_data.cell_tags
    assert mesh.facet_tags is fake_mesh_data.facet_tags
    assert mesh.facet_names == frozenset({"left", "right", "top"})


def test_body_geometry_exposes_named_facets(fake_geometry):
    geometry = BodyGeometry(fake_geometry)

    assert geometry.region_names == frozenset(
        {"left", "right", "top"}
    )


def test_registry_lookup_and_enumeration(
    rigid_definition,
    mock_geometry_factory,
):
    registry = create_body_registry(
        {
            "indenter": rigid_definition,
        },
    )

    assert len(registry) == 1
    assert list(registry)[0].name == "indenter"
    assert registry.bodies["indenter"] is registry.get_body("indenter")


def test_registry_returns_mapping_copy(
    rigid_definition,
    mock_geometry_factory,
):
    registry = create_body_registry(
        {"indenter": rigid_definition},
    )

    bodies = registry.bodies
    bodies.clear()

    assert len(registry) == 1
    assert "indenter" in registry.bodies


def test_registry_rejects_unknown_body(
    rigid_definition,
    mock_geometry_factory,
):
    registry = create_body_registry(
        {"indenter": rigid_definition},
    )

    with pytest.raises(ValueError, match="Unknown body"):
        registry.get_body("unknown")


def test_resolve_whole_body_participant(
    rigid_definition,
    mock_geometry_factory,
):
    registry = create_body_registry(
        {"indenter": rigid_definition},
    )

    body, region = registry.resolve_participant("indenter")

    assert body.name == "indenter"
    assert region is None


def test_resolve_named_region(
    rigid_definition,
    mock_geometry_factory,
):
    registry = create_body_registry(
        {"indenter": rigid_definition},
    )

    body, region = registry.resolve_region("indenter.left")

    assert body.name == "indenter"
    assert region == "left"


def test_resolve_region_rejects_unknown_region(
    rigid_definition,
    mock_geometry_factory,
):
    registry = create_body_registry(
        {"indenter": rigid_definition},
    )

    with pytest.raises(ValueError, match="has no region"):
        registry.resolve_region("indenter.unknown")


@pytest.mark.parametrize(
    "reference",
    [
        "",
        ".left",
        "indenter.",
        "indenter.left.extra",
    ],
)
def test_resolve_region_rejects_malformed_reference(
    rigid_definition,
    mock_geometry_factory,
    reference,
):
    registry = create_body_registry(
        {"indenter": rigid_definition},
    )

    with pytest.raises(ValueError, match="non-empty string|Invalid region reference"):
        registry.resolve_region(reference)


def test_lagrangian_body_requires_discretization():
    with pytest.raises(ValueError, match="require a BodyDiscretization"):
        Body(
            name="specimen",
            definition=BodyDefinition(
                type="deformable",
                geometry=GeometryDefinition("fake", {}),
                discretization=DiscretizationDefinition(
                    "finite_element",
                    {"size": 0.25},
                ),
                material=object(),
        kinematics=KinematicsDefinition(
            type="finite_strain",
            parameters={},
        ),
            ),
            body_kinematic_type=BodyKinematicType.LAGRANGIAN,
            geometry=BodyGeometry(FakeGeometry()),
            discretization=None,
        )


def test_rigid_body_rejects_discretization(
    rigid_definition,
):
    with pytest.raises(ValueError, match="cannot have"):
        Body(
            name="indenter",
            definition=rigid_definition,
            body_kinematic_type=BodyKinematicType.RIGID,
            geometry=BodyGeometry(FakeGeometry()),
            discretization=BodyDiscretization(
                mesh=BodyMesh(SimpleNamespace()),
            ),
        )


def test_unsupported_eulerian_construction_is_explicitly_rejected():
    with pytest.raises(NotImplementedError, match="not yet supported"):
        Body(
            name="fluid",
            definition=BodyDefinition(
                type="rigid",
                geometry=GeometryDefinition("fake", {}),
            ),
            body_kinematic_type=BodyKinematicType.EULERIAN,
            geometry=BodyGeometry(FakeGeometry()),
        )


@pytest.mark.parametrize(
    ("parameters", "exception", "message"),
    [
        ({}, ValueError, "requires a 'size'"),
        ({"size": True}, TypeError, "must be numeric"),
        ({"size": -1.0}, ValueError, "must be positive"),
        ({"size": 0.25, "order": 1.5}, TypeError, "must be an integer"),
        ({"size": 0.25, "order": 0}, ValueError, "must be positive"),
        ({"size": 0.25, "unknown": 1}, ValueError, "Unsupported"),
    ],
)
def test_mesh_settings_validation(parameters, exception, message):
    definition = DiscretizationDefinition(
        type="finite_element",
        parameters=parameters,
    )

    with pytest.raises(exception, match=message):
        _create_mesh_settings(definition)


def test_mesh_settings_preserve_mesh_order():
    settings = _create_mesh_settings(
        DiscretizationDefinition(
            type="finite_element",
            parameters={
                "size": 0.25,
                "order": 2,
            },
        )
    )

    assert settings.characteristic_length == 0.25
    assert settings.order == 2

def test_lagrangian_discretization_constructs_persistent_displacement(
    lagrangian_definition,
    fake_geometry,
    fake_mesh_data,
    monkeypatch,
    mock_fem,
):
    comm = object()
    calls = []

    def fake_create_mesh(geometries, settings, comm=None):
        calls.append((geometries, settings, comm))
        return fake_mesh_data

    monkeypatch.setattr(body_module, "create_mesh", fake_create_mesh)

    discretization = _create_lagrangian_discretization(
        lagrangian_definition,
        fake_geometry,
        comm,
    )

    assert calls[0][0] == [fake_geometry]
    assert calls[0][1].characteristic_length == 0.25
    assert calls[0][2] is comm

    space = discretization.function_spaces["displacement"]
    displacement = discretization.fields["displacement"]

    assert space.mesh is fake_mesh_data.mesh
    assert space.element == ("Lagrange", 1, (3,))
    assert displacement.function_space is space
    assert displacement.name == "displacement"
    assert len(mock_fem) == 1


def test_create_body_constructs_lagrangian_body(
    lagrangian_definition,
    fake_geometry,
    fake_mesh_data,
    monkeypatch,
    mock_fem,
):
    monkeypatch.setattr(
        body_module,
        "create_geometry",
        lambda definition: fake_geometry,
    )
    monkeypatch.setattr(
        body_module,
        "create_mesh",
        lambda geometries, settings, comm=None: fake_mesh_data,
    )

    body = _create_body(
        "specimen",
        lagrangian_definition,
        None,
    )

    assert body.name == "specimen"
    assert body.body_kinematic_type is BodyKinematicType.LAGRANGIAN
    assert body.geometry.geometry is fake_geometry
    assert isinstance(body.discretization, BodyDiscretization)
    assert body.discretization.mesh.mesh is fake_mesh_data.mesh
    assert body.discretization.fields["displacement"].name == "displacement"


def test_create_body_constructs_meshless_rigid_body(
    rigid_definition,
    fake_geometry,
    monkeypatch,
):
    monkeypatch.setattr(
        body_module,
        "create_geometry",
        lambda definition: fake_geometry,
    )

    body = _create_body("driver", rigid_definition, None)

    assert body.body_kinematic_type is BodyKinematicType.RIGID
    assert body.geometry.geometry is fake_geometry
    assert body.discretization is None



def test_body_registry_rejects_non_mapping():
    with pytest.raises(TypeError, match="must be a mapping"):
        BodyRegistry([])


def test_body_registry_rejects_non_body_entry():
    with pytest.raises(TypeError, match="must be a Body"):
        BodyRegistry({"specimen": object()})


def test_body_registry_rejects_mismatched_body_name(
    rigid_definition,
    mock_geometry_factory,
):
    body = _create_body("actual_name", rigid_definition, None)

    with pytest.raises(ValueError, match="does not match"):
        BodyRegistry({"different_name": body})
