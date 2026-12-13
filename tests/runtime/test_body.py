"""Tests for body runtime and body-scoped participant resolution."""
import pytest

from granular_rves.problem.definition import BodyDefinition
from granular_rves.problem.geometry.definition import GeometryDefinition
from granular_rves.problem.geometry.geometry_types import Cylinder
from granular_rves.runtime.body import BodyRegistry, BodyRuntime


def make_body(name: str) -> BodyRuntime:
    definition = BodyDefinition(
        type="rigid",
        geometry=GeometryDefinition(type="cylinder", parameters={}),
    )
    geometry = Cylinder(x0=(0, 0, 0), x1=(0, 0, 1), radius=0.5)
    return BodyRuntime(name=name, definition=definition, geometry=geometry)


def make_registry() -> BodyRegistry:
    return BodyRegistry({
        "specimen": make_body("specimen"),
        "platen": make_body("platen"),
    })


def test_resolve_region_is_scoped_to_body():
    registry = make_registry()
    specimen, region = registry.resolve_region("specimen.top")
    platen, platen_region = registry.resolve_region("platen.top")

    assert specimen.name == "specimen"
    assert region == "top"
    assert platen.name == "platen"
    assert platen_region == "top"


def test_geometry_facets_are_available_without_yaml_region_declarations():
    body = make_body("specimen")

    assert body.facet_names == {"top", "bottom", "lateral"}


def test_resolve_whole_body_participant():
    body, region = make_registry().resolve_participant("platen")

    assert body.name == "platen"
    assert region is None


def test_resolve_region_participant():
    body, region = make_registry().resolve_participant("specimen.bottom")

    assert body.name == "specimen"
    assert region == "bottom"


def test_unknown_body_is_rejected():
    with pytest.raises(ValueError, match="Unknown body"):
        make_registry().get_body("unknown")


def test_unknown_region_is_rejected():
    with pytest.raises(ValueError, match="no facet"):
        make_registry().resolve_region("specimen.side")


@pytest.mark.parametrize(
    ("reference", "message"),
    [
        ("", "non-empty string"),
        (".top", "Invalid region reference"),
        ("specimen.", "Invalid region reference"),
        ("specimen.top.extra", "Invalid region reference"),
    ],
)
def test_malformed_region_reference_is_rejected(reference, message):
    with pytest.raises(ValueError, match=message):
        make_registry().resolve_region(reference)


def test_registry_rejects_mismatched_body_name():
    with pytest.raises(ValueError, match="does not match"):
        BodyRegistry({"other": make_body("specimen")})


def test_registry_returns_copy_of_body_mapping():
    registry = make_registry()
    bodies = registry.bodies
    bodies.clear()

    assert set(registry.bodies) == {"specimen", "platen"}


def test_create_body_registry_builds_one_mesh_per_deformable_body(monkeypatch):
    from types import SimpleNamespace

    from granular_rves.mechanics.definitions import MaterialDefinition
    from granular_rves.problem.definition import DiscretizationDefinition
    import granular_rves.runtime.body as body_module

    geometry = SimpleNamespace(facet_names=("top", "bottom", "lateral"))
    mesh_data = object()
    mesh_calls = []

    monkeypatch.setattr(body_module, "create_geometry", lambda definition: geometry)

    def fake_create_mesh(geometries, settings, comm=None):
        mesh_calls.append((geometries, settings, comm))
        return mesh_data

    monkeypatch.setattr(body_module, "create_mesh", fake_create_mesh)

    definition = BodyDefinition(
        type="deformable",
        geometry=GeometryDefinition(type="cylinder", parameters={}),
        discretization=DiscretizationDefinition(
            type="finite_element",
            parameters={"size": 0.1, "order": 2},
        ),
        material=MaterialDefinition(type="linear_elastic", parameters={}),
    )

    registry = body_module.create_body_registry({"specimen": definition})

    body = registry.get_body("specimen")
    assert body.geometry is geometry
    assert body.mesh_data is mesh_data
    assert body.formulation is None

    assert len(mesh_calls) == 1
    geometries, settings, comm = mesh_calls[0]
    assert geometries == [geometry]
    assert settings.characteristic_length == pytest.approx(0.1)
    assert settings.order == 2
    assert comm is None


def test_create_body_registry_leaves_rigid_body_meshless(monkeypatch):
    from types import SimpleNamespace

    import granular_rves.runtime.body as body_module

    geometry = SimpleNamespace(facet_names=("top", "bottom", "lateral"))
    monkeypatch.setattr(body_module, "create_geometry", lambda definition: geometry)

    def unexpected_mesh(*args, **kwargs):
        pytest.fail("Rigid bodies must not be meshed.")

    monkeypatch.setattr(body_module, "create_mesh", unexpected_mesh)

    definition = BodyDefinition(
        type="rigid",
        geometry=GeometryDefinition(type="cylinder", parameters={}),
    )

    registry = body_module.create_body_registry({"platen": definition})

    body = registry.get_body("platen")
    assert body.geometry is geometry
    assert body.mesh_data is None
    assert body.facet_names == {"top", "bottom", "lateral"}


def test_create_body_registry_rejects_unknown_discretization():
    from granular_rves.mechanics.definitions import MaterialDefinition
    from granular_rves.problem.definition import DiscretizationDefinition
    from granular_rves.runtime.body import create_body_registry

    definition = BodyDefinition(
        type="deformable",
        geometry=GeometryDefinition(type="cylinder", parameters={}),
        discretization=DiscretizationDefinition(
            type="particle",
            parameters={"size": 0.1},
        ),
        material=MaterialDefinition(type="linear_elastic", parameters={}),
    )

    with pytest.raises(ValueError, match="Unsupported discretization type"):
        create_body_registry({"specimen": definition})


def test_create_body_registry_rejects_unknown_finite_element_parameter():
    from granular_rves.mechanics.definitions import MaterialDefinition
    from granular_rves.problem.definition import DiscretizationDefinition
    from granular_rves.runtime.body import create_body_registry

    definition = BodyDefinition(
        type="deformable",
        geometry=GeometryDefinition(type="cylinder", parameters={}),
        discretization=DiscretizationDefinition(
            type="finite_element",
            parameters={"size": 0.1, "mesh_order": 2},
        ),
        material=MaterialDefinition(type="linear_elastic", parameters={}),
    )

    with pytest.raises(ValueError, match="Unsupported finite_element"):
        create_body_registry({"specimen": definition})
