"""Tests for Stage 1.2 body formulations and registry."""

from types import SimpleNamespace

import pytest

from granular_rves.mechanics.definitions import (
    KinematicsDefinition,
    MaterialDefinition,
)
from granular_rves.mechanics.kinematics.types import ContinuumKinematicsType
from granular_rves.problem.definition import (
    BodyDefinition,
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
from granular_rves.runtime.formulation import (
    BodyFormulation,
    FormulationRegistry,
    create_formulation_registry,
)


def make_body(
    name,
    *,
    rigid=False,
    kinematics_type="small_strain",
    material_type="linear_elastic",
    material_parameters=None,
):
    """Build a lightweight body without generating a mesh."""
    geometry_definition = GeometryDefinition(
        type="fake",
        parameters={},
    )
    geometry = BodyGeometry(
        geometry=SimpleNamespace(facet_names=()),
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
            geometry=geometry,
        )

    if material_parameters is None:
        material_parameters = {
            "youngs_modulus": 1000.0,
            "poisson_ratio": 0.3,
        }

    definition = BodyDefinition(
        type="deformable",
        geometry=geometry_definition,
        discretization=DiscretizationDefinition(
            type="finite_element",
            parameters={"size": 0.1},
        ),
        kinematics=KinematicsDefinition(
            type=kinematics_type,
            parameters={},
        ),
        material=MaterialDefinition(
            type=material_type,
            parameters=material_parameters,
        ),
    )

    mesh_data = SimpleNamespace(
        mesh=object(),
        physical_groups={},
        cell_tags=None,
        facet_tags=None,
    )
    discretization = BodyDiscretization(
        mesh=BodyMesh(mesh_data),
    )

    return Body(
        name=name,
        definition=definition,
        body_kinematic_type=BodyKinematicType.LAGRANGIAN,
        geometry=geometry,
        discretization=discretization,
    )


def test_rigid_body_gets_rigid_formulation():
    body = make_body("indenter", rigid=True)
    registry = create_formulation_registry(BodyRegistry({"indenter": body}))

    formulation = registry.get_formulation("indenter")

    assert formulation.body is body
    assert formulation.kinematics_type is None
    assert formulation.material is None


@pytest.mark.parametrize(
    ("material_type", "kinematics_type", "parameters", "expected_class"),
    [
        (
            "linear_elastic",
            "small_strain",
            {"youngs_modulus": 1000.0, "poisson_ratio": 0.3},
            "LinearElastic",
        ),
        (
            "neo_hookean",
            "finite_strain",
            {"youngs_modulus": 1000.0, "poisson_ratio": 0.3},
            "NeoHookean",
        ),
        (
            "mooney_rivlin",
            "finite_strain",
            {"c10": 2.0, "c01": 3.0, "bulk_modulus": 100.0},
            "MooneyRivlin",
        ),
    ],
)
def test_deformable_body_material_construction(
    material_type,
    kinematics_type,
    parameters,
    expected_class,
):
    body = make_body(
        "specimen",
        kinematics_type=kinematics_type,
        material_type=material_type,
        material_parameters=parameters,
    )

    registry = create_formulation_registry(BodyRegistry({"specimen": body}))
    formulation = registry.get_formulation("specimen")

    assert formulation.body is body
    assert formulation.kinematics_type is ContinuumKinematicsType(
        kinematics_type
    )
    assert type(formulation.material).__name__ == expected_class


@pytest.mark.parametrize(
    ("material_type", "kinematics_type", "parameters"),
    [
        (
            "linear_elastic",
            "finite_strain",
            {"youngs_modulus": 1000.0, "poisson_ratio": 0.3},
        ),
        (
            "neo_hookean",
            "small_strain",
            {"youngs_modulus": 1000.0, "poisson_ratio": 0.3},
        ),
        (
            "mooney_rivlin",
            "small_strain",
            {"c10": 2.0, "c01": 3.0, "bulk_modulus": 100.0},
        ),
    ],
)
def test_incompatible_material_and_kinematics_rejected(
    material_type,
    kinematics_type,
    parameters,
):
    body = make_body(
        "specimen",
        kinematics_type=kinematics_type,
        material_type=material_type,
        material_parameters=parameters,
    )

    with pytest.raises(ValueError, match="kinematics requires"):
        create_formulation_registry(BodyRegistry({"specimen": body}))


def test_unknown_material_type_rejected():
    body = make_body(
        "specimen",
        material_type="unknown_material",
    )

    with pytest.raises(ValueError, match="Unsupported material type"):
        create_formulation_registry(BodyRegistry({"specimen": body}))


def test_unknown_kinematics_type_rejected():
    body = make_body(
        "specimen",
        kinematics_type="unknown_kinematics",
    )

    with pytest.raises(ValueError, match="Unsupported continuum kinematics"):
        create_formulation_registry(BodyRegistry({"specimen": body}))


def test_material_constructor_validates_parameters():
    body = make_body(
        "specimen",
        material_parameters={
            "youngs_modulus": -1.0,
            "poisson_ratio": 0.3,
        },
    )

    with pytest.raises(ValueError, match="youngs_modulus must be positive"):
        create_formulation_registry(BodyRegistry({"specimen": body}))


def test_formulation_registry_preserves_body_identity():
    body = make_body("specimen")
    body_registry = BodyRegistry({"specimen": body})

    registry = create_formulation_registry(body_registry)

    assert len(registry) == 1
    assert registry.get_formulation("specimen").body is body
    assert registry.formulations["specimen"].body is body


def test_formulation_registry_returns_mapping_copy():
    body = make_body("specimen")
    registry = create_formulation_registry(
        BodyRegistry({"specimen": body})
    )

    formulations = registry.formulations
    formulations.clear()

    assert len(registry) == 1
    assert "specimen" in registry.formulations


def test_formulation_registry_rejects_missing_formulation():
    body = make_body("specimen")

    with pytest.raises(ValueError, match="Missing formulations"):
        FormulationRegistry(
            BodyRegistry({"specimen": body}),
            {},
        )


def test_formulation_registry_rejects_unknown_body():
    body = make_body("specimen")
    other_body = make_body("other")

    with pytest.raises(ValueError, match="unknown bodies"):
        FormulationRegistry(
            BodyRegistry({"specimen": body}),
            {
                "specimen": BodyFormulation(
                    body=body,
                    kinematics_type=ContinuumKinematicsType.SMALL_STRAIN,
                    material=create_formulation_registry(
                        BodyRegistry({"specimen": body})
                    ).get_formulation("specimen").material,
                ),
                "other": BodyFormulation(
                    body=other_body,
                    kinematics_type=ContinuumKinematicsType.SMALL_STRAIN,
                    material=create_formulation_registry(
                        BodyRegistry({"other": other_body})
                    ).get_formulation("other").material,
                ),
            },
        )


def test_formulation_registry_rejects_different_body_instance():
    registered_body = make_body("specimen")
    other_body = make_body("specimen")

    other_formulation = create_formulation_registry(
        BodyRegistry({"specimen": other_body})
    ).get_formulation("specimen")

    with pytest.raises(ValueError, match="exact Body instance"):
        FormulationRegistry(
            BodyRegistry({"specimen": registered_body}),
            {"specimen": other_formulation},
        )


def test_rigid_formulation_rejects_continuum_material():
    body = make_body("indenter", rigid=True)

    with pytest.raises(ValueError, match="Rigid body formulations"):
        BodyFormulation(
            body=body,
            kinematics_type=None,
            material=object(),
        )
