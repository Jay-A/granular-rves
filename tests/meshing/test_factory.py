import pytest

from granular_rves.meshing.factory import create_mesh_settings
from granular_rves.meshing.generation import MeshSettings
from granular_rves.problem.definition import DiscretizationDefinition


def test_create_mesh_settings() -> None:
    definition = DiscretizationDefinition(
        type="finite_element",
        parameters={"size": 0.25, "order": 2},
    )

    settings = create_mesh_settings(definition)

    assert isinstance(settings, MeshSettings)
    assert settings.characteristic_length == 0.25
    assert settings.order == 2


def test_create_mesh_settings_default_order() -> None:
    definition = DiscretizationDefinition(
        type="finite_element",
        parameters={"size": 0.1},
    )

    settings = create_mesh_settings(definition)

    assert settings.characteristic_length == 0.1
    assert settings.order == 1


def test_create_mesh_settings_rejects_unsupported_type() -> None:
    definition = DiscretizationDefinition(
        type="material_point",
        parameters={"size": 0.1},
    )

    with pytest.raises(ValueError, match="Unsupported discretization type"):
        create_mesh_settings(definition)


def test_create_mesh_settings_requires_size() -> None:
    definition = DiscretizationDefinition(
        type="finite_element",
        parameters={"order": 2},
    )

    with pytest.raises(ValueError, match="requires a 'size' parameter"):
        create_mesh_settings(definition)


def test_create_mesh_settings_rejects_unknown_parameters() -> None:
    definition = DiscretizationDefinition(
        type="finite_element",
        parameters={"size": 0.1, "order": 1, "method": "unknown"},
    )

    with pytest.raises(ValueError, match="Unsupported finite_element parameters"):
        create_mesh_settings(definition)


def test_create_mesh_settings_rejects_wrong_definition_type() -> None:
    with pytest.raises(TypeError, match="DiscretizationDefinition"):
        create_mesh_settings({"type": "finite_element"})  # type: ignore[arg-type]
