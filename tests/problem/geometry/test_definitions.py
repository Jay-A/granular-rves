import pytest

from granular_rves.problem.geometry.definition import (
    GeometryDefinition,
    RegionDefinition,
)


def test_valid_geometry_definition() -> None:
    definition = GeometryDefinition(
        type="cylinder",
        parameters={
            "x0": [0.0, 0.0, 0.0],
            "x1": [0.0, 0.0, 0.01],
            "radius": 0.005,
        },
        regions={
            "top": RegionDefinition(
                type="end_cap",
                parameters={"end": "x1"},
            ),
        },
    )

    assert definition.type == "cylinder"
    assert definition.parameters["radius"] == 0.005
    assert definition.regions["top"].type == "end_cap"


def test_geometry_definition_defaults_to_no_regions() -> None:
    definition = GeometryDefinition(type="cylinder", parameters={})

    assert definition.regions == {}


@pytest.mark.parametrize("geometry_type", ["", "   "])
def test_geometry_definition_rejects_empty_type(geometry_type: str) -> None:
    with pytest.raises(ValueError, match="type must not be empty"):
        GeometryDefinition(type=geometry_type, parameters={})


@pytest.mark.parametrize("geometry_type", [123, None])
def test_geometry_definition_rejects_non_string_type(
    geometry_type: object,
) -> None:
    with pytest.raises(TypeError, match="type must be a string"):
        GeometryDefinition(type=geometry_type, parameters={})


@pytest.mark.parametrize("parameters", [None, [], "parameters", 1])
def test_geometry_definition_rejects_non_mapping_parameters(
    parameters: object,
) -> None:
    with pytest.raises(TypeError, match="parameters must be a mapping"):
        GeometryDefinition(type="cylinder", parameters=parameters)


@pytest.mark.parametrize("regions", [None, [], "regions", 1])
def test_geometry_definition_rejects_non_mapping_regions(
    regions: object,
) -> None:
    with pytest.raises(TypeError, match="regions must be a mapping"):
        GeometryDefinition(type="cylinder", parameters={}, regions=regions)


@pytest.mark.parametrize("name", ["", "   "])
def test_geometry_definition_rejects_empty_region_name(name: str) -> None:
    region = RegionDefinition(type="end_cap", parameters={})

    with pytest.raises(ValueError, match="region names must not be empty"):
        GeometryDefinition(
            type="cylinder",
            parameters={},
            regions={name: region},
        )


def test_geometry_definition_rejects_non_string_region_name() -> None:
    region = RegionDefinition(type="end_cap", parameters={})

    with pytest.raises(TypeError, match="region names must be strings"):
        GeometryDefinition(
            type="cylinder",
            parameters={},
            regions={123: region},
        )


def test_geometry_definition_rejects_invalid_region_value() -> None:
    with pytest.raises(TypeError, match="region values must be RegionDefinition"):
        GeometryDefinition(
            type="cylinder",
            parameters={},
            regions={"top": {}},
        )


@pytest.mark.parametrize("region_type", ["", "   "])
def test_region_definition_rejects_empty_type(region_type: str) -> None:
    with pytest.raises(ValueError, match="type must not be empty"):
        RegionDefinition(type=region_type, parameters={})


@pytest.mark.parametrize("region_type", [123, None])
def test_region_definition_rejects_non_string_type(
    region_type: object,
) -> None:
    with pytest.raises(TypeError, match="type must be a string"):
        RegionDefinition(type=region_type, parameters={})


@pytest.mark.parametrize("parameters", [None, [], "parameters", 1])
def test_region_definition_rejects_non_mapping_parameters(
    parameters: object,
) -> None:
    with pytest.raises(TypeError, match="parameters must be a mapping"):
        RegionDefinition(type="end_cap", parameters=parameters)


def test_geometry_definition_is_frozen() -> None:
    definition = GeometryDefinition(type="cylinder", parameters={})

    with pytest.raises(AttributeError):
        definition.type = "sphere"


def test_region_definition_is_frozen() -> None:
    definition = RegionDefinition(type="end_cap", parameters={})

    with pytest.raises(AttributeError):
        definition.type = "cylindrical_surface"
