"""Tests for declarative geometry construction."""

import pytest

from granular_rves.problem.geometry.definition import GeometryDefinition
from granular_rves.problem.geometry.factory import create_geometry
from granular_rves.problem.geometry.geometry_types import Box, Cylinder


def test_create_box():
    geometry = create_geometry(
        GeometryDefinition(
            type="box",
            parameters={
                "x0": [0, 0, 0],
                "x1": [1, 2, 3],
            },
        )
    )

    assert isinstance(geometry, Box)
    assert geometry.x0 == (0.0, 0.0, 0.0)
    assert geometry.x1 == (1.0, 2.0, 3.0)


def test_create_cylinder():
    geometry = create_geometry(
        GeometryDefinition(
            type="cylinder",
            parameters={
                "x0": [0, 0, 0],
                "x1": [0, 0, 2],
                "radius": 0.5,
            },
        )
    )

    assert isinstance(geometry, Cylinder)
    assert geometry.x0 == (0.0, 0.0, 0.0)
    assert geometry.x1 == (0.0, 0.0, 2.0)
    assert geometry.radius == 0.5


def test_create_geometry_rejects_unknown_type():
    definition = GeometryDefinition(
        type="sphere",
        parameters={"radius": 1.0},
    )

    with pytest.raises(ValueError, match="Unsupported geometry type"):
        create_geometry(definition)


def test_create_geometry_rejects_invalid_definition_type():
    with pytest.raises(TypeError, match="GeometryDefinition"):
        create_geometry({"type": "box", "parameters": {}})
