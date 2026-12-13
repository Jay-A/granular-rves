from __future__ import annotations

import pytest
from dolfinx import fem
from mpi4py import MPI

from granular_rves.meshing.generation import MeshSettings, create_mesh
from granular_rves.numerical.boundary.dirichlet import create_dirichlet_bcs
from granular_rves.problem.definition import BoundaryConditionDefinition
from granular_rves.problem.geometry.geometry_types.cylinder import Cylinder


def make_mesh_data():
    """Create a representative cylinder mesh."""
    geometry = Cylinder(
        x0=(0.0, 0.0, 0.0),
        x1=(0.0, 0.0, 1.0),
        radius=1.0,
    )
    return create_mesh(
        geometry=[geometry],
        settings=MeshSettings(characteristic_length=0.5),
        comm=MPI.COMM_SELF,
    )


def make_function_space(mesh_data):
    """Create the vector displacement function space."""
    return fem.functionspace(
        mesh_data.mesh,
        ("Lagrange", 1, (mesh_data.mesh.geometry.dim,)),
    )


def displacement(region: str, component: str = "z", value=None):
    """Create a displacement condition on a body's local region."""
    return BoundaryConditionDefinition(
        body="specimen",
        region=region,
        type="displacement",
        parameters={"component": component, "value": value},
    )


def test_create_fixed_dirichlet_bcs() -> None:
    mesh_data = make_mesh_data()
    function_space = make_function_space(mesh_data)

    bcs = create_dirichlet_bcs(
        mesh_data,
        function_space,
        [displacement("bottom", value=0.0)],
    )

    assert len(bcs) == 1


def test_create_loading_controlled_dirichlet_bc() -> None:
    mesh_data = make_mesh_data()
    function_space = make_function_space(mesh_data)
    value_functions = {}

    bcs = create_dirichlet_bcs(
        mesh_data,
        function_space,
        [displacement("top")],
        values={"top": -0.004},
        value_functions=value_functions,
    )

    assert len(bcs) == 1
    assert "top" in value_functions

    loading_value = value_functions["top"]
    assert loading_value.value == pytest.approx(-0.004)

    loading_value.value = -0.008
    assert loading_value.value == pytest.approx(-0.008)


def test_create_multiple_dirichlet_bcs() -> None:
    mesh_data = make_mesh_data()
    function_space = make_function_space(mesh_data)

    bcs = create_dirichlet_bcs(
        mesh_data,
        function_space,
        [
            displacement("bottom", value=0.0),
            displacement("top"),
        ],
        values={"top": -0.004},
    )

    assert len(bcs) == 2


def test_loading_controlled_region_requires_current_value() -> None:
    mesh_data = make_mesh_data()
    function_space = make_function_space(mesh_data)

    with pytest.raises(ValueError, match="No current value was supplied"):
        create_dirichlet_bcs(
            mesh_data,
            function_space,
            [displacement("top")],
        )


def test_unknown_region_is_rejected() -> None:
    mesh_data = make_mesh_data()
    function_space = make_function_space(mesh_data)

    with pytest.raises(ValueError, match="missing"):
        create_dirichlet_bcs(
            mesh_data,
            function_space,
            [displacement("missing", value=0.0)],
        )


@pytest.mark.parametrize("component", ["x", "y", "z"])
def test_supported_displacement_components(component: str) -> None:
    mesh_data = make_mesh_data()
    function_space = make_function_space(mesh_data)

    bcs = create_dirichlet_bcs(
        mesh_data,
        function_space,
        [displacement("top", component=component, value=0.0)],
    )

    assert len(bcs) == 1


def test_unknown_displacement_component_is_rejected() -> None:
    mesh_data = make_mesh_data()
    function_space = make_function_space(mesh_data)

    with pytest.raises(ValueError, match="Unknown displacement component"):
        create_dirichlet_bcs(
            mesh_data,
            function_space,
            [displacement("top", component="invalid", value=0.0)],
        )


def test_unsupported_boundary_condition_type_is_rejected() -> None:
    mesh_data = make_mesh_data()
    function_space = make_function_space(mesh_data)
    condition = BoundaryConditionDefinition(
        body="specimen",
        region="top",
        type="traction",
        parameters={},
    )

    with pytest.raises(ValueError, match="Unsupported Dirichlet"):
        create_dirichlet_bcs(mesh_data, function_space, [condition])
