"""Tests for declarative simulation problem definitions."""

from __future__ import annotations

import pytest

from granular_rves.mechanics.definitions import (
    BalanceDefinition,
    KinematicsDefinition,
    MechanicsDefinition,
    MaterialDefinition,
)
from granular_rves.mechanics.rigid_body import RigidBodyConstraintMode
from granular_rves.problem.definition import (
    BodyDefinition,
    BoundaryConditionDefinition,
    DiscretizationDefinition,
    GeometryDefinition,
    LoadingDefinition,
    OutputDefinition,
    ParaViewOutputDefinition,
    ProblemDefinition,
    RigidBodyConstraintDefinition,
)


def make_geometry() -> GeometryDefinition:
    """Construct a representative cylinder geometry."""
    return GeometryDefinition(
        type="cylinder",
        parameters={
            "x0": [0.0, 0.0, 0.0],
            "x1": [0.0, 0.0, 1.0],
            "radius": 1.0,
        },
    )


def make_deformable_body() -> BodyDefinition:
    """Construct a representative finite-element solid body."""
    return BodyDefinition(
        type="deformable",
        geometry=make_geometry(),
        discretization=DiscretizationDefinition(
            type="finite_element",
            parameters={
                "element": {"shape": "tetrahedron", "order": 1},
                "meshing": {
                    "backend": "gmsh",
                    "parameters": {"size": 0.25},
                },
            },
        ),
        material=MaterialDefinition(
            type="linear_elastic",
            parameters={
                "youngs_modulus": 1.0e6,
                "poisson_ratio": 0.3,
            },
        ),
    )


def make_boundary_conditions() -> tuple[BoundaryConditionDefinition, ...]:
    """Construct independent conditions on named body regions."""
    return (
        BoundaryConditionDefinition(
            body="specimen",
            region="bottom",
            type="displacement",
            parameters={"component": "z", "value": 0.0},
        ),
        BoundaryConditionDefinition(
            body="specimen",
            region="top",
            type="displacement",
            parameters={"component": "z", "value": None},
        ),
    )


def make_mechanics() -> MechanicsDefinition:
    """Construct representative problem-level mechanics definitions."""
    return MechanicsDefinition(
        kinematics=KinematicsDefinition(
            type="small_strain",
            parameters={},
        ),
        balance=BalanceDefinition(
            type="momentum",
            parameters={},
        ),
    )


def make_problem() -> ProblemDefinition:
    """Construct a representative steady cylinder problem."""
    return ProblemDefinition(
        name="cylinder_compression",
        analysis="steady",
        bodies={"specimen": make_deformable_body()},
        mechanics=make_mechanics(),
        boundary_conditions=make_boundary_conditions(),
        constraints=RigidBodyConstraintDefinition(
            reference_body="specimen",
            reference_region="bottom",
            translation_x=RigidBodyConstraintMode.MEAN_ZERO,
            translation_y=RigidBodyConstraintMode.MEAN_ZERO,
            rotation_z=RigidBodyConstraintMode.MEAN_ZERO,
        ),
        loading=LoadingDefinition(
            type="displacement",
            body="specimen",
            region="top",
            component="z",
            value=-0.01,
        ),
        output=OutputDefinition(
            directory="output/cylinder_compression",
            paraview=ParaViewOutputDefinition(
                enabled=True,
                fields=("displacement",),
            ),
        ),
    )


def test_boundary_condition_definition() -> None:
    """Represent a condition as a body-region reference."""
    condition = make_boundary_conditions()[0]

    assert condition.body == "specimen"
    assert condition.region == "bottom"
    assert condition.type == "displacement"
    assert condition.parameters == {"component": "z", "value": 0.0}


def test_body_definition() -> None:
    """Keep geometry, discretization, and material on the deformable body."""
    body = make_deformable_body()

    assert body.type == "deformable"
    assert body.geometry.type == "cylinder"
    assert body.geometry.parameters["radius"] == 1.0
    assert body.geometry.regions == {}
    assert body.discretization is not None
    assert body.discretization.type == "finite_element"
    assert body.discretization.parameters["meshing"]["backend"] == "gmsh"
    assert body.material is not None
    assert body.material.type == "linear_elastic"
    assert body.material.parameters == {
        "youngs_modulus": 1.0e6,
        "poisson_ratio": 0.3,
    }


def test_rigid_body_definition() -> None:
    """Allow analytic rigid bodies without discretization or material."""
    body = BodyDefinition(
        type="rigid",
        geometry=GeometryDefinition(
            type="plane",
            parameters={
                "point": [0.0, 0.0, 1.0],
                "normal": [0.0, 0.0, 1.0],
            },
        ),
    )

    assert body.type == "rigid"
    assert body.geometry.type == "plane"
    assert body.discretization is None
    assert body.material is None


def test_deformable_body_requires_discretization() -> None:
    """A deformable body must declare its numerical representation."""
    with pytest.raises(ValueError, match="requires a discretization"):
        BodyDefinition(
            type="deformable",
            geometry=make_geometry(),
            material=MaterialDefinition(type="linear_elastic", parameters={}),
        )


def test_deformable_body_requires_material() -> None:
    """A deformable body must declare a constitutive material."""
    with pytest.raises(ValueError, match="requires a material"):
        BodyDefinition(
            type="deformable",
            geometry=make_geometry(),
            discretization=DiscretizationDefinition(
                type="finite_element",
                parameters={},
            ),
        )


def test_rigid_body_rejects_material() -> None:
    """Rigid bodies do not declare deformable constitutive materials."""
    with pytest.raises(ValueError, match="cannot define a material"):
        BodyDefinition(
            type="rigid",
            geometry=make_geometry(),
            material=MaterialDefinition(type="linear_elastic", parameters={}),
        )


def test_problem_definition() -> None:
    """Compose the expected simulation problem components."""
    problem = make_problem()
    specimen = problem.bodies["specimen"]

    assert problem.name == "cylinder_compression"
    assert problem.analysis == "steady"
    assert set(problem.bodies) == {"specimen"}
    assert specimen.geometry.type == "cylinder"
    assert specimen.geometry.parameters == {
        "x0": [0.0, 0.0, 0.0],
        "x1": [0.0, 0.0, 1.0],
        "radius": 1.0,
    }
    assert specimen.discretization is not None
    assert specimen.discretization.parameters["element"]["order"] == 1
    assert specimen.material is not None
    assert specimen.material.type == "linear_elastic"

    assert isinstance(problem.mechanics, MechanicsDefinition)
    assert problem.mechanics.kinematics.type == "small_strain"
    assert problem.mechanics.kinematics.parameters == {}
    assert problem.mechanics.balance.type == "momentum"
    assert problem.mechanics.balance.parameters == {}

    assert len(problem.boundary_conditions) == 2
    bottom, top = problem.boundary_conditions
    assert bottom.body == "specimen"
    assert bottom.region == "bottom"
    assert bottom.type == "displacement"
    assert bottom.parameters == {"component": "z", "value": 0.0}
    assert top.body == "specimen"
    assert top.region == "top"
    assert top.type == "displacement"
    assert top.parameters == {"component": "z", "value": None}

    assert problem.constraints.reference_body == "specimen"
    assert problem.constraints.reference_region == "bottom"
    assert (
        problem.constraints.translation_x
        is RigidBodyConstraintMode.MEAN_ZERO
    )
    assert (
        problem.constraints.translation_y
        is RigidBodyConstraintMode.MEAN_ZERO
    )
    assert (
        problem.constraints.rotation_z
        is RigidBodyConstraintMode.MEAN_ZERO
    )

    assert problem.loading is not None
    assert problem.loading.type == "displacement"
    assert problem.loading.body == "specimen"
    assert problem.loading.region == "top"
    assert problem.loading.component == "z"
    assert problem.loading.value == -0.01

    assert problem.output is not None
    assert problem.output.directory == "output/cylinder_compression"


def test_definitions_are_immutable() -> None:
    """Problem definitions cannot be modified after construction."""
    problem = make_problem()

    with pytest.raises(AttributeError):
        problem.name = "modified"


def test_geometry_definition_is_preserved() -> None:
    """A body's geometry definition is preserved by the problem."""
    geometry = make_geometry()
    body = BodyDefinition(
        type="deformable",
        geometry=geometry,
        discretization=DiscretizationDefinition(
            type="finite_element",
            parameters={},
        ),
        material=MaterialDefinition(type="linear_elastic", parameters={}),
    )
    problem = ProblemDefinition(
        name="test",
        analysis="steady",
        bodies={"specimen": body},
        mechanics=make_mechanics(),
        boundary_conditions=make_boundary_conditions(),
    )

    assert problem.bodies["specimen"].geometry is geometry


def test_problem_rejects_empty_body_names() -> None:
    """Body mapping keys must be non-empty names."""
    with pytest.raises(ValueError, match="non-empty strings"):
        ProblemDefinition(
            name="test",
            analysis="steady",
            bodies={"": make_deformable_body()},
            mechanics=make_mechanics(),
            boundary_conditions=make_boundary_conditions(),
        )


def test_rigid_body_constraint_definition_defaults() -> None:
    """Rigid-body constraints default to unconstrained."""
    constraints = RigidBodyConstraintDefinition()

    assert constraints.reference_body is None
    assert constraints.reference_region is None
    assert (
        constraints.translation_x
        is RigidBodyConstraintMode.UNCONSTRAINED
    )
    assert (
        constraints.translation_y
        is RigidBodyConstraintMode.UNCONSTRAINED
    )
    assert (
        constraints.translation_z
        is RigidBodyConstraintMode.UNCONSTRAINED
    )
    assert (
        constraints.rotation_x
        is RigidBodyConstraintMode.UNCONSTRAINED
    )
    assert (
        constraints.rotation_y
        is RigidBodyConstraintMode.UNCONSTRAINED
    )
    assert (
        constraints.rotation_z
        is RigidBodyConstraintMode.UNCONSTRAINED
    )
