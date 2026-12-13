"""Tests for loading simulation problem definitions from YAML files."""

from pathlib import Path

import pytest
import yaml

from granular_rves.mechanics.rigid_body import RigidBodyConstraintMode
from granular_rves.mechanics.definitions import (
    BalanceDefinition,
    KinematicsDefinition,
    MechanicsDefinition,
    MaterialDefinition,
)
from granular_rves.problem.loader import load_problem


def _write_problem(path: Path) -> None:
    """Write a minimal valid problem definition to a YAML file."""
    data = {
        "name": "example",
        "analysis": {
            "type": "steady",
        },
        "bodies": {
            "specimen": {
                "type": "deformable",
                "geometry": {
                    "type": "cylinder",
                    "parameters": {
                        "x0": [0.0, 0.0, 0.0],
                        "x1": [0.0, 0.0, 1.0],
                        "radius": 1.0,
                    },
                },
                "discretization": {
                    "type": "finite_element",
                    "parameters": {
                        "size": 0.25,
                        "order": 1,
                    },
                },
                "material": {
                    "type": "linear_elastic",
                    "parameters": {
                        "youngs_modulus": 1.0e6,
                        "poisson_ratio": 0.3,
                    },
                },
            },
        },
        "mechanics": {
            "kinematics": {
                "small_strain": {},
            },
            "balance": {
                "momentum": {},
            },
        },
        "boundary_conditions": [
            {
                "body": "specimen",
                "region": "bottom",
                "type": "displacement",
                "parameters": {
                    "component": "z",
                    "value": 0.0,
                },
            },
            {
                "body": "specimen",
                "region": "top",
                "type": "displacement",
                "parameters": {
                    "component": "z",
                    "value": None,
                },
            },
        ],
        "constraints": {
            "reference_body": "specimen",
            "reference_region": "bottom",
        },
        "loading": {
            "type": "displacement",
            "body": "specimen",
            "region": "top",
            "component": "z",
            "value": -0.01,
        },
        "output": {
            "directory": "output/example",
            "paraview": {
                "enabled": True,
                "fields": ["displacement"],
            },
            "reaction_history": True,
            "reactions": [
                {
                    "name": "top_force",
                    "participant": "specimen.top",
                    "component": "z",
                },
                {
                    "name": "bottom_force",
                    "participant": "specimen.bottom",
                    "component": "z",
                },
            ],
        },
    }

    path.write_text(
        yaml.safe_dump(data, sort_keys=False),
        encoding="utf-8",
    )


def test_load_problem(tmp_path: Path) -> None:
    """Load a valid YAML problem definition."""
    path = tmp_path / "problem.yaml"
    _write_problem(path)

    problem = load_problem(path)

    assert problem.name == "example"
    assert problem.analysis == "steady"

    specimen = problem.bodies["specimen"]
    assert specimen.type == "deformable"
    assert specimen.geometry.type == "cylinder"
    assert specimen.geometry.parameters == {
        "x0": [0.0, 0.0, 0.0],
        "x1": [0.0, 0.0, 1.0],
        "radius": 1.0,
    }
    assert specimen.discretization.type == "finite_element"
    assert specimen.discretization.parameters == {"size": 0.25, "order": 1}
    assert specimen.material.type == "linear_elastic"
    assert specimen.material.parameters == {
        "youngs_modulus": 1.0e6,
        "poisson_ratio": 0.3,
    }

    assert isinstance(problem.mechanics, MechanicsDefinition)

    assert isinstance(
        problem.mechanics.kinematics,
        KinematicsDefinition,
    )
    assert problem.mechanics.kinematics.type == "small_strain"
    assert problem.mechanics.kinematics.parameters == {}

    assert isinstance(
        problem.mechanics.balance,
        BalanceDefinition,
    )
    assert problem.mechanics.balance.type == "momentum"
    assert problem.mechanics.balance.parameters == {}

    assert len(problem.boundary_conditions) == 2
    bottom_bc, top_bc = problem.boundary_conditions
    assert (bottom_bc.body, bottom_bc.region, bottom_bc.type) == (
        "specimen", "bottom", "displacement"
    )
    assert bottom_bc.parameters == {"component": "z", "value": 0.0}
    assert (top_bc.body, top_bc.region, top_bc.type) == (
        "specimen", "top", "displacement"
    )
    assert top_bc.parameters == {"component": "z", "value": None}

    assert problem.constraints.reference_body == "specimen"
    assert problem.constraints.reference_region == "bottom"
    assert (
        problem.constraints.translation_x
        is RigidBodyConstraintMode.UNCONSTRAINED
    )
    assert (
        problem.constraints.translation_y
        is RigidBodyConstraintMode.UNCONSTRAINED
    )
    assert (
        problem.constraints.translation_z
        is RigidBodyConstraintMode.UNCONSTRAINED
    )
    assert (
        problem.constraints.rotation_x
        is RigidBodyConstraintMode.UNCONSTRAINED
    )
    assert (
        problem.constraints.rotation_y
        is RigidBodyConstraintMode.UNCONSTRAINED
    )
    assert (
        problem.constraints.rotation_z
        is RigidBodyConstraintMode.UNCONSTRAINED
    )

    assert problem.loading.type == "displacement"
    assert problem.loading.body == "specimen"
    assert problem.loading.region == "top"
    assert problem.loading.component == "z"
    assert problem.loading.value == -0.01

    assert problem.output.directory == "output/example"
    assert problem.output.paraview.enabled is True
    assert problem.output.paraview.fields == ("displacement",)
    assert problem.output.reaction_history is True
    assert len(problem.output.reactions) == 2

    assert problem.output.reactions[0].name == "top_force"
    assert problem.output.reactions[0].participant == "specimen.top"
    assert problem.output.reactions[0].component == "z"

    assert problem.output.reactions[1].name == "bottom_force"
    assert problem.output.reactions[1].participant == "specimen.bottom"
    assert problem.output.reactions[1].component == "z"


def test_load_problem_accepts_string_path(tmp_path: Path) -> None:
    """Load a problem definition when the path is supplied as a string."""
    path = tmp_path / "problem.yaml"
    _write_problem(path)

    problem = load_problem(str(path))

    assert problem.name == "example"


def test_load_problem_missing_section(tmp_path: Path) -> None:
    """Reject a YAML problem definition with a missing required section."""
    path = tmp_path / "problem.yaml"
    _write_problem(path)

    data = yaml.safe_load(
        path.read_text(encoding="utf-8"),
    )
    del data["mechanics"]

    path.write_text(
        yaml.safe_dump(data, sort_keys=False),
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="Missing required problem section: 'mechanics'",
    ):
        load_problem(path)


def test_load_problem_rejects_non_mapping(tmp_path: Path) -> None:
    """Reject a YAML document whose root is not a mapping."""
    path = tmp_path / "problem.yaml"

    path.write_text(
        "- invalid\n- problem\n",
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="Problem definition must be a YAML mapping",
    ):
        load_problem(path)


def test_load_problem_rigid_body_constraints(
    tmp_path: Path,
) -> None:
    """Load explicitly configured rigid-body constraint modes."""
    path = tmp_path / "problem.yaml"
    _write_problem(path)

    data = yaml.safe_load(
        path.read_text(encoding="utf-8"),
    )

    data["constraints"] = {
        "reference_body": "specimen",
        "reference_region": "bottom",
        "rigid_body": {
            "translation": {
                "x": "mean_zero",
                "y": "mean_zero",
                "z": "unconstrained",
            },
            "rotation": {
                "x": "unconstrained",
                "y": "unconstrained",
                "z": "unconstrained",
            },
        },
    }

    path.write_text(
        yaml.safe_dump(data, sort_keys=False),
        encoding="utf-8",
    )

    problem = load_problem(path)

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
        problem.constraints.translation_z
        is RigidBodyConstraintMode.UNCONSTRAINED
    )

    assert (
        problem.constraints.rotation_x
        is RigidBodyConstraintMode.UNCONSTRAINED
    )
    assert (
        problem.constraints.rotation_y
        is RigidBodyConstraintMode.UNCONSTRAINED
    )
    assert (
        problem.constraints.rotation_z
        is RigidBodyConstraintMode.UNCONSTRAINED
    )


def test_load_problem_rejects_invalid_rigid_body_constraint(
    tmp_path: Path,
) -> None:
    """Reject an unsupported rigid-body constraint mode."""
    path = tmp_path / "problem.yaml"
    _write_problem(path)

    data = yaml.safe_load(
        path.read_text(encoding="utf-8"),
    )

    data["constraints"] = {
        "reference_body": "specimen",
        "reference_region": "bottom",
        "rigid_body": {
            "translation": {
                "x": "zero",
            },
        },
    }

    path.write_text(
        yaml.safe_dump(data, sort_keys=False),
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="Unsupported rigid-body constraint mode",
    ):
        load_problem(path)


def test_load_problem_rejects_undeclared_dirichlet_boundary(
    tmp_path: Path,
) -> None:
    """Reject a Dirichlet condition for an unknown problem boundary."""
    path = tmp_path / "problem.yaml"
    _write_problem(path)

    data = yaml.safe_load(
        path.read_text(encoding="utf-8"),
    )

    data["boundary_conditions"][0]["region"] = "unknown"

    path.write_text(
        yaml.safe_dump(data, sort_keys=False),
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="boundary_conditions.*region 'unknown' is not declared",
    ):
        load_problem(path)


def test_load_problem_preserves_boundary_registry(
    tmp_path: Path,
) -> None:
    """Keep geometry regions separate from boundary-condition records."""
    path = tmp_path / "problem.yaml"
    _write_problem(path)

    problem = load_problem(path)

    specimen = problem.bodies["specimen"]
    assert specimen.geometry.regions == {}
    assert len(problem.boundary_conditions) == 2
    assert all(bc.body == "specimen" for bc in problem.boundary_conditions)


def test_load_problem_rejects_undeclared_reference_boundary(
    tmp_path: Path,
) -> None:
    """Reject a rigid-body reference boundary that is not registered."""
    path = tmp_path / "problem.yaml"
    _write_problem(path)

    data = yaml.safe_load(
        path.read_text(encoding="utf-8"),
    )

    data["constraints"]["reference_body"] = "unknown"

    path.write_text(
        yaml.safe_dump(data, sort_keys=False),
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="constraints body",
    ):
        load_problem(path)


def test_load_problem_rejects_undeclared_loading_boundary(
    tmp_path: Path,
) -> None:
    """Reject a loading boundary that is not registered."""
    path = tmp_path / "problem.yaml"
    _write_problem(path)

    data = yaml.safe_load(
        path.read_text(encoding="utf-8"),
    )

    data["loading"]["region"] = "unknown"

    path.write_text(
        yaml.safe_dump(data, sort_keys=False),
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="loading region 'unknown' is not declared",
    ):
        load_problem(path)


def test_load_problem_geometry_has_no_custom_regions(tmp_path: Path) -> None:
    """Default geometry facets do not need YAML region declarations."""
    path = tmp_path / "problem.yaml"
    _write_problem(path)

    problem = load_problem(path)

    geometry = problem.bodies["specimen"].geometry
    assert geometry.type == "cylinder"
    assert geometry.regions == {}


def test_load_problem_contact_pairs(tmp_path: Path) -> None:
    """Load frictionless and rough contact pairs."""
    path = tmp_path / "problem.yaml"
    _write_problem(path)

    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    data["contact"] = {
        "pairs": [
            {
                "participants": ["cylinder", "boundary"],
                "law": {
                    "type": "frictionless",
                    "penalty_stiffness": 1.0,
                },
            },
            {
                "participants": ["cylinder", "bottom_platen"],
                "law": {
                    "type": "rough",
                    "penalty_stiffness": 1.0,
                    "tangential_penalty_stiffness": 2.0,
                },
            },
        ],
    }
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")

    problem = load_problem(path)

    assert problem.contact is not None
    assert len(problem.contact.pairs) == 2
    assert problem.contact.pairs[0].participants == (
        "cylinder",
        "boundary",
    )
    assert problem.contact.pairs[0].law == {
        "type": "frictionless",
        "penalty_stiffness": 1.0,
    }
    assert problem.contact.pairs[1].participants == (
        "cylinder",
        "bottom_platen",
    )
    assert problem.contact.pairs[1].law == {
        "type": "rough",
        "penalty_stiffness": 1.0,
        "tangential_penalty_stiffness": 2.0,
    }


def test_load_problem_without_contact(tmp_path: Path) -> None:
    """Allow problem definitions without a contact section."""
    path = tmp_path / "problem.yaml"
    _write_problem(path)

    problem = load_problem(path)

    assert problem.contact is None


@pytest.mark.parametrize(
    ("contact", "message"),
    [
        ([], "contact must be a YAML mapping"),
        ({}, "Missing required contact field: 'pairs'"),
        ({"pairs": {}}, "contact.pairs must be a YAML list"),
        (
            {"pairs": [{"participants": ["cylinder"], "law": {"type": "rough"}}]},
            "must contain exactly two names",
        ),
        (
            {
                "pairs": [
                    {
                        "participants": ["cylinder", "cylinder"],
                        "law": {"type": "rough"},
                    }
                ]
            },
            "two distinct entities",
        ),
        (
            {
                "pairs": [
                    {
                        "participants": ["cylinder", "boundary"],
                        "law": {"type": "cohesive"},
                    }
                ]
            },
            "Unsupported contact law",
        ),
    ],
)
def test_load_problem_rejects_invalid_contact(
    tmp_path: Path,
    contact: object,
    message: str,
) -> None:
    """Reject malformed contact definitions and unsupported laws."""
    path = tmp_path / "problem.yaml"
    _write_problem(path)

    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    data["contact"] = contact
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        load_problem(path)


def test_load_problem_accepts_driver_loading(tmp_path: Path) -> None:
    """Accept driver loading when the driver belongs to a contact pair."""
    path = tmp_path / "problem.yaml"
    _write_problem(path)

    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    data["loading"] = {
        "type": "displacement",
        "driver": "driver",
        "component": "z",
        "value": -0.1,
    }
    data["contact"] = {
        "pairs": [
            {
                "participants": ["cylinder.top", "driver"],
                "law": {
                    "type": "frictionless",
                    "penalty_stiffness": 1.0,
                },
            },
        ],
    }
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")

    problem = load_problem(path)

    assert problem.loading is not None
    assert problem.loading.body is None
    assert problem.loading.region is None
    assert problem.loading.driver == "driver"
    assert problem.loading.component == "z"
    assert problem.loading.value == -0.1


def test_load_problem_rejects_undeclared_loading_driver(
    tmp_path: Path,
) -> None:
    """Reject driver loading when the driver is absent from contact pairs."""
    path = tmp_path / "problem.yaml"
    _write_problem(path)

    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    data["loading"] = {
        "type": "displacement",
        "driver": "driver",
        "component": "z",
        "value": -0.1,
    }
    data["contact"] = {
        "pairs": [
            {
                "participants": ["cylinder.top", "other_driver"],
                "law": {
                    "type": "frictionless",
                    "penalty_stiffness": 1.0,
                },
            },
        ],
    }
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")

    with pytest.raises(ValueError, match="loading.driver"):
        load_problem(path)
