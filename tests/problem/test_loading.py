import pytest

from granular_rves.problem.loader import _validate_boundary_references
from granular_rves.problem.definition import LoadingDefinition, RigidBodyConstraintDefinition


def _loading(driver):
    return LoadingDefinition(
        type="displacement",
        component="z",
        value=-0.05,
        driver=driver,
    )


def _validate(bodies, driver):
    _validate_boundary_references(
        bodies=bodies,
        boundary_conditions=(),
        constraints=RigidBodyConstraintDefinition(),
        loading=_loading(driver),
        contact=None,
    )


def test_rigid_driver_does_not_require_contact_pair():
    from granular_rves.problem.definition import BodyDefinition, GeometryDefinition

    rigid_body = BodyDefinition(
        type="rigid",
        geometry=GeometryDefinition(type="box", parameters={}),
    )

    _validate({"displacement_driver": rigid_body}, "displacement_driver")


def test_loading_driver_must_be_declared():
    with pytest.raises(ValueError, match="loading.driver body.*is not declared"):
        _validate({}, "missing_driver")


def test_loading_driver_must_be_rigid():
    from granular_rves.problem.definition import (
        BodyDefinition,
        DiscretizationDefinition,
        GeometryDefinition,
        MaterialDefinition,
    )
    from granular_rves.mechanics.definitions import KinematicsDefinition

    deformable_body = BodyDefinition(
        type="deformable",
        geometry=GeometryDefinition(type="cylinder", parameters={}),
        discretization=DiscretizationDefinition(
            type="finite_element", parameters={"size": 0.1}
        ),
        material=MaterialDefinition(type="neo_hookean", parameters={}),
        kinematics=KinematicsDefinition(type="finite_strain", parameters={}),
    )

    with pytest.raises(ValueError, match="must reference a rigid body"):
        _validate({"specimen": deformable_body}, "specimen")
