"""Tests for analytical rigid-plane geometry and motion."""

import numpy as np
import pytest

from granular_rves.mechanics.contact.rigid_plane import RigidPlane


@pytest.fixture
def plane():
    return RigidPlane(
        initial_point=np.array([0.0, 0.0, 1.0]),
        normal=np.array([0.0, 0.0, -1.0]),
        final_displacement=np.array([0.0, 0.0, -0.1]),
    )


def test_initial_position(plane):
    np.testing.assert_allclose(plane.current_point, [0.0, 0.0, 1.0])
    assert plane.load_factor == 0.0


@pytest.mark.parametrize(
    ("load_factor", "expected_point"),
    [
        (0.0, [0.0, 0.0, 1.0]),
        (0.25, [0.0, 0.0, 0.975]),
        (0.5, [0.0, 0.0, 0.95]),
        (0.75, [0.0, 0.0, 0.925]),
        (1.0, [0.0, 0.0, 0.9]),
    ],
)
def test_prescribed_motion(plane, load_factor, expected_point):
    plane.update(load_factor)

    np.testing.assert_allclose(plane.current_point, expected_point)
    assert plane.load_factor == load_factor


@pytest.mark.parametrize("load_factor", [-0.1, 1.1, np.nan, np.inf])
def test_invalid_load_factor_is_rejected(plane, load_factor):
    with pytest.raises(ValueError, match="Load factor"):
        plane.update(load_factor)


@pytest.mark.parametrize(
    ("normal", "message"),
    [
        ([0.0, 0.0, -2.0], "unit vector"),
        ([0.0, 0.0, 0.0], "unit vector"),
        ([0.0, 0.0], "three-dimensional"),
        ([0.0, 0.0, np.nan], "finite"),
    ],
)
def test_invalid_normal_is_rejected(normal, message):
    with pytest.raises(ValueError, match=message):
        RigidPlane(
            initial_point=np.array([0.0, 0.0, 1.0]),
            normal=np.array(normal),
            final_displacement=np.array([0.0, 0.0, -0.1]),
        )


def test_input_arrays_are_not_modified():
    initial_point = np.array([0.0, 0.0, 1.0])
    normal = np.array([0.0, 0.0, -1.0])
    displacement = np.array([0.0, 0.0, -0.1])

    plane = RigidPlane(initial_point, normal, displacement)
    plane.update(0.5)

    np.testing.assert_allclose(initial_point, [0.0, 0.0, 1.0])
    np.testing.assert_allclose(normal, [0.0, 0.0, -1.0])
    np.testing.assert_allclose(displacement, [0.0, 0.0, -0.1])


def test_returned_arrays_do_not_modify_plane(plane):
    plane.current_point[:] = 10.0
    plane.normal[:] = 10.0

    np.testing.assert_allclose(plane.current_point, [0.0, 0.0, 1.0])
    np.testing.assert_allclose(plane.normal, [0.0, 0.0, -1.0])
