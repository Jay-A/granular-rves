"""Tests for proportional quasi-static load paths."""

import pytest

from granular_rves.numerical.load_stepping import ProportionalLoadPath


@pytest.fixture
def load_path() -> ProportionalLoadPath:
    return ProportionalLoadPath(
        body="specimen",
        region="top",
        target_value=-0.06,
    )


@pytest.mark.parametrize(
    ("load_factor", "expected"),
    [
        (0.0, 0.0),
        (0.1, -0.006),
        (0.5, -0.03),
        (1.0, -0.06),
    ],
)
def test_proportional_load_values(load_path, load_factor, expected):
    assert load_path.values(load_factor) == pytest.approx(expected)


def test_positive_target_displacement():
    load_path = ProportionalLoadPath("specimen", "top", 0.04)
    assert load_path.values(0.5) == pytest.approx(0.02)


@pytest.mark.parametrize(
    "load_factor",
    [-0.1, 1.1, float("nan"), float("inf"), True],
)
def test_invalid_load_factor_is_rejected(load_factor):
    load_path = ProportionalLoadPath("specimen", "top", -0.06)

    with pytest.raises(ValueError, match="Load factor"):
        load_path.values(load_factor)


@pytest.mark.parametrize(
    "target_value",
    [float("nan"), float("inf"), True, "invalid"],
)
def test_invalid_target_displacement_is_rejected(target_value):
    with pytest.raises(ValueError, match="Target displacement"):
        ProportionalLoadPath("specimen", "top", target_value)


@pytest.mark.parametrize(
    ("body", "region", "message"),
    [
        ("", "top", "body"),
        ("specimen", "", "region"),
    ],
)
def test_empty_target_reference_is_rejected(body, region, message):
    with pytest.raises(ValueError, match=message):
        ProportionalLoadPath(body, region, -0.06)
