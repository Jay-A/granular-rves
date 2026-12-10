"""Tests for proportional quasi-static load paths."""

import pytest

from granular_rves.numerical.load_stepping import ProportionalLoadPath


@pytest.fixture
def load_path() -> ProportionalLoadPath:
    """Create a representative displacement load path."""
    return ProportionalLoadPath(
        boundary="top",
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
def test_proportional_load_values(
    load_path: ProportionalLoadPath,
    load_factor: float,
    expected: float,
) -> None:
    """Scale the target displacement linearly with load factor."""
    assert load_path.values(load_factor) == pytest.approx(
        {"top": expected}
    )


def test_positive_target_displacement() -> None:
    """Support positive prescribed displacements."""
    load_path = ProportionalLoadPath(
        boundary="top",
        target_value=0.04,
    )

    assert load_path.values(0.5) == pytest.approx({"top": 0.02})


@pytest.mark.parametrize("load_factor", [-0.1, 1.1, float("nan"), float("inf"), True])
def test_invalid_load_factor_is_rejected(load_factor: float) -> None:
    """Reject load factors outside the finite unit interval."""
    load_path = ProportionalLoadPath(
        boundary="top",
        target_value=-0.06,
    )

    with pytest.raises(ValueError, match="Load factor"):
        load_path.values(load_factor)


@pytest.mark.parametrize(
    "target_value",
    [float("nan"), float("inf"), True, "invalid"],
)
def test_invalid_target_displacement_is_rejected(target_value: float) -> None:
    """Reject nonnumeric or nonfinite target displacements."""
    with pytest.raises(ValueError, match="Target displacement"):
        ProportionalLoadPath(
            boundary="top",
            target_value=target_value,
        )


def test_empty_boundary_name_is_rejected() -> None:
    """Require a named loading boundary."""
    with pytest.raises(ValueError, match="boundary"):
        ProportionalLoadPath(
            boundary="",
            target_value=-0.06,
        )
