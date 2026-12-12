import pytest

from granular_rves.problem.geometry.geometry_types.box import Box


def test_valid_box() -> None:
    box = Box(
        x0=[0.0, 0.0, 0.0],
        x1=[2.0, 3.0, 4.0],
    )

    assert box.x0 == (0.0, 0.0, 0.0)
    assert box.x1 == (2.0, 3.0, 4.0)


@pytest.mark.parametrize(
    "point_name, point",
    [
        ("x0", [0.0, 0.0]),
        ("x0", [0.0, 0.0, 0.0, 0.0]),
        ("x1", [1.0, 1.0]),
        ("x1", [1.0, 1.0, 1.0, 1.0]),
    ],
)
def test_box_rejects_invalid_coordinate_count(
    point_name: str,
    point: list[float],
) -> None:
    x0 = [0.0, 0.0, 0.0]
    x1 = [1.0, 1.0, 1.0]

    if point_name == "x0":
        x0 = point
    else:
        x1 = point

    with pytest.raises(
        ValueError,
        match=f"{point_name} must contain exactly three coordinates",
    ):
        Box(x0=x0, x1=x1)


@pytest.mark.parametrize("point_name", ["x0", "x1"])
@pytest.mark.parametrize("invalid_value", [float("inf"), float("-inf"), float("nan")])
def test_box_rejects_non_finite_coordinates(
    point_name: str,
    invalid_value: float,
) -> None:
    x0 = [0.0, 0.0, 0.0]
    x1 = [1.0, 1.0, 1.0]

    if point_name == "x0":
        x0[1] = invalid_value
    else:
        x1[1] = invalid_value

    with pytest.raises(
        ValueError,
        match=f"{point_name} must contain only finite coordinates",
    ):
        Box(x0=x0, x1=x1)


@pytest.mark.parametrize(
    "x1",
    [
        (0.0, 1.0, 1.0),
        (1.0, 0.0, 1.0),
        (1.0, 1.0, 0.0),
        (-1.0, 1.0, 1.0),
    ],
)
def test_box_rejects_non_positive_dimensions(
    x1: tuple[float, float, float],
) -> None:
    with pytest.raises(
        ValueError,
        match="Each coordinate of x1 must be greater",
    ):
        Box(x0=(0.0, 0.0, 0.0), x1=x1)


def test_box_is_frozen() -> None:
    box = Box(
        x0=(0.0, 0.0, 0.0),
        x1=(1.0, 1.0, 1.0),
    )

    with pytest.raises(AttributeError):
        box.x1 = (2.0, 2.0, 2.0)
