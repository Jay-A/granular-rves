"""Tests for fixed-increment quasi-static load stepping."""

import pytest

from granular_rves.numerical.load_stepping import LoadStepper, ProportionalLoadPath


class FakeLoadingValue:
    """Represent a mutable prescribed boundary value."""

    def __init__(self) -> None:
        self.value = 0.0


class FakeSolver:
    """Record load values and return an updated state."""

    def __init__(self, loading_value: FakeLoadingValue) -> None:
        self.loading_value = loading_value
        self.load_values = []
        self.reaction_history = []

    def solve(self, state: int) -> int:
        self.load_values.append(self.loading_value.value)
        self.reaction_history = [
            {
                "name": "top_reaction",
                "step": 0,
                "time": 0.0,
                "reaction": 0.0,
            },
            {
                "name": "top_reaction",
                "step": 1,
                "time": 1.0,
                "reaction": self.loading_value.value,
            },
        ]
        return state + 1


@pytest.fixture
def load_path() -> ProportionalLoadPath:
    """Create a representative displacement load path."""
    return ProportionalLoadPath(boundary="top", target_value=-0.06)


def test_load_stepper_advances_to_full_load(
    load_path: ProportionalLoadPath,
) -> None:
    """Solve at zero load and then at each fixed load increment."""
    loading_value = FakeLoadingValue()
    solver = FakeSolver(loading_value)
    stepper = LoadStepper(
        solver=solver,
        load_path=load_path,
        loading_value=loading_value,
        increment=0.25,
    )

    final_state = stepper.solve(0)

    assert final_state == 5
    assert solver.load_values == pytest.approx(
        [0.0, -0.015, -0.03, -0.045, -0.06]
    )
    assert stepper.load_factor == 1.0


def test_load_stepper_handles_final_partial_increment(
    load_path: ProportionalLoadPath,
) -> None:
    """End exactly at full load when the increment does not divide one."""
    loading_value = FakeLoadingValue()
    solver = FakeSolver(loading_value)
    stepper = LoadStepper(
        solver=solver,
        load_path=load_path,
        loading_value=loading_value,
        increment=0.3,
    )

    final_state = stepper.solve(0)

    assert final_state == 5
    assert stepper.load_factor == 1.0
    assert solver.load_values == pytest.approx(
        [0.0, -0.018, -0.036, -0.054, -0.06]
    )


@pytest.mark.parametrize(
    "increment",
    [0.0, -0.1, 1.1, float("nan"), float("inf"), True],
)
def test_load_stepper_rejects_invalid_increment(
    load_path: ProportionalLoadPath,
    increment: float,
) -> None:
    """Reject increments outside the finite interval (0, 1]."""
    with pytest.raises(ValueError, match="Load increment"):
        LoadStepper(
            solver=FakeSolver(FakeLoadingValue()),
            load_path=load_path,
            loading_value=FakeLoadingValue(),
            increment=increment,
        )


def test_load_stepper_aggregates_converged_reactions(
    load_path: ProportionalLoadPath,
) -> None:
    """Retain one converged reaction sample for every load step."""
    loading_value = FakeLoadingValue()
    solver = FakeSolver(loading_value)
    stepper = LoadStepper(
        solver=solver,
        load_path=load_path,
        loading_value=loading_value,
        increment=0.5,
    )

    stepper.solve(0)

    history = stepper.reaction_history
    assert len(history) == 3
    assert [entry["step"] for entry in history] == [0, 1, 2]
    assert [entry["load_factor"] for entry in history] == pytest.approx(
        [0.0, 0.5, 1.0]
    )
    assert [entry["reaction"] for entry in history] == pytest.approx(
        [0.0, -0.03, -0.06]
    )
    assert all(entry["time"] == 1.0 for entry in history)
    assert solver.reaction_history == history


def test_load_stepper_publishes_intermediate_states_only(
    load_path: ProportionalLoadPath,
) -> None:
    """Publish converged intermediate states but not the final state."""
    loading_value = FakeLoadingValue()
    solver = FakeSolver(loading_value)
    published_states = []

    stepper = LoadStepper(
        solver=solver,
        load_path=load_path,
        loading_value=loading_value,
        increment=0.3,
        on_converged=lambda state, factor: published_states.append(
            (state, factor)
        ),
    )

    final_state = stepper.solve(0)

    assert final_state == 5
    assert [state for state, _ in published_states] == [2, 3, 4]
    assert [factor for _, factor in published_states] == pytest.approx(
        [0.3, 0.6, 0.9]
    )
    assert stepper.load_factor == 1.0


def test_load_stepper_updates_rigid_planes_before_equilibrium(
    load_path: ProportionalLoadPath,
) -> None:
    """Update rigid-plane positions before every equilibrium solve."""
    import numpy as np

    from granular_rves.mechanics.contact import RigidPlane

    plane = RigidPlane(
        initial_point=np.array([0.0, 0.0, 1.0]),
        normal=np.array([0.0, 0.0, -1.0]),
        final_displacement=np.array([0.0, 0.0, -0.1]),
    )

    class PlaneRecordingSolver(FakeSolver):
        def __init__(self, loading_value):
            super().__init__(loading_value)
            self.plane_positions = []

        def solve(self, state):
            self.plane_positions.append(plane.current_point)
            return super().solve(state)

    loading_value = FakeLoadingValue()
    solver = PlaneRecordingSolver(loading_value)

    stepper = LoadStepper(
        solver=solver,
        load_path=load_path,
        loading_value=loading_value,
        increment=0.5,
        rigid_planes=(plane,),
    )

    stepper.solve(0)

    expected_positions = [
        [0.0, 0.0, 1.0],
        [0.0, 0.0, 0.95],
        [0.0, 0.0, 0.9],
    ]
    np.testing.assert_allclose(solver.plane_positions, expected_positions)


def test_load_stepper_advances_rigid_plane_without_boundary_loading() -> None:
    """Advance a rigid plane when no Dirichlet load path is present."""
    import numpy as np

    from granular_rves.mechanics.contact import RigidPlane

    plane = RigidPlane(
        initial_point=np.array([0.0, 0.0, 1.0]),
        normal=np.array([0.0, 0.0, -1.0]),
        final_displacement=np.array([0.0, 0.0, -0.1]),
    )

    class PlaneRecordingSolver:
        def __init__(self):
            self.plane_positions = []
            self.reaction_history = []

        def solve(self, state):
            self.plane_positions.append(plane.current_point)
            return state + 1

    solver = PlaneRecordingSolver()
    stepper = LoadStepper(
        solver=solver,
        load_path=None,
        loading_value=None,
        increment=0.5,
        rigid_planes=(plane,),
    )

    final_state = stepper.solve(0)

    assert final_state == 3
    np.testing.assert_allclose(
        solver.plane_positions,
        [
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 0.95],
            [0.0, 0.0, 0.9],
        ],
    )
