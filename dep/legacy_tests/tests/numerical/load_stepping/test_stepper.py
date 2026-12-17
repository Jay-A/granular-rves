"""Tests for fixed-increment quasi-static load stepping."""

import pytest

from granular_rves.numerical.load_stepping import LoadStepper


class FakeSolver:
    """Record load factors and return an updated state."""

    def __init__(self):
        self.load_factors = []
        self.reaction_history = []

    def update_load_factor(self, factor):
        self.current_load_factor = factor

    def solve(self, state):
        self.load_factors.append(self.current_load_factor)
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
                "reaction": -0.06 * self.current_load_factor,
            },
        ]
        return state + 1


def test_load_stepper_advances_to_full_load():
    solver = FakeSolver()
    stepper = LoadStepper(solver=solver, increment=0.25)

    final_state = stepper.solve(0)

    assert final_state == 5
    assert solver.load_factors == pytest.approx(
        [0.0, 0.25, 0.5, 0.75, 1.0]
    )
    assert stepper.load_factor == 1.0


def test_load_stepper_handles_final_partial_increment():
    solver = FakeSolver()
    stepper = LoadStepper(solver=solver, increment=0.3)

    final_state = stepper.solve(0)

    assert final_state == 5
    assert solver.load_factors == pytest.approx(
        [0.0, 0.3, 0.6, 0.9, 1.0]
    )


@pytest.mark.parametrize(
    "increment",
    [0.0, -0.1, 1.1, float("nan"), float("inf"), True],
)
def test_load_stepper_rejects_invalid_increment(increment):
    with pytest.raises(ValueError, match="Load increment"):
        LoadStepper(solver=FakeSolver(), increment=increment)


def test_load_stepper_requires_solver_load_update():
    class IncompleteSolver:
        def solve(self, state):
            return state

    with pytest.raises(TypeError, match="update_load_factor"):
        LoadStepper(solver=IncompleteSolver())


def test_load_stepper_aggregates_converged_reactions():
    solver = FakeSolver()
    stepper = LoadStepper(solver=solver, increment=0.5)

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


def test_load_stepper_publishes_intermediate_states_only():
    solver = FakeSolver()
    published_states = []

    stepper = LoadStepper(
        solver=solver,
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


def test_load_stepper_updates_solver_before_every_equilibrium_solve():
    solver = FakeSolver()
    stepper = LoadStepper(solver=solver, increment=0.5)

    stepper.solve(0)

    assert solver.load_factors == pytest.approx([0.0, 0.5, 1.0])
