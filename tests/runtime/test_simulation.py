from types import SimpleNamespace

from granular_rves.runtime.simulation import SimulationManager
from granular_rves.runtime.solver import SolverResult


def test_simulation_manager_runs_solver_and_returns_result(monkeypatch):
    problem = SimpleNamespace(
        name="test-problem",
        analysis="steady",
        output=SimpleNamespace(
            directory="output",
            paraview=SimpleNamespace(enabled=True, fields=("displacement",)),
            reaction_history=True,
        ),
    )

    messages = []
    mesh_data = object()
    solution = object()
    reaction_history = [
        {
            "name": "top_force",
            "step": 0,
            "time": 0.0,
            "reaction": 0.0,
        },
        {
            "name": "top_force",
            "step": 1,
            "time": 1.0,
            "reaction": -123.0,
        },
    ]
    result = SolverResult(
        mesh_data=mesh_data,
        solution=solution,
        reaction_history=reaction_history,
    )

    recorded = {}

    class FakeOutputManager:
        def __init__(self, definition, output_directory):
            recorded["definition"] = definition
            recorded["output_directory"] = output_directory

        def write_final(self, displacement):
            recorded["final_displacement"] = displacement

        def close(self):
            recorded["closed"] = True

    class FakeSolverController:
        def __init__(self, problem, report, output_manager):
            assert problem is problem_definition
            assert report is report_function
            assert isinstance(output_manager, FakeOutputManager)

        def solve(self):
            return result

    problem_definition = problem
    report_function = messages.append

    import granular_rves.runtime.simulation as simulation_module

    monkeypatch.setattr(
        simulation_module,
        "ParaViewOutputManager",
        FakeOutputManager,
    )
    monkeypatch.setattr(
        simulation_module,
        "SolverController",
        FakeSolverController,
    )

    def fake_write_reaction_history(reaction_history, output_directory):
        recorded["reaction_history"] = reaction_history
        recorded["reaction_output_directory"] = output_directory

    monkeypatch.setattr(
        simulation_module,
        "write_reaction_history",
        fake_write_reaction_history,
    )

    manager = SimulationManager(
        problem=problem,
        report=report_function,
    )

    assert manager.run() is result

    assert recorded == {
        "definition": problem.output.paraview,
        "output_directory": "output",
        "final_displacement": solution,
        "closed": True,
        "reaction_history": reaction_history,
        "reaction_output_directory": "output",
    }

    assert messages == [
        "Starting simulation 'test-problem' with analysis type 'steady'.",
        "Solving simulation.",
        "Recording simulation solution.",
        "Simulation completed.",
    ]


def test_simulation_manager_closes_output_when_solver_fails(monkeypatch):
    problem = SimpleNamespace(
        name="failing-problem",
        analysis="steady",
        output=SimpleNamespace(
            directory="output",
            paraview=SimpleNamespace(enabled=False, fields=()),
            reaction_history=False,
        ),
    )

    recorded = {}

    class FakeOutputManager:
        def __init__(self, definition, output_directory):
            pass

        def close(self):
            recorded["closed"] = True

    class FakeSolverController:
        def __init__(self, problem, report, output_manager):
            pass

        def solve(self):
            raise RuntimeError("solver failed")

    import granular_rves.runtime.simulation as simulation_module

    monkeypatch.setattr(
        simulation_module,
        "ParaViewOutputManager",
        FakeOutputManager,
    )
    monkeypatch.setattr(
        simulation_module,
        "SolverController",
        FakeSolverController,
    )

    manager = SimulationManager(problem, lambda message: None)

    try:
        manager.run()
    except RuntimeError as error:
        assert str(error) == "solver failed"
    else:
        raise AssertionError("Expected the solver failure to propagate.")

    assert recorded["closed"] is True
