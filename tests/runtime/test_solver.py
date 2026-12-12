from types import SimpleNamespace

import pytest

from granular_rves.runtime.solver import SolverController


def test_solver_controller_rejects_unsupported_analysis():
    problem = SimpleNamespace(analysis="unsupported")

    controller = SolverController(
        problem=problem,
        report=lambda message: None,
    )

    with pytest.raises(ValueError, match="Unsupported analysis type"):
        controller.solve()


def test_solver_controller_rejects_unimplemented_transient_analysis():
    problem = SimpleNamespace(analysis="transient")

    controller = SolverController(
        problem=problem,
        report=lambda message: None,
    )

    with pytest.raises(
        NotImplementedError,
        match="Transient analysis is not implemented yet",
    ):
        controller.solve()


def test_solver_controller_dispatches_steady_analysis():
    problem = SimpleNamespace(analysis="steady")

    controller = SolverController(
        problem=problem,
        report=lambda message: None,
    )

    expected = object()
    controller._solve_steady = lambda: expected

    assert controller.solve() is expected


@pytest.mark.parametrize(
    ("law", "expected_contribution"),
    [
        (
            {
                "type": "frictionless",
                "penalty_stiffness": 1000.0,
            },
            "Frictionless",
        ),
        (
            {
                "type": "rough",
                "penalty_stiffness": 1000.0,
                "tangential_penalty_stiffness": 2000.0,
            },
            "Rough",
        ),
    ],
)
def test_contact_contribution_dispatches_configured_law(
    monkeypatch,
    law,
    expected_contribution,
):
    import granular_rves.runtime.solver as solver_module

    created = []

    class FakeContribution:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            created.append(self)

    monkeypatch.setattr(
        solver_module,
        f"{expected_contribution}ContactContribution",
        FakeContribution,
    )

    problem = SimpleNamespace(
        loading=SimpleNamespace(driver="domain_boundary_zp"),
        geometry=SimpleNamespace(name="cylinder"),
        boundary=SimpleNamespace(boundaries={"top": object()}),
    )
    controller = SolverController(problem=problem, report=lambda message: None)

    formulation = SimpleNamespace(contact_contributions=[])

    def add_contact_contribution(contribution):
        formulation.contact_contributions.append(contribution)

    formulation.add_contact_contribution = add_contact_contribution

    plane = object()
    pair = SimpleNamespace(
        participants=("cylinder.top", "domain_boundary_zp"),
        law=law,
    )

    result = controller._create_contact_contribution(
        mesh_data=object(),
        formulation=formulation,
        plane=plane,
        contact_pair=pair,
    )

    assert len(created) == 1
    assert result is created[0]
    assert formulation.contact_contributions == [result]
    assert result.kwargs["boundary"] is problem.boundary
    assert result.kwargs["boundary_name"] == "top"
    assert result.kwargs["plane"] is plane


def test_contact_contribution_rejects_mismatched_geometry_name():
    problem = SimpleNamespace(
        loading=SimpleNamespace(driver="domain_boundary_zp"),
        geometry=SimpleNamespace(name="cylinder"),
        boundary=SimpleNamespace(boundaries={"top": object()}),
    )
    controller = SolverController(problem=problem, report=lambda message: None)
    formulation = SimpleNamespace(add_contact_contribution=lambda contribution: None)
    pair = SimpleNamespace(
        participants=("sphere.top", "domain_boundary_zp"),
        law={"type": "frictionless", "penalty_stiffness": 1000.0},
    )

    with pytest.raises(ValueError, match="does not match the configured geometry"):
        controller._create_contact_contribution(
            mesh_data=object(),
            formulation=formulation,
            plane=object(),
            contact_pair=pair,
        )


def test_contact_contribution_rejects_undeclared_boundary():
    problem = SimpleNamespace(
        loading=SimpleNamespace(driver="domain_boundary_zp"),
        geometry=SimpleNamespace(name="cylinder"),
        boundary=SimpleNamespace(boundaries={"bottom": object()}),
    )
    controller = SolverController(problem=problem, report=lambda message: None)
    formulation = SimpleNamespace(add_contact_contribution=lambda contribution: None)
    pair = SimpleNamespace(
        participants=("cylinder.top", "domain_boundary_zp"),
        law={"type": "frictionless", "penalty_stiffness": 1000.0},
    )

    with pytest.raises(ValueError, match="not declared in the boundary registry"):
        controller._create_contact_contribution(
            mesh_data=object(),
            formulation=formulation,
            plane=object(),
            contact_pair=pair,
        )
