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
        deformable_participant="cylinder.top",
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

    with pytest.raises(ValueError, match="must identify the configured geometry"):
        controller._create_contact_contribution(
            mesh_data=object(),
            formulation=formulation,
            plane=object(),
            deformable_participant="sphere.top",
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
            deformable_participant="cylinder.top",
            contact_pair=pair,
        )


def test_solve_steady_builds_contact_contributions_for_all_pairs(monkeypatch):
    import granular_rves.runtime.solver as solver_module

    created_contributions = []
    captured_stepper = {}

    class FakeFormulation:
        def __init__(self):
            self.function_space = object()
            self.constitutive = object()
            self.contact_contributions = []

        def add_contact_contribution(self, contribution):
            self.contact_contributions.append(contribution)

    class FakeContribution:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            created_contributions.append(self)

    class FakeNonlinearSolver:
        def __init__(self, **kwargs):
            self.constraint_rows = []
            self.reaction_history = None

        def create_initial_state(self):
            return SimpleNamespace(
                displacement=object(),
                constraint_multipliers=None,
            )

    class FakeStepper:
        def __init__(self, **kwargs):
            captured_stepper.update(kwargs)

        def solve(self, state):
            return SimpleNamespace(
                displacement=object(),
                constraint_multipliers=None,
            )

    formulation = FakeFormulation()

    monkeypatch.setattr(solver_module, "Cylinder", lambda **kwargs: object())
    monkeypatch.setattr(solver_module, "create_mesh", lambda **kwargs: object())
    monkeypatch.setattr(
        SolverController,
        "_create_mechanics",
        lambda self, mesh_data: (formulation, solver_module.NonlinearSteadySolver),
    )
    monkeypatch.setattr(
        solver_module,
        "create_dirichlet_bcs",
        lambda **kwargs: [],
    )
    monkeypatch.setattr(
        solver_module,
        "NonlinearSteadySolver",
        FakeNonlinearSolver,
    )
    monkeypatch.setattr(solver_module, "LoadStepper", FakeStepper)
    monkeypatch.setattr(
        solver_module,
        "FrictionlessContactContribution",
        FakeContribution,
    )
    monkeypatch.setattr(
        solver_module,
        "RoughContactContribution",
        FakeContribution,
    )

    problem = SimpleNamespace(
        geometry=SimpleNamespace(
            name="cylinder",
            parameters={
                "x0": [0.0, 0.0, 0.0],
                "x1": [0.0, 0.0, 1.0],
                "radius": 1.0,
            },
        ),
        mesh=SimpleNamespace(size=0.1, order=1),
        boundary=SimpleNamespace(
            boundaries={"top": object(), "bottom": object()}
        ),
        loading=SimpleNamespace(
            boundary=None,
            driver="domain_boundary_zp",
            component="z",
            value=-0.1,
        ),
        constraints=SimpleNamespace(reference_boundary=None),
        contact=SimpleNamespace(
            pairs=(
                SimpleNamespace(
                    participants=("cylinder.top", "domain_boundary_zp"),
                    law={
                        "type": "frictionless",
                        "penalty_stiffness": 65000.0,
                    },
                ),
                SimpleNamespace(
                    participants=("cylinder.bottom", "domain_boundary_zm"),
                    law={
                        "type": "rough",
                        "penalty_stiffness": 1500000.0,
                        "tangential_penalty_stiffness": 650000.0,
                    },
                ),
            ),
        ),
        solver=SimpleNamespace(
            nonlinear=SimpleNamespace(
                maximum_iterations=75,
                relative_tolerance=1e-8,
                absolute_tolerance=1e-10,
                check_deformation=True,
                deformation_quadrature_degree=4,
                load_factor_increment=0.05,
            ),
        ),
        output=SimpleNamespace(reactions=()),
    )

    controller = SolverController(
        problem=problem,
        report=lambda message: None,
    )

    result = controller._solve_steady()

    assert len(created_contributions) == 2
    assert len(formulation.contact_contributions) == 2

    top_contribution, bottom_contribution = created_contributions

    assert top_contribution.kwargs["boundary_name"] == "top"
    assert bottom_contribution.kwargs["boundary_name"] == "bottom"

    planes = captured_stepper["rigid_planes"]
    assert len(planes) == 2

    top_plane, bottom_plane = planes

    assert tuple(top_plane.initial_point) == (0.0, 0.0, 1.0)
    assert tuple(top_plane.final_displacement) == (0.0, 0.0, -0.1)

    assert tuple(bottom_plane.initial_point) == (0.0, 0.0, 0.0)
    assert tuple(bottom_plane.final_displacement) == (0.0, 0.0, 0.0)

    assert result.solution is not None
