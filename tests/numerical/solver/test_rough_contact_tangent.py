"""Directional-derivative verification of the rough hyperelastic contact tangent."""

from __future__ import annotations

import numpy as np
from dolfinx import fem
from dolfinx.fem import petsc
from mpi4py import MPI
from petsc4py import PETSc

from granular_rves.mechanics.constitutive.neo_hookean import NeoHookean
from granular_rves.mechanics.contact.rough import RoughContact
from granular_rves.mechanics.contact.rigid_plane import RigidPlane
from granular_rves.mechanics.kinematics.finite_strain import FiniteStrainKinematics
from granular_rves.numerical.formulation.contact import (
    RoughContactContribution,
)
from granular_rves.numerical.formulation.hyperelasticity import (
    HyperelasticityFormulation,
)
from granular_rves.numerical.solver.nonlinear import NonlinearSteadySolver
from granular_rves.problem.definition import (
    BoundaryConditionDefinition,
    BoundaryDefinition,
)
from granular_rves.problem.geometry.geometry_types.box import Box
from granular_rves.problem.geometry.meshing import MeshSettings, create_mesh


def test_neo_hookean_rough_contact_tangent_matches_residual_directional_derivative():
    """Check the rough-contact tangent against a centered finite difference."""
    geometry = Box(
        x0=(0.0, 0.0, 0.0),
        x1=(1.0, 1.0, 1.0),
    )
    mesh_data = create_mesh(
        geometry=[geometry],
        settings=MeshSettings(characteristic_length=0.5),
        comm=MPI.COMM_SELF,
    )
    domain = mesh_data.mesh

    boundary = BoundaryConditionDefinition(
        boundaries={
            "zp": BoundaryDefinition(face="zp"),
        },
    )

    plane = RigidPlane(
        initial_point=(0.0, 0.0, 0.99),
        normal=(0.0, 0.0, -1.0),
        final_displacement=(0.0, 0.0, 0.0),
    )
    contact_law = RoughContact(
        penalty_stiffness=1000.0,
        tangential_penalty_stiffness=2000.0,
    )

    contact_contribution = RoughContactContribution(
        mesh_data=mesh_data,
        boundary=boundary,
        boundary_name="zp",
        plane=plane,
        law=contact_law,
    )

    formulation = HyperelasticityFormulation(
        mesh_data=mesh_data,
        kinematics=FiniteStrainKinematics(),
        constitutive=NeoHookean(
            youngs_modulus=1.0e6,
            poisson_ratio=0.3,
        ),
    )
    formulation.add_contact_contribution(contact_contribution)

    V = formulation.function_space

    state = fem.Function(V)
    state.interpolate(
        lambda x: np.vstack(
            (
                0.01 * x[0],
                -0.008 * x[1],
                -0.005 * x[2],
            )
        )
    )
    state.x.scatter_forward()

    direction = fem.Function(V)
    direction.interpolate(
        lambda x: np.vstack(
            (
                0.1 * np.sin(np.pi * x[0]),
                0.1 * np.sin(np.pi * x[1]),
                np.ones(x.shape[1]),
            )
        )
    )
    direction.x.scatter_forward()

    solver = NonlinearSteadySolver(
        formulation=formulation,
        boundary_conditions=[],
    )

    tangent_form = fem.form(formulation.jacobian_form(state))
    tangent = solver._assemble_jacobian(tangent_form, [])

    tangent_action = tangent.createVecRight()
    tangent.mult(direction.x.petsc_vec, tangent_action)

    epsilon = 1.0e-6

    plus = fem.Function(V)
    minus = fem.Function(V)

    plus.x.array[:] = state.x.array + epsilon * direction.x.array
    minus.x.array[:] = state.x.array - epsilon * direction.x.array

    plus.x.scatter_forward()
    minus.x.scatter_forward()

    residual_plus = petsc.assemble_vector(
        fem.form(formulation.residual_form(plus))
    )
    residual_plus.ghostUpdate(
        addv=PETSc.InsertMode.ADD_VALUES,
        mode=PETSc.ScatterMode.REVERSE,
    )

    residual_minus = petsc.assemble_vector(
        fem.form(formulation.residual_form(minus))
    )
    residual_minus.ghostUpdate(
        addv=PETSc.InsertMode.ADD_VALUES,
        mode=PETSc.ScatterMode.REVERSE,
    )

    finite_difference = residual_plus.copy()
    finite_difference.axpy(-1.0, residual_minus)
    finite_difference.scale(1.0 / (2.0 * epsilon))

    error = finite_difference.copy()
    error.axpy(-1.0, tangent_action)

    relative_error = error.norm() / max(tangent_action.norm(), 1.0)

    assert np.isfinite(relative_error)
    assert relative_error < 1.0e-5
