"""Directional-derivative verification of nonlinear tangent assembly."""

import numpy as np
from mpi4py import MPI
from dolfinx import fem, mesh
from dolfinx.fem import petsc
from petsc4py import PETSc

from granular_rves.mechanics.constitutive.neo_hookean import NeoHookean
from granular_rves.mechanics.kinematics.finite_strain import FiniteStrainKinematics
from granular_rves.numerical.formulation.hyperelasticity import (
    HyperelasticityFormulation,
)
from granular_rves.numerical.solver.nonlinear import NonlinearSteadySolver


def test_assembled_tangent_matches_residual_directional_derivative():
    """Check K(u)v against a centered finite difference of R(u)."""
    domain = mesh.create_unit_square(MPI.COMM_SELF, 8, 8)
    mesh_data = type("MeshData", (), {"mesh": domain})()

    formulation = HyperelasticityFormulation(
        mesh_data=mesh_data,
        kinematics=FiniteStrainKinematics(),
        constitutive=NeoHookean(
            youngs_modulus=1.0e6,
            poisson_ratio=0.3,
        ),
    )

    V = formulation.function_space

    state = fem.Function(V)
    state.interpolate(
        lambda x: np.vstack(
            (
                0.02 * x[0] + 0.01 * x[1],
                -0.015 * x[1] + 0.005 * x[0],
            )
        )
    )
    state.x.scatter_forward()

    direction = fem.Function(V)
    direction.interpolate(
        lambda x: np.vstack(
            (
                np.sin(np.pi * x[0]) * np.sin(np.pi * x[1]),
                0.7 * np.sin(np.pi * x[0]) * np.sin(np.pi * x[1]),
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


def test_tangent_assembly_with_componentwise_homogeneous_bcs():
    """Verify tangent assembly with homogeneous component-wise BCs."""
    domain = mesh.create_unit_square(MPI.COMM_SELF, 8, 8)
    mesh_data = type("MeshData", (), {"mesh": domain})()

    formulation = HyperelasticityFormulation(
        mesh_data=mesh_data,
        kinematics=FiniteStrainKinematics(),
        constitutive=NeoHookean(
            youngs_modulus=1.0e6,
            poisson_ratio=0.3,
        ),
    )
    V = formulation.function_space

    left_facets = mesh.locate_entities_boundary(
        domain,
        domain.topology.dim - 1,
        lambda x: np.isclose(x[0], 0.0),
    )
    right_facets = mesh.locate_entities_boundary(
        domain,
        domain.topology.dim - 1,
        lambda x: np.isclose(x[0], 1.0),
    )

    left_dofs = fem.locate_dofs_topological(
        V.sub(0), domain.topology.dim - 1, left_facets
    )
    right_dofs = fem.locate_dofs_topological(
        V.sub(0), domain.topology.dim - 1, right_facets
    )

    left_zero = fem.Constant(domain, PETSc.ScalarType(0.0))
    right_value = fem.Constant(domain, PETSc.ScalarType(0.05))

    bcs = [
        fem.dirichletbc(left_zero, left_dofs, V.sub(0)),
        fem.dirichletbc(right_value, right_dofs, V.sub(0)),
    ]

    state = fem.Function(V)
    state.interpolate(
        lambda x: np.vstack(
            (
                0.05 * x[0],
                np.zeros(x.shape[1]),
            )
        )
    )
    state.x.scatter_forward()

    solver = NonlinearSteadySolver(
        formulation=formulation,
        boundary_conditions=bcs,
    )

    homogeneous_bcs = solver._create_homogeneous_boundary_conditions()
    tangent_form = fem.form(formulation.jacobian_form(state))
    tangent = solver._assemble_jacobian(tangent_form, homogeneous_bcs)

    assert tangent.getSize() == (V.dofmap.index_map.size_global * V.dofmap.index_map_bs,) * 2
    assert tangent.getInfo()["nz_used"] > 0

    tangent.destroy()


def test_residual_assembly_with_componentwise_homogeneous_bcs():
    """Verify residual assembly with homogeneous component-wise BCs."""
    domain = mesh.create_unit_square(MPI.COMM_SELF, 8, 8)
    mesh_data = type("MeshData", (), {"mesh": domain})()

    formulation = HyperelasticityFormulation(
        mesh_data=mesh_data,
        kinematics=FiniteStrainKinematics(),
        constitutive=NeoHookean(
            youngs_modulus=1.0e6,
            poisson_ratio=0.3,
        ),
    )
    V = formulation.function_space

    left_facets = mesh.locate_entities_boundary(
        domain,
        domain.topology.dim - 1,
        lambda x: np.isclose(x[0], 0.0),
    )
    right_facets = mesh.locate_entities_boundary(
        domain,
        domain.topology.dim - 1,
        lambda x: np.isclose(x[0], 1.0),
    )

    left_dofs = fem.locate_dofs_topological(
        V.sub(0), domain.topology.dim - 1, left_facets
    )
    right_dofs = fem.locate_dofs_topological(
        V.sub(0), domain.topology.dim - 1, right_facets
    )

    left_zero = fem.Constant(domain, PETSc.ScalarType(0.0))
    right_value = fem.Constant(domain, PETSc.ScalarType(0.05))

    bcs = [
        fem.dirichletbc(left_zero, left_dofs, V.sub(0)),
        fem.dirichletbc(right_value, right_dofs, V.sub(0)),
    ]

    state = fem.Function(V)
    state.interpolate(
        lambda x: np.vstack(
            (
                0.05 * x[0],
                np.zeros(x.shape[1]),
            )
        )
    )
    state.x.scatter_forward()

    solver = NonlinearSteadySolver(
        formulation=formulation,
        boundary_conditions=bcs,
    )
    homogeneous_bcs = solver._create_homogeneous_boundary_conditions()

    residual_form = fem.form(formulation.residual_form(state))
    residual = solver._assemble_residual(residual_form, homogeneous_bcs)

    local_values = residual.array
    assert np.all(np.isfinite(local_values))

    residual.destroy()


def test_newton_linear_system_solve_with_homogeneous_bcs():
    """Verify the PETSc linear solve for a Newton correction."""
    domain = mesh.create_unit_square(MPI.COMM_SELF, 8, 8)
    mesh_data = type("MeshData", (), {"mesh": domain})()

    formulation = HyperelasticityFormulation(
        mesh_data=mesh_data,
        kinematics=FiniteStrainKinematics(),
        constitutive=NeoHookean(
            youngs_modulus=1.0e6,
            poisson_ratio=0.3,
        ),
    )
    V = formulation.function_space

    left_facets = mesh.locate_entities_boundary(
        domain,
        domain.topology.dim - 1,
        lambda x: np.isclose(x[0], 0.0),
    )
    right_facets = mesh.locate_entities_boundary(
        domain,
        domain.topology.dim - 1,
        lambda x: np.isclose(x[0], 1.0),
    )

    left_dofs = fem.locate_dofs_topological(
        V, domain.topology.dim - 1, left_facets
    )
    right_dofs = fem.locate_dofs_topological(
        V, domain.topology.dim - 1, right_facets
    )

    zero = fem.Function(V)
    bcs = [
        fem.dirichletbc(zero, left_dofs),
        fem.dirichletbc(zero, right_dofs),
    ]

    state = fem.Function(V)
    state.interpolate(
        lambda x: np.vstack(
            (
                0.02 * x[0] + 0.01 * x[1],
                -0.015 * x[1] + 0.005 * x[0],
            )
        )
    )
    state.x.scatter_forward()

    solver = NonlinearSteadySolver(
        formulation=formulation,
        boundary_conditions=bcs,
    )
    homogeneous_bcs = solver._create_homogeneous_boundary_conditions()

    residual = solver._assemble_residual(
        fem.form(formulation.residual_form(state)),
        homogeneous_bcs,
    )
    tangent = solver._assemble_jacobian(
        fem.form(formulation.jacobian_form(state)),
        homogeneous_bcs,
    )

    rhs = residual.copy()
    rhs.scale(-1.0)

    correction = tangent.createVecRight()
    ksp = PETSc.KSP().create(domain.comm)
    ksp.setOperators(tangent)
    ksp.setType(PETSc.KSP.Type.PREONLY)
    ksp.getPC().setType(PETSc.PC.Type.LU)
    ksp.setFromOptions()
    ksp.solve(rhs, correction)

    assert ksp.getConvergedReason() > 0
    assert np.all(np.isfinite(correction.array))

    linear_residual = tangent.createVecLeft()
    tangent.mult(correction, linear_residual)
    linear_residual.axpy(-1.0, rhs)

    relative_error = linear_residual.norm() / max(rhs.norm(), 1.0)
    assert relative_error < 1.0e-10

    linear_residual.destroy()
    correction.destroy()
    rhs.destroy()
    residual.destroy()
    tangent.destroy()
    ksp.destroy()
