"""Analytical finite-strain cylinder compression benchmark."""

from __future__ import annotations

from math import log

import numpy as np
import ufl
from dolfinx import fem
from dolfinx.fem import petsc
from mpi4py import MPI
from petsc4py import PETSc

from granular_rves.mechanics.constitutive.neo_hookean import NeoHookean
from granular_rves.mechanics.kinematics.finite_strain import FiniteStrainKinematics
from granular_rves.numerical.boundary.dirichlet import create_dirichlet_bcs
from granular_rves.numerical.boundary.reference import create_boundary_measure
from granular_rves.numerical.formulation.hyperelasticity import (
    HyperelasticityFormulation,
)
from granular_rves.numerical.formulation.rigid_body import RigidBodyFormulation
from granular_rves.numerical.solver.nonlinear import NonlinearSteadySolver
from granular_rves.problem.definition import (
    BoundaryConditionDefinition,
    BoundaryDefinition,
    DirichletBoundaryDefinition,
    RigidBodyConstraintDefinition,
    RigidBodyConstraintMode,
)
from granular_rves.problem.geometry.geometry_types.cylinder import Cylinder
from granular_rves.problem.geometry.meshing import MeshSettings, create_mesh

YOUNGS_MODULUS = 1.0e6
POISSON_RATIO = 0.3
AXIAL_STRETCH = 0.95


def make_mesh_data():
    """Create the existing axis-aligned cylinder mesh."""
    geometry = Cylinder(
        x0=(0.0, 0.0, 0.0),
        x1=(0.0, 0.0, 1.0),
        radius=1.0,
    )
    return create_mesh(
        geometry=[geometry],
        settings=MeshSettings(characteristic_length=0.25),
        comm=MPI.COMM_SELF,
    )


def analytical_lateral_stretch(
    shear_modulus: float,
    lame_parameter: float,
    axial_stretch: float,
) -> float:
    """Solve the zero lateral nominal-stress condition."""
    def lateral_equation(stretch: float) -> float:
        jacobian = stretch**2 * axial_stretch
        return (
            shear_modulus * (stretch**2 - 1.0)
            + lame_parameter * log(jacobian)
        )

    lower, upper = 1.0, 1.5
    for _ in range(100):
        midpoint = 0.5 * (lower + upper)
        if lateral_equation(midpoint) > 0.0:
            upper = midpoint
        else:
            lower = midpoint

    return 0.5 * (lower + upper)


def test_hyperelastic_cylinder_compression() -> None:
    """Compare the nonlinear FE solution with homogeneous analytical compression."""
    mesh_data = make_mesh_data()
    mesh = mesh_data.mesh

    constitutive = NeoHookean(
        youngs_modulus=YOUNGS_MODULUS,
        poisson_ratio=POISSON_RATIO,
    )
    kinematics = FiniteStrainKinematics()

    lateral_stretch = analytical_lateral_stretch(
        constitutive.shear_modulus,
        constitutive.lame_first_parameter,
        AXIAL_STRETCH,
    )

    formulation = HyperelasticityFormulation(
        mesh_data=mesh_data,
        kinematics=kinematics,
        constitutive=constitutive,
    )
    V = formulation.function_space

    # Prescribe the exact homogeneous deformation on every external facet.
    boundary_facets = np.unique(
        np.concatenate(
            [
                mesh_data.facet_tags.find(
                    mesh_data.physical_groups[name].tag
                )
                for name in ("top", "bottom", "lateral")
            ]
        )
    )
    boundary_dofs = fem.locate_dofs_topological(
        V,
        mesh.topology.dim - 1,
        boundary_facets,
    )

    prescribed = fem.Function(V)
    prescribed.interpolate(
        lambda x: np.vstack(
            (
                (lateral_stretch - 1.0) * x[0],
                (lateral_stretch - 1.0) * x[1],
                (AXIAL_STRETCH - 1.0) * x[2],
            )
        )
    )
    boundary_condition = fem.dirichletbc(prescribed, boundary_dofs)

    solver = NonlinearSteadySolver(
        formulation=formulation,
        boundary_conditions=[boundary_condition],
        maximum_iterations=25,
        relative_tolerance=1.0e-9,
        absolute_tolerance=1.0e-10,
    )
    state = solver.create_initial_state()
    state = solver.solve(state)
    displacement = state.displacement

    assert solver.converged
    assert np.all(np.isfinite(displacement.x.array))

    # Analytical homogeneous deformation and stress measures.
    F_exact = np.diag(
        [lateral_stretch, lateral_stretch, AXIAL_STRETCH]
    )
    J_exact = np.linalg.det(F_exact)
    mu = constitutive.shear_modulus
    lame = constitutive.lame_first_parameter

    P_exact = (
        mu * (F_exact - np.linalg.inv(F_exact).T)
        + lame * log(J_exact) * np.linalg.inv(F_exact).T
    )
    S_exact = np.linalg.inv(F_exact) @ P_exact
    sigma_exact = P_exact @ F_exact.T / J_exact
    E_exact = 0.5 * (F_exact.T @ F_exact - np.eye(3))

    assert abs(P_exact[0, 0]) < 1.0e-7
    assert abs(P_exact[1, 1]) < 1.0e-7

    # Evaluate FE stress and energy from the converged displacement.
    F = kinematics.deformation_gradient(displacement)
    J = kinematics.jacobian(F)
    P = constitutive.first_piola_kirchhoff_stress(F)
    S = ufl.dot(ufl.inv(F), P)
    sigma = ufl.dot(P, ufl.transpose(F)) / J
    energy_density = constitutive.strain_energy(F)

    dx = ufl.Measure("dx", domain=mesh)
    volume = fem.assemble_scalar(fem.form(1.0 * dx))

    def volume_average(tensor):
        return np.array(
            [
                [
                    fem.assemble_scalar(
                        fem.form(tensor[i, j] * dx)
                    )
                    / volume
                    for j in range(3)
                ]
                for i in range(3)
            ]
        )

    P_average = volume_average(P)
    S_average = volume_average(S)
    sigma_average = volume_average(sigma)
    energy = fem.assemble_scalar(fem.form(energy_density * dx))

    # Nominal axial reaction on the reference top surface.
    top_tag = mesh_data.physical_groups["top"].tag
    ds = ufl.Measure(
        "ds",
        domain=mesh,
        subdomain_data=mesh_data.facet_tags,
    )
    normal = ufl.FacetNormal(mesh)
    axial_reaction = fem.assemble_scalar(
        fem.form(ufl.dot(P, normal)[2] * ds(top_tag))
    )

    energy_exact = fem.assemble_scalar(
        fem.form(
            constitutive.strain_energy(
                ufl.as_matrix(F_exact.tolist())
            )
            * dx
        )
    )

    # Compare the computed volume averages with the exact homogeneous state.
    np.testing.assert_allclose(
        P_average, P_exact, rtol=1.0e-5, atol=1.0e-5
    )
    np.testing.assert_allclose(
        S_average, S_exact, rtol=1.0e-5, atol=1.0e-5
    )
    np.testing.assert_allclose(
        sigma_average, sigma_exact, rtol=1.0e-5, atol=1.0e-5
    )
    np.testing.assert_allclose(
        energy, energy_exact, rtol=1.0e-5, atol=1.0e-8
    )

    # The top reference area is measured on this same discretized mesh.
    top_area = fem.assemble_scalar(fem.form(1.0 * ds(top_tag)))
    expected_reaction = P_exact[2, 2] * top_area
    np.testing.assert_allclose(
        axial_reaction,
        expected_reaction,
        rtol=1.0e-5,
        atol=1.0e-5,
    )

    assert np.isclose(
        AXIAL_STRETCH - 1.0,
        -0.05,
    )
    assert np.all(np.isfinite(E_exact))


def test_constrained_hyperelastic_cylinder_compression() -> None:
    """Verify free-sided Neo-Hookean cylinder compression with rigid constraints."""
    from granular_rves.mechanics.constitutive.neo_hookean import NeoHookean
    from granular_rves.mechanics.kinematics.finite_strain import FiniteStrainKinematics
    from granular_rves.numerical.formulation.hyperelasticity import (
        HyperelasticityFormulation,
    )
    from granular_rves.numerical.solver.nonlinear import NonlinearSteadySolver

    mesh_data = make_mesh_data()
    boundary = BoundaryConditionDefinition(
        boundaries={
            "bottom": BoundaryDefinition(face="bottom"),
            "top": BoundaryDefinition(face="top"),
            "lateral": BoundaryDefinition(face="lateral"),
        },
        dirichlet={
            "bottom": DirichletBoundaryDefinition(component="z", value=0.0),
            "top": DirichletBoundaryDefinition(component="z", value=-0.05),
        },
    )

    kinematics = FiniteStrainKinematics()
    youngs_modulus = 1.0e6
    poisson_ratio = 0.3
    constitutive = NeoHookean(
        youngs_modulus=youngs_modulus,
        poisson_ratio=poisson_ratio,
    )

    formulation = HyperelasticityFormulation(
        mesh_data=mesh_data,
        kinematics=kinematics,
        constitutive=constitutive,
    )

    boundary_conditions = create_dirichlet_bcs(
        mesh_data=mesh_data,
        function_space=formulation.function_space,
        boundary=boundary,
    )

    reference_measure = create_boundary_measure(
        mesh_data=mesh_data,
        boundary=boundary,
        boundary_name="bottom",
    )
    rigid_body = RigidBodyFormulation(
        function_space=formulation.function_space,
        reference_measure=reference_measure,
    )
    constraints = rigid_body.constraints(
        RigidBodyConstraintDefinition(
            reference_boundary="bottom",
            translation_x=RigidBodyConstraintMode.MEAN_ZERO,
            translation_y=RigidBodyConstraintMode.MEAN_ZERO,
            rotation_z=RigidBodyConstraintMode.MEAN_ZERO,
        )
    )

    solver = NonlinearSteadySolver(
        formulation=formulation,
        boundary_conditions=boundary_conditions,
        constraints=constraints,
        maximum_iterations=30,
        relative_tolerance=1.0e-8,
        absolute_tolerance=1.0e-10,
    )

    state = solver.create_initial_state()
    state = solver.solve(state)
    solution = state.displacement

    assert solver.converged
    assert np.all(np.isfinite(solution.x.array))

    # Verify that the three rigid-body constraint functionals are satisfied.
    for constraint in constraints:
        row = petsc.assemble_vector(fem.form(constraint))
        try:
            row.ghostUpdate(
                addv=PETSc.InsertMode.ADD_VALUES,
                mode=PETSc.ScatterMode.REVERSE,
            )
            value = row.dot(solution.x.petsc_vec)
            assert abs(value) < 1.0e-8
        finally:
            row.destroy()

    # The top and bottom axial displacements must match the prescribed values.
    bottom_dofs = fem.locate_dofs_topological(
        formulation.function_space.sub(2),
        mesh_data.mesh.topology.dim - 1,
        mesh_data.facet_tags.find(
            mesh_data.physical_groups["bottom"].tag,
        ),
    )
    top_dofs = fem.locate_dofs_topological(
        formulation.function_space.sub(2),
        mesh_data.mesh.topology.dim - 1,
        mesh_data.facet_tags.find(
            mesh_data.physical_groups["top"].tag,
        ),
    )

    axial_values = solution.x.array
    assert np.allclose(axial_values[bottom_dofs], 0.0, atol=1.0e-10)
    assert np.allclose(axial_values[top_dofs], -0.05, atol=1.0e-10)
