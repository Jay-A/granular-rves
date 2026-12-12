"""Tests for variational frictionless contact contributions."""

from __future__ import annotations

import numpy as np
import pytest
from mpi4py import MPI
from dolfinx import default_scalar_type, fem
import ufl

from granular_rves.mechanics.contact.frictionless import FrictionlessContact
from granular_rves.mechanics.contact.rigid_plane import RigidPlane
from granular_rves.numerical.formulation.contact import (
    FrictionlessContactContribution,
    RoughContactContribution,
)
from granular_rves.problem.definition import (
    BoundaryConditionDefinition,
    BoundaryDefinition,
)
from granular_rves.problem.geometry.geometry_types.cylinder import Cylinder
from granular_rves.problem.geometry.meshing import MeshSettings, create_mesh
from granular_rves.mechanics.contact.rough import RoughContact


def make_mesh_data():
    """Create a representative cylinder mesh."""
    geometry = Cylinder(
        x0=(0.0, 0.0, 0.0),
        x1=(0.0, 0.0, 1.0),
        radius=1.0,
    )

    return create_mesh(
        geometry=[geometry],
        settings=MeshSettings(characteristic_length=0.5),
        comm=MPI.COMM_SELF,
    )


def make_boundary_definition():
    """Create the cylinder boundary registry."""
    return BoundaryConditionDefinition(
        boundaries={
            "bottom": BoundaryDefinition(face="bottom"),
            "top": BoundaryDefinition(face="top"),
            "lateral": BoundaryDefinition(face="lateral"),
        },
    )


@pytest.mark.parametrize(
    ("plane_z", "expected_sign"),
    [
        (1.1, 0),  # separated
        (1.0, 0),  # touching
        (0.9, 1),  # penetrating
    ],
)
def test_frictionless_contact_virtual_work(plane_z, expected_sign):
    """Check activation and residual sign for rigid-plane contact."""
    mesh_data = make_mesh_data()
    mesh = mesh_data.mesh

    function_space = fem.functionspace(
        mesh,
        ("Lagrange", 1, (mesh.geometry.dim,)),
    )
    displacement = fem.Function(function_space)

    plane = RigidPlane(
        initial_point=(0.0, 0.0, plane_z),
        normal=(0.0, 0.0, -1.0),
        final_displacement=(0.0, 0.0, 0.0),
    )
    law = FrictionlessContact(penalty_stiffness=1000.0)

    contribution = FrictionlessContactContribution(
        mesh_data=mesh_data,
        boundary=make_boundary_definition(),
        boundary_name="top",
        plane=plane,
        law=law,
    )

    # A constant upward virtual displacement isolates the contact
    # contribution and makes its residual sign directly interpretable.
    test_displacement = fem.Constant(
        mesh,
        np.asarray((0.0, 0.0, 1.0), dtype=default_scalar_type),
    )

    virtual_work = contribution.virtual_work(
        displacement=displacement,
        deformation_gradient=ufl.Identity(mesh.geometry.dim),
        test_function=test_displacement,
    )

    assembled = fem.assemble_scalar(fem.form(virtual_work))

    if expected_sign == 0:
        assert assembled == pytest.approx(0.0, abs=1.0e-12)
    else:
        assert assembled > 0.0


def test_frictionless_contact_uses_nanson_surface_area():
    """Check that contact virtual work scales with current surface area."""
    mesh_data = make_mesh_data()
    mesh = mesh_data.mesh

    function_space = fem.functionspace(
        mesh,
        ("Lagrange", 1, (mesh.geometry.dim,)),
    )
    displacement = fem.Function(function_space)

    plane = RigidPlane(
        initial_point=(0.0, 0.0, 0.9),
        normal=(0.0, 0.0, -1.0),
        final_displacement=(0.0, 0.0, 0.0),
    )
    law = FrictionlessContact(penalty_stiffness=1000.0)

    contribution = FrictionlessContactContribution(
        mesh_data=mesh_data,
        boundary=make_boundary_definition(),
        boundary_name="top",
        plane=plane,
        law=law,
    )

    test_displacement = fem.Constant(
        mesh,
        np.asarray((0.0, 0.0, 1.0), dtype=default_scalar_type),
    )

    identity = ufl.Identity(mesh.geometry.dim)
    radial_stretch = ufl.as_matrix(
        (
            (2.0, 0.0, 0.0),
            (0.0, 2.0, 0.0),
            (0.0, 0.0, 1.0),
        )
    )

    def assemble(deformation_gradient):
        form = contribution.virtual_work(
            displacement=displacement,
            deformation_gradient=deformation_gradient,
            test_function=test_displacement,
        )
        return fem.assemble_scalar(fem.form(form))

    undeformed_work = assemble(identity)
    stretched_work = assemble(radial_stretch)

    assert undeformed_work > 0.0
    assert stretched_work == pytest.approx(
        4.0 * undeformed_work,
        rel=1.0e-10,
    )


def test_rough_contact_has_no_tangential_force_at_zero_slip():
    """Verify zero tangential traction when body and plane move together."""
    mesh_data = make_mesh_data()
    mesh = mesh_data.mesh

    function_space = fem.functionspace(
        mesh,
        ("Lagrange", 1, (mesh.geometry.dim,)),
    )
    displacement = fem.Function(function_space)

    plane = RigidPlane(
        initial_point=(0.0, 0.0, 1.0),
        normal=(0.0, 0.0, -1.0),
        final_displacement=(0.1, 0.0, 0.0),
    )
    plane.update(1.0)

    displacement.interpolate(
        lambda x: np.vstack(
            (
                np.full(x.shape[1], 0.1),
                np.zeros(x.shape[1]),
                np.zeros(x.shape[1]),
            )
        )
    )
    displacement.x.scatter_forward()

    contribution = RoughContactContribution(
        mesh_data=mesh_data,
        boundary=make_boundary_definition(),
        boundary_name="top",
        plane=plane,
        law=RoughContact(
            penalty_stiffness=1000.0,
            tangential_penalty_stiffness=2000.0,
        ),
    )

    test_displacement = fem.Constant(
        mesh,
        np.asarray((1.0, 0.0, 0.0), dtype=default_scalar_type),
    )
    virtual_work = contribution.virtual_work(
        displacement=displacement,
        deformation_gradient=ufl.Identity(mesh.geometry.dim),
        test_function=test_displacement,
    )

    assert fem.assemble_scalar(fem.form(virtual_work)) == pytest.approx(
        0.0,
        abs=1.0e-12,
    )


def test_rough_contact_resists_tangential_slip():
    """Verify tangential contact virtual work opposes relative slip."""
    mesh_data = make_mesh_data()
    mesh = mesh_data.mesh

    function_space = fem.functionspace(
        mesh,
        ("Lagrange", 1, (mesh.geometry.dim,)),
    )
    displacement = fem.Function(function_space)
    displacement.interpolate(
        lambda x: np.vstack(
            (
                np.full(x.shape[1], 0.01),
                np.zeros(x.shape[1]),
                np.zeros(x.shape[1]),
            )
        )
    )
    displacement.x.scatter_forward()

    plane = RigidPlane(
        initial_point=(0.0, 0.0, 0.9),
        normal=(0.0, 0.0, -1.0),
        final_displacement=(0.0, 0.0, 0.0),
    )

    contribution = RoughContactContribution(
        mesh_data=mesh_data,
        boundary=make_boundary_definition(),
        boundary_name="top",
        plane=plane,
        law=RoughContact(
            penalty_stiffness=1000.0,
            tangential_penalty_stiffness=2000.0,
        ),
    )

    test_displacement = fem.Constant(
        mesh,
        np.asarray((1.0, 0.0, 0.0), dtype=default_scalar_type),
    )
    virtual_work = contribution.virtual_work(
        displacement=displacement,
        deformation_gradient=ufl.Identity(mesh.geometry.dim),
        test_function=test_displacement,
    )

    assert fem.assemble_scalar(fem.form(virtual_work)) > 0.0


def test_rough_contact_has_no_tangential_force_when_separated():
    """Verify tangential penalty is inactive when the gap is positive."""
    mesh_data = make_mesh_data()
    mesh = mesh_data.mesh

    function_space = fem.functionspace(
        mesh,
        ("Lagrange", 1, (mesh.geometry.dim,)),
    )
    displacement = fem.Function(function_space)
    displacement.interpolate(
        lambda x: np.vstack(
            (
                np.full(x.shape[1], 0.01),
                np.zeros(x.shape[1]),
                np.zeros(x.shape[1]),
            )
        )
    )
    displacement.x.scatter_forward()

    plane = RigidPlane(
        initial_point=(0.0, 0.0, 1.1),
        normal=(0.0, 0.0, -1.0),
        final_displacement=(0.0, 0.0, 0.0),
    )

    contribution = RoughContactContribution(
        mesh_data=mesh_data,
        boundary=make_boundary_definition(),
        boundary_name="top",
        plane=plane,
        law=RoughContact(
            penalty_stiffness=1000.0,
            tangential_penalty_stiffness=2000.0,
        ),
    )

    test_displacement = fem.Constant(
        mesh,
        np.asarray((1.0, 0.0, 0.0), dtype=default_scalar_type),
    )
    virtual_work = contribution.virtual_work(
        displacement=displacement,
        deformation_gradient=ufl.Identity(mesh.geometry.dim),
        test_function=test_displacement,
    )

    assert fem.assemble_scalar(fem.form(virtual_work)) == pytest.approx(
        0.0,
        abs=1.0e-12,
    )


def test_frictionless_contact_reaction_matches_integrated_traction():
    """Check the rigid-plane reaction against the integrated contact traction."""
    mesh_data = make_mesh_data()
    mesh = mesh_data.mesh

    function_space = fem.functionspace(
        mesh,
        ("Lagrange", 1, (mesh.geometry.dim,)),
    )
    displacement = fem.Function(function_space)

    penalty_stiffness = 1000.0
    penetration = 0.1

    plane = RigidPlane(
        initial_point=(0.0, 0.0, 1.0 - penetration),
        normal=(0.0, 0.0, -1.0),
        final_displacement=(0.0, 0.0, 0.0),
    )
    contribution = FrictionlessContactContribution(
        mesh_data=mesh_data,
        boundary=make_boundary_definition(),
        boundary_name="top",
        plane=plane,
        law=FrictionlessContact(penalty_stiffness=penalty_stiffness),
        participant="domain_boundary_zp",
    )

    deformation_gradient = ufl.Identity(mesh.geometry.dim)
    reaction_forms = contribution.reaction_forms(
        displacement=displacement,
        deformation_gradient=deformation_gradient,
    )

    reaction = np.array(
        [
            fem.assemble_scalar(fem.form(component_form))
            for component_form in reaction_forms
        ]
    )

    reference_area = fem.assemble_scalar(
        fem.form(1.0 * contribution.measure)
    )
    expected_force = penalty_stiffness * penetration * reference_area

    assert reaction[0] == pytest.approx(0.0, abs=1.0e-12)
    assert reaction[1] == pytest.approx(0.0, abs=1.0e-12)
    assert reaction[2] == pytest.approx(expected_force, rel=1.0e-10)
