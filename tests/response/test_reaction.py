"""Tests for participant-based reaction-force evaluation."""

from types import SimpleNamespace

import numpy as np
import pytest
from dolfinx import fem
from mpi4py import MPI
import ufl

from granular_rves.mechanics.contact.frictionless import FrictionlessContact
from granular_rves.mechanics.contact.rigid_plane import RigidPlane
from granular_rves.numerical.formulation.contact import (
    FrictionlessContactContribution,
)
from granular_rves.problem.definition import (
    BoundaryConditionDefinition,
    BoundaryDefinition,
)
from granular_rves.problem.geometry.geometry_types.cylinder import Cylinder
from granular_rves.problem.geometry.meshing import MeshSettings, create_mesh
from granular_rves.response.reaction import compute_participant_reaction


def test_compute_rigid_plane_participant_reaction():
    """Integrate the contact force on the named rigid plane."""
    geometry = Cylinder(
        x0=(0.0, 0.0, 0.0),
        x1=(0.0, 0.0, 1.0),
        radius=1.0,
    )
    mesh_data = create_mesh(
        geometry=[geometry],
        settings=MeshSettings(characteristic_length=0.5),
        comm=MPI.COMM_SELF,
    )
    mesh = mesh_data.mesh

    function_space = fem.functionspace(
        mesh,
        ("Lagrange", 1, (mesh.geometry.dim,)),
    )
    displacement = fem.Function(function_space)

    boundary = BoundaryConditionDefinition(
        boundaries={
            "bottom": BoundaryDefinition(face="bottom"),
            "top": BoundaryDefinition(face="top"),
            "lateral": BoundaryDefinition(face="lateral"),
        },
    )

    penalty_stiffness = 1000.0
    penetration = 0.1
    plane = RigidPlane(
        initial_point=(0.0, 0.0, 1.0 - penetration),
        normal=(0.0, 0.0, -1.0),
        final_displacement=(0.0, 0.0, 0.0),
    )
    contribution = FrictionlessContactContribution(
        mesh_data=mesh_data,
        boundary=boundary,
        boundary_name="top",
        plane=plane,
        law=FrictionlessContact(penalty_stiffness),
        participant="domain_boundary_zp",
    )

    formulation = SimpleNamespace(
        mesh=mesh,
        mesh_data=mesh_data,
        kinematics=SimpleNamespace(
            deformation_gradient=lambda state: ufl.Identity(mesh.geometry.dim),
        ),
        contact_contributions=[contribution],
    )

    reaction = compute_participant_reaction(
        formulation=formulation,
        displacement=displacement,
        participant="domain_boundary_zp",
        component="z",
    )

    reference_area = fem.assemble_scalar(
        fem.form(1.0 * contribution.measure),
    )
    expected_reaction = penalty_stiffness * penetration * reference_area

    assert reaction == pytest.approx(expected_reaction, rel=1.0e-10)


def test_compute_participant_reaction_rejects_unknown_participant():
    """Reject names that identify neither a plane nor a qualified boundary."""
    formulation = SimpleNamespace(
        mesh=SimpleNamespace(geometry=SimpleNamespace(dim=3)),
        contact_contributions=[],
    )

    with pytest.raises(ValueError, match="not a registered rigid-plane"):
        compute_participant_reaction(
            formulation=formulation,
            displacement=None,
            participant="unknown",
            component="z",
        )
