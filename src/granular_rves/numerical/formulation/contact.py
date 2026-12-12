"""Variational contributions for boundary contact."""

from __future__ import annotations

from typing import Any

import numpy as np
import ufl
from dolfinx import default_scalar_type, fem

from granular_rves.mechanics.contact.frictionless import FrictionlessContact
from granular_rves.mechanics.contact.kinematics import (
    normal_gap,
    tangential_relative_displacement,
)
from granular_rves.mechanics.contact.rough import RoughContact
from granular_rves.mechanics.contact.rigid_plane import RigidPlane
from granular_rves.numerical.boundary.reference import create_boundary_measure


class FrictionlessContactContribution:
    """Frictionless contact between a deformable boundary and a rigid plane.

    The contact traction is evaluated in the current configuration, while
    its virtual work is integrated over the reference boundary. Nanson's
    formula supplies the current-to-reference surface-area transformation.

    Parameters
    ----------
    mesh_data
        Mesh data containing the reference mesh and facet tags.
    boundary
        Boundary registry defining the deformable surface.
    boundary_name
        Name of the deformable boundary in the boundary registry.
    plane
        Analytical rigid plane defining the opposing contact surface.
    law
        Frictionless unilateral contact law.
    """

    def __init__(
        self,
        mesh_data: Any,
        boundary: Any,
        boundary_name: str,
        plane: RigidPlane,
        law: FrictionlessContact,
    ) -> None:
        self.mesh_data = mesh_data
        self.mesh = mesh_data.mesh
        self.plane = plane
        self.law = law

        self.plane_point = fem.Constant(
            self.mesh,
            np.asarray(plane.current_point, dtype=default_scalar_type),
        )
        self.plane_normal = ufl.as_vector(plane.normal.tolist())

        self.measure = create_boundary_measure(
            mesh_data,
            boundary,
            boundary_name,
        )

    def update_plane_position(self) -> None:
        """Synchronize the UFL plane point with its current position."""
        self.plane_point.value[...] = self.plane.current_point

    def virtual_work(
        self,
        displacement: fem.Function,
        deformation_gradient: Any,
        test_function: Any,
    ) -> Any:
        """Construct the negative external contact virtual work.

        The gap and traction are evaluated in the current configuration.
        The integral is pulled back to the reference boundary using
        Nanson's area transformation:

        .. math::

            \\mathrm da =
            J\\|\\mathbf F^{-T}\\mathbf N\\|\\,\\mathrm dA.

        Returns
        -------
        Any
            UFL linear form representing negative contact virtual work.
        """
        reference_position = ufl.SpatialCoordinate(self.mesh)
        current_position = reference_position + displacement

        gap = normal_gap(
            current_position - self.plane_point,
            self.plane_normal,
        )
        traction = self.law.traction(gap, self.plane_normal)

        reference_normal = ufl.FacetNormal(self.mesh)
        transformed_normal = ufl.dot(
            ufl.inv(deformation_gradient).T,
            reference_normal,
        )
        surface_jacobian = ufl.det(deformation_gradient) * ufl.sqrt(
            ufl.inner(transformed_normal, transformed_normal)
        )

        return (
            -ufl.dot(traction, test_function)
            * surface_jacobian
            * self.measure
        )



class RoughContactContribution:
    """Perfectly rough contact between a deformable boundary and a rigid plane.

    Normal and tangential contact tractions are evaluated in the current
    configuration and integrated over the reference boundary using
    Nanson's surface-area transformation.

    Tangential relative displacement is measured relative to the
    prescribed translation of the rigid plane.
    """

    def __init__(
        self,
        mesh_data: Any,
        boundary: Any,
        boundary_name: str,
        plane: RigidPlane,
        law: RoughContact,
    ) -> None:
        self.mesh_data = mesh_data
        self.mesh = mesh_data.mesh
        self.plane = plane
        self.law = law

        self.plane_point = fem.Constant(
            self.mesh,
            np.asarray(plane.current_point, dtype=default_scalar_type),
        )
        self.plane_displacement = fem.Constant(
            self.mesh,
            np.asarray(
                plane.current_point - plane.initial_point,
                dtype=default_scalar_type,
            ),
        )
        self.plane_normal = ufl.as_vector(plane.normal.tolist())

        self.measure = create_boundary_measure(
            mesh_data,
            boundary,
            boundary_name,
        )

    def update_plane_position(self) -> None:
        """Synchronize UFL constants with the current rigid-plane position."""
        self.plane_point.value[...] = self.plane.current_point
        self.plane_displacement.value[...] = (
            self.plane.current_point - self.plane.initial_point
        )

    def virtual_work(
        self,
        displacement: fem.Function,
        deformation_gradient: Any,
        test_function: Any,
    ) -> Any:
        """Construct negative external contact virtual work.

        The normal gap and tangential relative displacement are evaluated
        in the current configuration. The contact traction is pulled back
        to the reference boundary using Nanson's formula.
        """
        reference_position = ufl.SpatialCoordinate(self.mesh)
        current_position = reference_position + displacement

        gap = normal_gap(
            current_position - self.plane_point,
            self.plane_normal,
        )

        relative_displacement = displacement - self.plane_displacement
        tangential_displacement = tangential_relative_displacement(
            relative_displacement,
            self.plane_normal,
        )

        traction = self.law.traction(
            gap,
            self.plane_normal,
            tangential_displacement,
        )

        reference_normal = ufl.FacetNormal(self.mesh)
        transformed_normal = ufl.dot(
            ufl.inv(deformation_gradient).T,
            reference_normal,
        )
        surface_jacobian = ufl.det(deformation_gradient) * ufl.sqrt(
            ufl.inner(transformed_normal, transformed_normal)
        )

        return (
            -ufl.dot(traction, test_function)
            * surface_jacobian
            * self.measure
        )
