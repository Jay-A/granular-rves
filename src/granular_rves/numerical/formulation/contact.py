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


def _nanson_surface_jacobian(deformation_gradient: Any, mesh: Any) -> Any:
    """Return the current-to-reference surface-area Jacobian.

    Parameters
    ----------
    deformation_gradient
        Deformation gradient evaluated on the reference configuration.
    mesh
        Reference mesh defining the boundary normal.

    Returns
    -------
    Any
        The scalar surface Jacobian ``J * |F^{-T} N|``.
    """
    reference_normal = ufl.FacetNormal(mesh)
    transformed_normal = ufl.dot(
        ufl.inv(deformation_gradient).T,
        reference_normal,
    )
    return ufl.det(deformation_gradient) * ufl.sqrt(
        ufl.inner(transformed_normal, transformed_normal)
    )


class FrictionlessContactContribution:
    """Frictionless contact between a deformable boundary and a rigid plane.

    The contact traction is evaluated in the current configuration, while
    its virtual work and resultant are integrated over the reference
    boundary using Nanson's surface-area transformation.
    """

    def __init__(
        self,
        mesh_data: Any,
        boundary: Any,
        boundary_name: str,
        plane: RigidPlane,
        law: FrictionlessContact,
        participant: str | None = None,
    ) -> None:
        self.mesh_data = mesh_data
        self.mesh = mesh_data.mesh
        self.plane = plane
        self.law = law
        self.participant = participant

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

    def contact_response(
        self,
        displacement: fem.Function,
        deformation_gradient: Any,
    ) -> tuple[Any, Any]:
        """Return contact traction and current surface-area Jacobian.

        The traction acts on the deformable body and is evaluated in the
        current configuration.

        Returns
        -------
        tuple[Any, Any]
            Spatial contact traction and Nanson surface Jacobian.
        """
        reference_position = ufl.SpatialCoordinate(self.mesh)
        current_position = reference_position + displacement

        gap = normal_gap(
            current_position - self.plane_point,
            self.plane_normal,
        )
        traction = self.law.traction(gap, self.plane_normal)
        surface_jacobian = _nanson_surface_jacobian(
            deformation_gradient,
            self.mesh,
        )

        return traction, surface_jacobian

    def reaction_forms(
        self,
        displacement: fem.Function,
        deformation_gradient: Any,
    ) -> tuple[Any, ...]:
        """Return force-component forms acting on the rigid plane.

        The returned forms represent the force exerted by the deformable
        body on the rigid plane, opposite to the contact traction acting
        on the deformable body.

        Returns
        -------
        tuple[Any, ...]
            One scalar UFL form for each spatial force component.
        """
        traction, surface_jacobian = self.contact_response(
            displacement,
            deformation_gradient,
        )
        return tuple(
            -traction[i] * surface_jacobian * self.measure
            for i in range(self.mesh.geometry.dim)
        )

    def virtual_work(
        self,
        displacement: fem.Function,
        deformation_gradient: Any,
        test_function: Any,
    ) -> Any:
        """Construct the negative external contact virtual work.

        The gap and traction are evaluated in the current configuration.
        The integral is pulled back to the reference boundary using
        Nanson's area transformation.
        """
        traction, surface_jacobian = self.contact_response(
            displacement,
            deformation_gradient,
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
        participant: str | None = None,
    ) -> None:
        self.mesh_data = mesh_data
        self.mesh = mesh_data.mesh
        self.plane = plane
        self.law = law
        self.participant = participant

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

    def contact_response(
        self,
        displacement: fem.Function,
        deformation_gradient: Any,
    ) -> tuple[Any, Any]:
        """Return contact traction and current surface-area Jacobian.

        The normal gap and tangential relative displacement are evaluated
        in the current configuration.

        Returns
        -------
        tuple[Any, Any]
            Spatial contact traction and Nanson surface Jacobian.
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
        surface_jacobian = _nanson_surface_jacobian(
            deformation_gradient,
            self.mesh,
        )

        return traction, surface_jacobian

    def reaction_forms(
        self,
        displacement: fem.Function,
        deformation_gradient: Any,
    ) -> tuple[Any, ...]:
        """Return force-component forms acting on the rigid plane.

        The returned forms represent the force exerted by the deformable
        body on the rigid plane, opposite to the contact traction acting
        on the deformable body.

        Returns
        -------
        tuple[Any, ...]
            One scalar UFL form for each spatial force component.
        """
        traction, surface_jacobian = self.contact_response(
            displacement,
            deformation_gradient,
        )
        return tuple(
            -traction[i] * surface_jacobian * self.measure
            for i in range(self.mesh.geometry.dim)
        )

    def virtual_work(
        self,
        displacement: fem.Function,
        deformation_gradient: Any,
        test_function: Any,
    ) -> Any:
        """Construct negative external contact virtual work.

        The contact response is pulled back to the reference boundary
        using Nanson's formula.
        """
        traction, surface_jacobian = self.contact_response(
            displacement,
            deformation_gradient,
        )
        return (
            -ufl.dot(traction, test_function)
            * surface_jacobian
            * self.measure
        )
