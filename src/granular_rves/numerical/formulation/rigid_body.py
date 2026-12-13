"""Variational constraints for rigid-body reference motions."""

from __future__ import annotations

from typing import Any

from mpi4py import MPI
import ufl
from dolfinx import fem

from granular_rves.mechanics.rigid_body import RigidBodyConstraintMode


class RigidBodyFormulation:
    """Construct variational constraints for rigid-body reference modes.

    The rotational constraints are evaluated relative to the
    surface-area centroid of the reference region.
    """

    def __init__(
        self,
        function_space: Any,
        reference_measure: Any,
    ) -> None:
        """Initialize the rigid-body variational formulation."""
        self.function_space = function_space
        self.reference_measure = reference_measure
        self.reference_point = self._compute_reference_point()

    def _compute_reference_point(self) -> tuple[float, float, float]:
        """Compute the global surface-area centroid of the reference region."""
        mesh = self.function_space.mesh
        coordinates = ufl.SpatialCoordinate(mesh)

        local_measure = fem.assemble_scalar(
            fem.form(1.0 * self.reference_measure)
        )
        local_moments = [
            fem.assemble_scalar(
                fem.form(coordinates[i] * self.reference_measure)
            )
            for i in range(3)
        ]

        measure = mesh.comm.allreduce(local_measure, op=MPI.SUM)
        if measure <= 0.0:
            raise ValueError(
                "The rigid-body reference region must have positive measure."
            )

        moments = [
            mesh.comm.allreduce(moment, op=MPI.SUM)
            for moment in local_moments
        ]

        return tuple(float(moment / measure) for moment in moments)

    def translation_x(self) -> Any:
        """Construct the zero-mean x-translation functional."""
        displacement = ufl.TrialFunction(self.function_space)
        return displacement[0] * self.reference_measure

    def translation_y(self) -> Any:
        """Construct the zero-mean y-translation functional."""
        displacement = ufl.TrialFunction(self.function_space)
        return displacement[1] * self.reference_measure

    def translation_z(self) -> Any:
        """Construct the zero-mean z-translation functional."""
        displacement = ufl.TrialFunction(self.function_space)
        return displacement[2] * self.reference_measure

    def rotation_x(self) -> Any:
        """Construct the zero-mean x-rotation functional."""
        displacement = ufl.TrialFunction(self.function_space)
        coordinates = ufl.SpatialCoordinate(self.function_space.mesh)
        x, y, z = (
            coordinates[i] - self.reference_point[i]
            for i in range(3)
        )
        return (y * displacement[2] - z * displacement[1]) * (
            self.reference_measure
        )

    def rotation_y(self) -> Any:
        """Construct the zero-mean y-rotation functional."""
        displacement = ufl.TrialFunction(self.function_space)
        coordinates = ufl.SpatialCoordinate(self.function_space.mesh)
        x, y, z = (
            coordinates[i] - self.reference_point[i]
            for i in range(3)
        )
        return (z * displacement[0] - x * displacement[2]) * (
            self.reference_measure
        )

    def rotation_z(self) -> Any:
        """Construct the zero-mean z-rotation functional."""
        displacement = ufl.TrialFunction(self.function_space)
        coordinates = ufl.SpatialCoordinate(self.function_space.mesh)
        x, y, z = (
            coordinates[i] - self.reference_point[i]
            for i in range(3)
        )
        return (x * displacement[1] - y * displacement[0]) * (
            self.reference_measure
        )

    def constraints(self, definition: Any) -> list[Any]:
        """Construct the active variational rigid-body constraints."""
        functionals = []

        modes = (
            (definition.translation_x, self.translation_x),
            (definition.translation_y, self.translation_y),
            (definition.translation_z, self.translation_z),
            (definition.rotation_x, self.rotation_x),
            (definition.rotation_y, self.rotation_y),
            (definition.rotation_z, self.rotation_z),
        )

        for mode, functional in modes:
            if mode is RigidBodyConstraintMode.MEAN_ZERO:
                functionals.append(functional())

        return functionals
