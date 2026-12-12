"""Utilities for updating mesh geometry from displacement fields."""

from __future__ import annotations

import numpy as np
from dolfinx.fem import Function
from dolfinx.mesh import Mesh


class MeshGeometryUpdater:
    """Update and restore mesh geometry using a displacement field.

    Reference coordinates are cached at construction. Each update evaluates
    the displacement in the reference configuration and sets spatial
    coordinates to X + u(X). Repeated updates never accumulate displacement.
    """

    def __init__(self, mesh: Mesh) -> None:
        """Store the mesh and its initial reference coordinates."""
        self.mesh = mesh
        self.reference_coordinates = mesh.geometry.x.copy()

    def update(self, displacement: Function) -> None:
        """Set mesh geometry to its current spatial configuration.

        Displacement is evaluated at each geometry node using its containing
        cell. Values from cells sharing a geometry node are averaged.
        """
        if displacement.function_space.mesh is not self.mesh:
            raise ValueError("Displacement must be defined on the updated mesh.")

        # Function.eval locates points using the mesh's current geometry.
        # Restore the reference configuration before evaluating u(X).
        self.restore()
        displacement.x.scatter_forward()

        geometry_dofmap = self.mesh.geometry.dofmaps[0]
        cell_count, nodes_per_cell = geometry_dofmap.shape

        geometry_nodes = geometry_dofmap.reshape(-1)
        cells = np.repeat(
            np.arange(cell_count, dtype=np.int32),
            nodes_per_cell,
        )
        points = self.reference_coordinates[geometry_nodes]

        evaluated = displacement.eval(points, cells)

        nodal_displacement = np.zeros_like(self.reference_coordinates)
        node_counts = np.zeros(
            self.reference_coordinates.shape[0],
            dtype=np.int32,
        )

        np.add.at(nodal_displacement, geometry_nodes, evaluated)
        np.add.at(node_counts, geometry_nodes, 1)

        if np.any(node_counts == 0):
            raise RuntimeError("Some mesh geometry nodes were not evaluated.")

        nodal_displacement /= node_counts[:, None]
        self.mesh.geometry.x[:] = (
            self.reference_coordinates + nodal_displacement
        )

    def restore(self) -> None:
        """Restore the mesh's original reference coordinates."""
        self.mesh.geometry.x[:] = self.reference_coordinates
