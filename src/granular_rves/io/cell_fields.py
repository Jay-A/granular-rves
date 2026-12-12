"""Utilities for evaluating cell-average finite-element fields."""

from __future__ import annotations

from typing import Any

import basix
import numpy as np
import ufl
from dolfinx import fem

from granular_rves.numerical.expressions import create_compatible_expression


class CellAverageField:
    """Evaluate a UFL expression and store its cell averages in DG0.

    The quadrature expression and DG0 function space are created once.
    Calling :meth:`update` reevaluates the expression using its current
    coefficient values and refreshes the cell averages.
    """

    def __init__(
        self,
        mesh: Any,
        expression: ufl.core.expr.Expr,
        name: str,
        quadrature_degree: int = 2,
    ) -> None:
        if quadrature_degree < 1:
            raise ValueError("quadrature_degree must be at least 1.")

        self.mesh = mesh
        self.name = name

        points, self.weights = basix.make_quadrature(
            mesh.basix_cell(),
            degree=quadrature_degree,
        )
        self.expression_evaluator = create_compatible_expression(
            expression,
            points,
            mesh.comm,
        )

        value_shape = expression.ufl_shape
        element = (
            ("DG", 0)
            if not value_shape
            else ("DG", 0, value_shape)
        )
        function_space = fem.functionspace(mesh, element)
        self.function = fem.Function(function_space, name=name)

        self.cell_count = mesh.topology.index_map(mesh.topology.dim).size_local
        self.owned_cells = np.arange(self.cell_count, dtype=np.int32)
        self.weights_normalized = self.weights / np.sum(self.weights)

    def update(self) -> fem.Function:
        """Reevaluate the expression and update the DG0 cell averages."""
        values = self.expression_evaluator.eval(
            self.mesh,
            self.owned_cells,
        )
        values = values.reshape(
            (
                self.cell_count,
                len(self.weights),
                *self.function.ufl_shape,
            )
        )

        average_values = np.tensordot(
            values,
            self.weights_normalized,
            axes=(1, 0),
        )

        dofmap = self.function.function_space.dofmap
        block_size = dofmap.bs

        for cell in self.owned_cells:
            cell_dofs = dofmap.cell_dofs(cell)
            if len(cell_dofs) != 1:
                raise RuntimeError("DG0 must have exactly one DOF per cell.")

            dof = cell_dofs[0]
            self.function.x.array[
                dof * block_size : (dof + 1) * block_size
            ] = np.asarray(average_values[cell]).reshape(-1)

        self.function.x.scatter_forward()
        return self.function


def create_cell_average_function(
    mesh: Any,
    expression: ufl.core.expr.Expr,
    name: str,
    quadrature_degree: int = 2,
) -> fem.Function:
    """Create and evaluate a DG0 function containing cell averages."""
    field = CellAverageField(
        mesh=mesh,
        expression=expression,
        name=name,
        quadrature_degree=quadrature_degree,
    )
    return field.update()
