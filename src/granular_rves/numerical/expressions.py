"""Utilities for evaluating UFL expressions with DOLFINx."""

import numpy as np
import ufl
from mpi4py import MPI
from dolfinx import default_scalar_type, fem, jit
from dolfinx.fem import function as fem_function


def create_compatible_expression(
    expression: ufl.core.expr.Expr,
    points: np.ndarray,
    comm: MPI.Comm,
) -> fem.Expression:
    """Construct a DOLFINx Expression with a compatible UFCx pointer.

    DOLFINx 0.11's Python wrapper passes a CFFI pointer to a compiled
    factory whose binding expects an integer. This constructor mirrors
    the DOLFINx wrapper while explicitly converting that pointer.

    Parameters
    ----------
    expression
        UFL expression to evaluate. It must not contain arguments.
    points
        Reference-cell evaluation points.
    comm
        MPI communicator used for JIT compilation.

    Returns
    -------
    dolfinx.fem.Expression
        Compiled expression ready for evaluation on mesh cells.

    Notes
    -----
    This compatibility path currently supports float64 scalar types only.
    """
    dtype = np.dtype(getattr(expression, "dtype", default_scalar_type))
    if dtype != np.dtype(np.float64):
        raise NotImplementedError(
            "The local Expression compatibility path currently supports "
            "float64 scalar types only"
        )

    num_points = points.shape[0]
    reference_points = np.reshape(points, (num_points, -1))

    form_compiler_options = {"scalar_type": dtype}
    ufcx_expression, module, code = jit.ffcx_jit(
        comm,
        (expression, reference_points),
        form_compiler_options=form_compiler_options,
    )

    original_coefficients = ufl.algorithms.extract_coefficients(expression)
    coefficients = [
        original_coefficients[
            ufcx_expression.original_coefficient_positions[i]
        ]._cpp_object
        for i in range(ufcx_expression.num_coefficients)
    ]

    ufl_constants = ufl.algorithms.analysis.extract_constants(expression)
    constants = [constant._cpp_object for constant in ufl_constants]

    arguments = ufl.algorithms.extract_arguments(expression)
    if arguments:
        raise NotImplementedError(
            "Expressions must not contain arguments"
        )

    ffi = module.ffi
    expression_pointer = int(
        ffi.cast("uintptr_t", ffi.addressof(ufcx_expression))
    )

    cpp_expression = fem_function._cpp.fem.create_expression_float64(
        expression_pointer,
        coefficients,
        constants,
        [],
        None,
    )

    result = object.__new__(fem.Expression)
    result._ufcx_expression = ufcx_expression
    result._ufl_expression = expression
    result._code = code
    result._argument_space = None
    result._cpp_object = cpp_expression

    return result
