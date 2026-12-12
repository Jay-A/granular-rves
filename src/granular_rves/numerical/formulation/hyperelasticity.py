"""Finite-element formulation of finite-strain hyperelasticity."""

from __future__ import annotations

from typing import Any

import ufl
from dolfinx import fem

from granular_rves.mechanics.constitutive.base import HyperelasticMaterial
from granular_rves.numerical.formulation.linearization import ConsistentTangent


class HyperelasticityFormulation:
    """Total Lagrangian finite-element formulation of hyperelasticity.

    This formulation couples a finite-strain kinematics model and a
    hyperelastic constitutive material to construct the nonlinear
    equilibrium residual and its consistent tangent.

    The formulation is expressed in the reference configuration.

    The nonlinear equilibrium problem is represented by

    .. math::

        R(\\mathbf{u}; \\mathbf{v}) = 0,

    where the internal virtual work is

    .. math::

        \\int_{\\Omega_0}
        \\mathbf{P}(\\mathbf{F}):
        \\operatorname{Grad}_X \\mathbf{v}
        \\,\\mathrm{d}V,

    and the external virtual work is represented by the linear form
    returned by :meth:`linear_form`.

    The deformation gradient and first Piola-Kirchhoff stress are

    .. math::

        \\mathbf{F} = \\mathbf{I} +
        \\operatorname{Grad}_X \\mathbf{u},

    .. math::

        \\mathbf{P} =
        \\frac{\\partial \\Psi}{\\partial \\mathbf{F}}.

    Parameters
    ----------
    mesh_data
        DOLFINx ``MeshData`` returned by the mesh-generation layer.
        The object must provide a ``mesh`` attribute containing the
        computational DOLFINx mesh.
    kinematics
        Finite-strain kinematics model providing the deformation
        gradient.
    constitutive
        Hyperelastic material implementing the
        :class:`~granular_rves.mechanics.constitutive.base.HyperelasticMaterial`
        interface.

    Notes
    -----
    This class constructs the finite-element function space and UFL
    variational forms. It does not construct or apply boundary conditions,
    assemble PETSc matrices or vectors, or solve the nonlinear algebraic
    system.

    The formulation uses the first Piola-Kirchhoff stress and reference
    configuration gradients, making it a Total Lagrangian formulation.

    The constitutive response must be compatible with UFL symbolic
    differentiation for the automatically generated consistent tangent.
    Admissibility of the deformation, including positive Jacobian
    determinant, must be maintained by the nonlinear solution procedure.
    """

    def __init__(
        self,
        mesh_data: Any,
        kinematics: Any,
        constitutive: HyperelasticMaterial,
    ) -> None:
        """Initialize the hyperelastic finite-element formulation.

        Parameters
        ----------
        mesh_data
            DOLFINx ``MeshData`` containing the computational mesh.
        kinematics
            Finite-strain kinematics model.
        constitutive
            Hyperelastic constitutive material model.
        """
        self.mesh_data = mesh_data
        self.mesh = mesh_data.mesh
        self.kinematics = kinematics
        self.constitutive = constitutive
        self.contact_contributions: list[Any] = []

        self.function_space = fem.functionspace(
            self.mesh,
            ("Lagrange", 1, (self.mesh.geometry.dim,)),
        )

    def residual_form(
        self,
        displacement: fem.Function,
    ) -> Any:
        """Construct the nonlinear equilibrium residual.

        The residual is defined as internal virtual work minus external
        virtual work:

        .. math::

            R(\\mathbf{u}; \\mathbf{v}) =
            \\int_{\\Omega_0}
            \\mathbf{P}(\\mathbf{F}):
            \\operatorname{Grad}_X \\mathbf{v}
            \\,\\mathrm{d}V
            - L_0(\\mathbf{v}).

        Parameters
        ----------
        displacement
            Current displacement field at which the residual is evaluated.

        Returns
        -------
        Any
            UFL linear form representing the nonlinear equilibrium
            residual.
        """
        test_function = ufl.TestFunction(self.function_space)

        deformation_gradient = (
            self.kinematics.deformation_gradient(displacement)
        )

        first_piola_stress = (
            self.constitutive.first_piola_kirchhoff_stress(
                deformation_gradient
            )
        )

        displacement_gradient = ufl.grad(test_function)

        internal_virtual_work = ufl.inner(
            first_piola_stress,
            displacement_gradient,
        ) * ufl.dx(domain=self.mesh)

        residual = internal_virtual_work - self.linear_form()

        for contribution in self.contact_contributions:
            residual += contribution.virtual_work(
                displacement=displacement,
                deformation_gradient=deformation_gradient,
                test_function=test_function,
            )

        return residual

    def add_contact_contribution(self, contribution: Any) -> None:
        """Add a variational contact contribution to the formulation."""
        self.contact_contributions.append(contribution)

    def update_contact_positions(self) -> None:
        """Synchronize contact geometry with its prescribed rigid planes."""
        for contribution in self.contact_contributions:
            contribution.update_plane_position()

    def jacobian_form(
        self,
        displacement: fem.Function,
    ) -> Any:
        """Construct the consistent tangent form.

        The Jacobian is obtained by differentiating the complete nonlinear
        residual with respect to the displacement field:

        .. math::

            K_T(\\mathbf{u}) =
            D_{\\mathbf{u}} R(\\mathbf{u}).

        UFL automatic differentiation captures the material and geometric
        contributions implied by the supplied constitutive response and
        kinematics.

        Parameters
        ----------
        displacement
            Current displacement field about which the residual is
            linearized.

        Returns
        -------
        Any
            UFL bilinear form representing the consistent tangent operator.
        """
        residual = self.residual_form(displacement)

        tangent = ConsistentTangent(
            residual=residual,
            state=displacement,
        )

        return tangent.form()

    def linear_form(self) -> Any:
        """Construct the external virtual-work form.

        The current MVP does not represent body forces or prescribed
        tractions. Consequently, this method returns a zero external
        virtual-work form.

        Returns
        -------
        Any
            UFL linear form representing external virtual work.

        Notes
        -----
        Prescribed displacements are applied through the numerical
        boundary layer rather than represented in this form.
        """
        test_function = ufl.TestFunction(self.function_space)

        zero = ufl.as_vector(
            [ufl.zero() for _ in range(self.mesh.geometry.dim)]
        )

        return ufl.inner(
            zero,
            test_function,
        ) * ufl.dx(domain=self.mesh)
