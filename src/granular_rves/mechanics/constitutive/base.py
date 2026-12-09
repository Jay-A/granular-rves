"""Base interfaces for constitutive material models.

This module defines the common constitutive model interface and specialized
interfaces for particular classes of material behavior.
"""

from abc import ABC, abstractmethod


class ConstitutiveModel(ABC):
    """Common base class for constitutive material models.

    This class provides a common type for material models without imposing
    a particular kinematic description, stress measure, or constitutive
    integration algorithm.

    Specialized constitutive interfaces should define the methods required
    by their respective material families.

    Notes
    -----
    This is a marker base class. It intentionally does not prescribe a
    universal stress-response method because different material families
    may use different kinematic measures, stress measures, and state
    evolution procedures.
    """


class HyperelasticMaterial(ConstitutiveModel):
    """Interface for hyperelastic constitutive material models.

    Hyperelastic materials are described by a strain-energy density
    function of the deformation gradient.

    The constitutive response is expressed in the reference configuration
    through the first Piola-Kirchhoff stress.

    Notes
    -----
    Implementations are expected to provide symbolic-compatible operations
    when used with UFL-based finite-element formulations.

    The deformation gradient is defined as

    .. math::

        \\mathbf{F} = \\mathbf{I} + \\operatorname{Grad}_X \\mathbf{u}

    and the first Piola-Kirchhoff stress is work-conjugate to the
    deformation gradient.
    """

    @abstractmethod
    def strain_energy(self, deformation_gradient):
        """Evaluate the strain-energy density.

        Parameters
        ----------
        deformation_gradient
            Deformation gradient :math:`\\mathbf{F}`.

        Returns
        -------
        ufl.core.expr.Expr
            Strain-energy density per unit reference volume.
        """
        raise NotImplementedError

    @abstractmethod
    def first_piola_kirchhoff_stress(self, deformation_gradient):
        """Evaluate the first Piola-Kirchhoff stress.

        Parameters
        ----------
        deformation_gradient
            Deformation gradient :math:`\\mathbf{F}`.

        Returns
        -------
        ufl.core.expr.Expr
            First Piola-Kirchhoff stress tensor :math:`\\mathbf{P}`.
        """
        raise NotImplementedError
