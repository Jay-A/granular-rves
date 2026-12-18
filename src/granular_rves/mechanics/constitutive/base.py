"""Base interfaces for constitutive material models.

This module defines the common constitutive model interface and
specialized interfaces for particular classes of material behavior.
"""

from abc import ABC, abstractmethod


class ConstitutiveModel(ABC):
    """Common marker base class for constitutive material models."""


class SmallStrainElasticMaterial(ConstitutiveModel):
    """Interface for small-strain elastic constitutive models.

    The constitutive response maps infinitesimal strain to Cauchy stress.
    """

    @abstractmethod
    def stress(self, strain):
        """Evaluate Cauchy stress from infinitesimal strain."""
        raise NotImplementedError


class HyperelasticMaterial(ConstitutiveModel):
    """Interface for hyperelastic constitutive material models.

    Hyperelastic materials are described by a strain-energy density
    function of the deformation gradient. Their constitutive response
    is expressed in the reference configuration through the first
    Piola-Kirchhoff stress.
    """

    @abstractmethod
    def strain_energy(self, deformation_gradient):
        """Evaluate the strain-energy density."""
        raise NotImplementedError

    @abstractmethod
    def first_piola_kirchhoff_stress(self, deformation_gradient):
        """Evaluate the first Piola-Kirchhoff stress."""
        raise NotImplementedError
