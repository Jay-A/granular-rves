"""Tests for constitutive material interfaces."""

import pytest

from granular_rves.mechanics.constitutive.base import (
    ConstitutiveModel,
    HyperelasticMaterial,
)
from granular_rves.mechanics.constitutive.linear_elastic import LinearElastic
from granular_rves.mechanics.constitutive.neo_hookean import NeoHookean


def test_linear_elastic_implements_constitutive_model():
    """Linear elasticity implements the common constitutive interface."""
    material = LinearElastic(youngs_modulus=1.0e6, poisson_ratio=0.3)

    assert isinstance(material, ConstitutiveModel)


def test_linear_elastic_is_not_hyperelastic():
    """Small-strain linear elasticity does not implement the hyperelastic interface."""
    material = LinearElastic(youngs_modulus=1.0e6, poisson_ratio=0.3)

    assert not isinstance(material, HyperelasticMaterial)


def test_neo_hookean_implements_hyperelastic_interface():
    """Neo-Hookean elasticity implements the hyperelastic interface."""
    material = NeoHookean(youngs_modulus=1.0e6, poisson_ratio=0.3)

    assert isinstance(material, ConstitutiveModel)
    assert isinstance(material, HyperelasticMaterial)


def test_incomplete_hyperelastic_material_cannot_be_instantiated():
    """A hyperelastic material must implement both required methods."""

    class IncompleteMaterial(HyperelasticMaterial):
        pass

    with pytest.raises(TypeError):
        IncompleteMaterial()
