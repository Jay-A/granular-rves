"""Tests for the finite-strain hyperelasticity formulation."""

from mpi4py import MPI
from dolfinx import fem, mesh
import ufl

from granular_rves.mechanics.constitutive.base import HyperelasticMaterial
from granular_rves.mechanics.constitutive.neo_hookean import NeoHookean
from granular_rves.mechanics.kinematics.finite_strain import (
    FiniteStrainKinematics,
)
from granular_rves.numerical.formulation.hyperelasticity import (
    HyperelasticityFormulation,
)


class AlternativeHyperelasticMaterial(HyperelasticMaterial):
    """Simple alternative material used to test interface compatibility."""

    def strain_energy(self, deformation_gradient):
        return 0.5 * ufl.inner(
            deformation_gradient - ufl.Identity(2),
            deformation_gradient - ufl.Identity(2),
        )

    def first_piola_kirchhoff_stress(self, deformation_gradient):
        return deformation_gradient - ufl.Identity(2)


def create_test_problem(constitutive=None):
    """Create a minimal hyperelastic finite-element problem."""
    domain = mesh.create_unit_square(MPI.COMM_SELF, 2, 2)

    mesh_data = type("MeshData", (), {"mesh": domain})()

    if constitutive is None:
        constitutive = NeoHookean(
            youngs_modulus=1.0e6,
            poisson_ratio=0.3,
        )

    formulation = HyperelasticityFormulation(
        mesh_data=mesh_data,
        kinematics=FiniteStrainKinematics(),
        constitutive=constitutive,
    )

    displacement = fem.Function(formulation.function_space)

    return formulation, displacement


def test_hyperelasticity_formulation_accepts_neo_hookean():
    """The formulation should accept the existing Neo-Hookean model."""
    formulation, _ = create_test_problem()

    assert isinstance(formulation.constitutive, HyperelasticMaterial)


def test_hyperelasticity_formulation_accepts_alternative_material():
    """The formulation should depend on the material interface."""
    material = AlternativeHyperelasticMaterial()
    formulation, _ = create_test_problem(material)

    assert formulation.constitutive is material


def test_residual_form_is_valid_ufl_form():
    """The nonlinear residual should be a valid UFL linear form."""
    formulation, displacement = create_test_problem()

    residual = formulation.residual_form(displacement)

    assert isinstance(residual, ufl.Form)
    assert len(residual.arguments()) == 1
    assert residual.arguments()[0].number() == 0


def test_jacobian_form_is_valid_ufl_form():
    """The consistent tangent should be a valid UFL bilinear form."""
    formulation, displacement = create_test_problem()

    jacobian = formulation.jacobian_form(displacement)

    assert isinstance(jacobian, ufl.Form)
    assert len(jacobian.arguments()) == 2
    assert {argument.number() for argument in jacobian.arguments()} == {0, 1}


def test_jacobian_retains_displacement_state():
    """The Jacobian should retain dependence on the current displacement."""
    formulation, displacement = create_test_problem()

    jacobian = formulation.jacobian_form(displacement)

    assert displacement in jacobian.coefficients()
