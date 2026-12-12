"""Registry of canonical mechanics fields available for ParaView output."""

from granular_rves.mechanics.kinematics.deformation import (
    deformation_gradient,
    jacobian,
)
from granular_rves.mechanics.kinematics.small_strain import infinitesimal_strain
from granular_rves.mechanics.kinematics.strains import green_lagrange_strain
from granular_rves.mechanics.stress import (
    cauchy_stress,
    second_piola_kirchhoff_stress,
    von_mises_stress,
)

CELL_FIELD_NAMES = frozenset(
    {
        "deformation_gradient",
        "jacobian",
        "infinitesimal_strain",
        "green_lagrange_strain",
        "cauchy_stress",
        "von_mises_stress",
    }
)


def create_cell_field_expressions(
    displacement,
    constitutive,
    fields,
):
    """Build UFL expressions for the requested cell-associated fields.

    Kinematic fields are derived from the displacement. Stress fields
    use either the small-strain or finite-strain constitutive interface.
    """
    requested = set(fields)
    unknown = requested - CELL_FIELD_NAMES
    if unknown:
        names = ", ".join(sorted(unknown))
        raise ValueError(f"Unsupported cell field(s): {names}.")

    expressions = {}

    if "infinitesimal_strain" in requested:
        epsilon = infinitesimal_strain(displacement)
        expressions["infinitesimal_strain"] = epsilon
    else:
        epsilon = None

    finite_strain_fields = {
        "deformation_gradient",
        "jacobian",
        "green_lagrange_strain",
    }

    if requested & finite_strain_fields:
        F = deformation_gradient(displacement)

        if "deformation_gradient" in requested:
            expressions["deformation_gradient"] = F

        if "jacobian" in requested:
            expressions["jacobian"] = jacobian(F)

        if "green_lagrange_strain" in requested:
            expressions["green_lagrange_strain"] = green_lagrange_strain(F)

    stress_fields = requested & {"cauchy_stress", "von_mises_stress"}

    if stress_fields:
        if constitutive is None:
            raise ValueError("Stress output requires a constitutive model.")

        first_piola_method = getattr(
            constitutive,
            "first_piola_kirchhoff_stress",
            None,
        )
        small_strain_method = getattr(constitutive, "stress", None)

        if callable(first_piola_method):
            F = deformation_gradient(displacement)
            P = first_piola_method(F)
            S = second_piola_kirchhoff_stress(F, P)
            sigma = cauchy_stress(F, S)

        elif callable(small_strain_method):
            if epsilon is None:
                epsilon = infinitesimal_strain(displacement)
            sigma = small_strain_method(epsilon)

        else:
            raise ValueError(
                "Stress output requires a constitutive model providing "
                "either first_piola_kirchhoff_stress or stress."
            )

        if "cauchy_stress" in requested:
            expressions["cauchy_stress"] = sigma

        if "von_mises_stress" in requested:
            expressions["von_mises_stress"] = von_mises_stress(sigma)

    return expressions
