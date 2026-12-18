"""Runtime constitutive formulations associated with physical bodies."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from granular_rves.mechanics.constitutive import (
    ConstitutiveModel,
    HyperelasticMaterial,
    LinearElastic,
    MooneyRivlin,
    NeoHookean,
    SmallStrainElasticMaterial,
)
from granular_rves.mechanics.kinematics.types import ContinuumKinematicsType
from granular_rves.runtime.body import Body, BodyKinematicType, BodyRegistry


@dataclass(frozen=True)
class BodyFormulation:
    """Constitutive formulation associated with an existing body."""

    body: Body
    kinematics_type: ContinuumKinematicsType | None
    material: ConstitutiveModel | None

    def __post_init__(self) -> None:
        if not isinstance(self.body, Body):
            raise TypeError("body must be a Body.")

        if self.body.body_kinematic_type is BodyKinematicType.RIGID:
            if self.kinematics_type is not None or self.material is not None:
                raise ValueError(
                    "Rigid body formulations cannot define continuum "
                    "kinematics or a constitutive material."
                )
            return

        if self.body.body_kinematic_type is not BodyKinematicType.LAGRANGIAN:
            raise NotImplementedError(
                "Formulations are currently supported only for rigid "
                "and Lagrangian bodies."
            )

        if not isinstance(self.kinematics_type, ContinuumKinematicsType):
            raise TypeError(
                "Deformable body formulations require a "
                "ContinuumKinematicsType."
            )

        if not isinstance(self.material, ConstitutiveModel):
            raise TypeError(
                "Deformable body formulations require a ConstitutiveModel."
            )

        if (
            self.kinematics_type is ContinuumKinematicsType.SMALL_STRAIN
            and not isinstance(self.material, SmallStrainElasticMaterial)
        ):
            raise ValueError(
                "Small-strain kinematics requires a "
                "SmallStrainElasticMaterial."
            )

        if (
            self.kinematics_type is ContinuumKinematicsType.FINITE_STRAIN
            and not isinstance(self.material, HyperelasticMaterial)
        ):
            raise ValueError(
                "Finite-strain kinematics requires a HyperelasticMaterial."
            )


class FormulationRegistry:
    """One-to-one mapping of registered bodies to their formulations."""

    def __init__(
        self,
        body_registry: BodyRegistry,
        formulations: Mapping[str, BodyFormulation],
    ) -> None:
        if not isinstance(body_registry, BodyRegistry):
            raise TypeError("body_registry must be a BodyRegistry.")

        if not isinstance(formulations, Mapping):
            raise TypeError("formulations must be a mapping.")

        self._body_registry = body_registry
        self._formulations = dict(formulations)

        expected_names = set(body_registry.bodies)
        actual_names = set(self._formulations)

        missing = expected_names - actual_names
        unknown = actual_names - expected_names

        if missing:
            raise ValueError(
                "Missing formulations for bodies: "
                + ", ".join(sorted(missing))
            )

        if unknown:
            raise ValueError(
                "Formulations reference unknown bodies: "
                + ", ".join(sorted(unknown))
            )

        for name, formulation in self._formulations.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError(
                    "Formulation registry keys must be non-empty strings."
                )

            if not isinstance(formulation, BodyFormulation):
                raise TypeError(
                    f"Registry entry {name!r} must be a BodyFormulation."
                )

            registered_body = body_registry.get_body(name)
            if formulation.body is not registered_body:
                raise ValueError(
                    f"Formulation {name!r} must reference the exact "
                    "Body instance registered under that name."
                )

    @property
    def formulations(self) -> Mapping[str, BodyFormulation]:
        """Return a copy of the formulation mapping."""
        return self._formulations.copy()

    def __len__(self) -> int:
        return len(self._formulations)

    def __iter__(self):
        return iter(self._formulations.values())

    def get_formulation(self, body_name: str) -> BodyFormulation:
        """Return a formulation by its registered body name."""
        try:
            return self._formulations[body_name]
        except KeyError:
            raise ValueError(
                f"Unknown body formulation {body_name!r}."
            ) from None


_MATERIAL_FACTORIES = {
    "linear_elastic": (LinearElastic, SmallStrainElasticMaterial),
    "neo_hookean": (NeoHookean, HyperelasticMaterial),
    "mooney_rivlin": (MooneyRivlin, HyperelasticMaterial),
}


def _create_material(
    material_type: str,
    parameters: Mapping[str, Any],
) -> ConstitutiveModel:
    """Construct a constitutive material from its declarative definition."""
    try:
        factory, expected_interface = _MATERIAL_FACTORIES[material_type]
    except KeyError:
        raise ValueError(
            f"Unsupported material type {material_type!r}. "
            f"Supported types: {', '.join(sorted(_MATERIAL_FACTORIES))}."
        ) from None

    material = factory(**parameters)

    if not isinstance(material, expected_interface):
        raise TypeError(
            f"Material {material_type!r} does not implement its "
            "required constitutive interface."
        )

    return material


def _create_body_formulation(body: Body) -> BodyFormulation:
    """Construct the formulation for one already-registered body."""
    if body.body_kinematic_type is BodyKinematicType.RIGID:
        return BodyFormulation(
            body=body,
            kinematics_type=None,
            material=None,
        )

    if body.body_kinematic_type is not BodyKinematicType.LAGRANGIAN:
        raise NotImplementedError(
            f"Formulations for body kinematic type "
            f"{body.body_kinematic_type.value!r} are not supported."
        )

    definition = body.definition

    if definition.kinematics is None:
        raise ValueError(
            f"Deformable body {body.name!r} requires a kinematics definition."
        )

    if definition.material is None:
        raise ValueError(
            f"Deformable body {body.name!r} requires a material definition."
        )

    try:
        kinematics_type = ContinuumKinematicsType(
            definition.kinematics.type
        )
    except ValueError:
        supported = ", ".join(
            item.value for item in ContinuumKinematicsType
        )
        raise ValueError(
            f"Unsupported continuum kinematics "
            f"{definition.kinematics.type!r} for body {body.name!r}. "
            f"Supported types: {supported}."
        ) from None

    if definition.kinematics.parameters:
        raise ValueError(
            f"Unsupported parameters for kinematics "
            f"{kinematics_type.value!r} on body {body.name!r}: "
            + ", ".join(sorted(definition.kinematics.parameters))
        )

    material = _create_material(
        definition.material.type,
        definition.material.parameters,
    )

    return BodyFormulation(
        body=body,
        kinematics_type=kinematics_type,
        material=material,
    )


def create_formulation_registry(
    body_registry: BodyRegistry,
) -> FormulationRegistry:
    """Construct one constitutive formulation for every registered body."""
    if not isinstance(body_registry, BodyRegistry):
        raise TypeError("body_registry must be a BodyRegistry.")

    formulations = {
        body.name: _create_body_formulation(body)
        for body in body_registry
    }

    return FormulationRegistry(body_registry, formulations)
