"""Declarative definitions of simulation problems.

These definitions describe a simulation independently of numerical
discretization and solver implementation. They do not construct meshes,
UFL forms, boundary measures, PETSc objects, or numerical solvers.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from granular_rves.common.validation import ValidationResult
from granular_rves.mechanics.definitions import (
    BalanceDefinition,
    KinematicsDefinition,
    MechanicsDefinition,
    MaterialDefinition,
)
from granular_rves.mechanics.rigid_body import RigidBodyConstraintMode
from granular_rves.problem.geometry.definition import GeometryDefinition


def _validate_typed_parameters(
    type_name: str,
    parameters: Mapping[str, Any],
    *,
    label: str,
) -> None:
    if not isinstance(type_name, str):
        raise TypeError(f"{label}.type must be a string.")
    if not type_name.strip():
        raise ValueError(f"{label}.type must not be empty.")
    if not isinstance(parameters, Mapping):
        raise TypeError(f"{label}.parameters must be a mapping.")


@dataclass(frozen=True)
class DiscretizationDefinition:
    """Numerical representation and discretization settings for a body."""

    type: str
    parameters: Mapping[str, Any]

    def __post_init__(self) -> None:
        _validate_typed_parameters(
            self.type, self.parameters, label="discretization"
        )


@dataclass(frozen=True)
class MotionDefinition:
    """Motion specification for a body."""

    type: str
    parameters: Mapping[str, Any]

    def __post_init__(self) -> None:
        _validate_typed_parameters(
            self.type, self.parameters, label="motion"
        )


@dataclass(frozen=True)
class MassPropertiesDefinition:
    """Mass and inertia properties for a body."""

    type: str
    parameters: Mapping[str, Any]

    def __post_init__(self) -> None:
        _validate_typed_parameters(
            self.type, self.parameters, label="mass_properties"
        )


@dataclass(frozen=True)
class BodyDefinition:
    """Composition of the physical and numerical definitions of a body."""

    type: str
    geometry: GeometryDefinition
    discretization: DiscretizationDefinition | None = None
    material: MaterialDefinition | None = None
    kinematics: KinematicsDefinition | None = None
    motion: MotionDefinition | None = None
    mass_properties: MassPropertiesDefinition | None = None

    def __post_init__(self) -> None:
        if self.type not in {"deformable", "rigid"}:
            raise ValueError(
                "body.type must be either 'deformable' or 'rigid'."
            )
        if not isinstance(self.geometry, GeometryDefinition):
            raise TypeError("body.geometry must be a GeometryDefinition.")

        if self.type == "deformable":
            if self.discretization is None:
                raise ValueError(
                    "A deformable body requires a discretization."
                )
            if self.material is None:
                raise ValueError("A deformable body requires a material.")
            if self.kinematics is None:
                raise ValueError(
                    "A deformable body requires a kinematics definition."
                )
            if not isinstance(self.kinematics, KinematicsDefinition):
                raise TypeError(
                    "body.kinematics must be a KinematicsDefinition."
                )

        if self.type == "rigid":
            if self.material is not None:
                raise ValueError("A rigid body cannot define a material.")
            if self.kinematics is not None:
                raise ValueError(
                    "A rigid body cannot define continuum kinematics."
                )

@dataclass(frozen=True)
class NonlinearSolverDefinition:
    """Definition of nonlinear solver settings."""

    method: str = "newton"
    maximum_iterations: int = 25
    relative_tolerance: float = 1.0e-8
    absolute_tolerance: float = 1.0e-10
    line_search: str = "none"
    check_deformation: bool = False
    deformation_quadrature_degree: int = 4
    load_factor_increment: float = 0.1


@dataclass(frozen=True)
class SolverDefinition:
    """Definition of numerical solver settings."""

    nonlinear: NonlinearSolverDefinition = field(
        default_factory=NonlinearSolverDefinition
    )


@dataclass(frozen=True)
class BoundaryConditionDefinition:
    """Definition of a condition on a body's exterior boundary or named region."""

    body: str
    region: str | None
    type: str
    parameters: Mapping[str, Any]

    def __post_init__(self) -> None:
        if not isinstance(self.body, str):
            raise TypeError("boundary condition body must be a string.")
        if not self.body.strip():
            raise ValueError("boundary condition body must not be empty.")

        if self.region is not None:
            if not isinstance(self.region, str):
                raise TypeError(
                    "boundary condition region must be a string or None."
                )
            if not self.region.strip():
                raise ValueError(
                    "boundary condition region must not be empty."
                )

        _validate_typed_parameters(
            self.type,
            self.parameters,
            label="boundary condition",
        )


@dataclass(frozen=True)
class ContactPairDefinition:
    """Definition of a contact interaction between two participants."""

    participants: tuple[str, str]
    law: Mapping[str, Any]
    name: str | None = None


@dataclass(frozen=True)
class ContactDefinition:
    """Collection of configured contact interaction pairs."""

    pairs: tuple[ContactPairDefinition, ...]


@dataclass(frozen=True)
class LoadingDefinition:
    """Definition of applied loading."""

    type: str
    component: str
    value: float
    body: str | None = None
    region: str | None = None
    driver: str | None = None

    def __post_init__(self) -> None:
        has_body_region = self.body is not None and self.region is not None
        has_partial_target = (self.body is None) != (self.region is None)

        if has_partial_target:
            raise ValueError(
                "Loading body and region must either both be specified "
                "or both be omitted."
            )

        if has_body_region == (self.driver is not None):
            raise ValueError(
                "Specify exactly one loading target: body/region or driver."
            )


@dataclass(frozen=True)
class ReactionDefinition:
    """Definition of a physical participant reaction measurement."""

    name: str
    participant: str
    component: str


@dataclass(frozen=True)
class ParaViewOutputDefinition:
    """Definition of the ParaView output workflow."""

    enabled: bool
    fields: tuple[str, ...]


@dataclass(frozen=True)
class OutputDefinition:
    """Definition of simulation output."""

    directory: str
    paraview: ParaViewOutputDefinition
    reaction_history: bool = False
    reactions: tuple[ReactionDefinition, ...] = ()


@dataclass(frozen=True)
class RigidBodyConstraintDefinition:
    """Definition of rigid-body constraint modes for a deformable body."""

    reference_body: str | None = None
    reference_region: str | None = None
    translation_x: RigidBodyConstraintMode = (
        RigidBodyConstraintMode.UNCONSTRAINED
    )
    translation_y: RigidBodyConstraintMode = (
        RigidBodyConstraintMode.UNCONSTRAINED
    )
    translation_z: RigidBodyConstraintMode = (
        RigidBodyConstraintMode.UNCONSTRAINED
    )
    rotation_x: RigidBodyConstraintMode = (
        RigidBodyConstraintMode.UNCONSTRAINED
    )
    rotation_y: RigidBodyConstraintMode = (
        RigidBodyConstraintMode.UNCONSTRAINED
    )
    rotation_z: RigidBodyConstraintMode = (
        RigidBodyConstraintMode.UNCONSTRAINED
    )

    def __post_init__(self) -> None:
        if (self.reference_body is None) != (self.reference_region is None):
            raise ValueError(
                "Constraint reference_body and reference_region must "
                "either both be specified or both be omitted."
            )


@dataclass(frozen=True)
class ProblemDefinition:
    """Complete declarative definition of a simulation problem."""

    name: str
    analysis: str
    bodies: Mapping[str, BodyDefinition]
    mechanics: MechanicsDefinition
    boundary_conditions: tuple[BoundaryConditionDefinition, ...] = ()
    constraints: RigidBodyConstraintDefinition = field(
        default_factory=RigidBodyConstraintDefinition
    )
    loading: LoadingDefinition | None = None
    output: OutputDefinition | None = None
    solver: SolverDefinition = field(default_factory=SolverDefinition)
    contact: ContactDefinition | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.bodies, Mapping):
            raise TypeError("bodies must be a mapping.")

        for name, body in self.bodies.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError("Body names must be non-empty strings.")
            if not isinstance(body, BodyDefinition):
                raise TypeError(
                    f"Body {name!r} must be a BodyDefinition."
                )

        if not isinstance(self.boundary_conditions, tuple):
            raise TypeError("boundary_conditions must be a tuple.")

        for condition in self.boundary_conditions:
            if not isinstance(condition, BoundaryConditionDefinition):
                raise TypeError(
                    "Each boundary condition must be a "
                    "BoundaryConditionDefinition."
                )

    def validate(self) -> ValidationResult:
        """Validate problem-level consistency and simulation readiness."""

        result = ValidationResult()
        category = result.add_category("Problem Definition")

        if not isinstance(self.name, str) or not self.name.strip():
            message = "Problem name must be a non-empty string."
            category.errors.append(message)
            result.errors.append(message)

        if not isinstance(self.analysis, str) or not self.analysis.strip():
            message = "Analysis type must be a non-empty string."
            category.errors.append(message)
            result.errors.append(message)

        if not self.bodies:
            message = "Problem must define at least one body."
            category.errors.append(message)
            result.errors.append(message)

        for condition in self.boundary_conditions:
            if condition.body not in self.bodies:
                message = (
                    f"Boundary condition references undefined body "
                    f"{condition.body!r}."
                )
                category.errors.append(message)
                result.errors.append(message)

        if self.loading is not None and self.loading.body is not None:
            if self.loading.body not in self.bodies:
                message = (
                    f"Loading references undefined body "
                    f"{self.loading.body!r}."
                )
                category.errors.append(message)
                result.errors.append(message)

        return result
