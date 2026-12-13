"""Declarative definitions of mechanics models."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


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
class KinematicsDefinition:
    """Declarative description of the kinematics model."""

    type: str
    parameters: Mapping[str, Any]

    def __post_init__(self) -> None:
        _validate_typed_parameters(
            self.type, self.parameters, label="kinematics"
        )


@dataclass(frozen=True)
class MaterialDefinition:
    """Declarative description of a body's constitutive material model."""

    type: str
    parameters: Mapping[str, Any]

    def __post_init__(self) -> None:
        _validate_typed_parameters(
            self.type, self.parameters, label="material"
        )


@dataclass(frozen=True)
class BalanceDefinition:
    """Declarative description of the balance-law model."""

    type: str
    parameters: Mapping[str, Any]

    def __post_init__(self) -> None:
        _validate_typed_parameters(
            self.type, self.parameters, label="balance"
        )


@dataclass(frozen=True)
class MechanicsDefinition:
    """Problem-level kinematics and balance-law definitions.

    Constitutive material models belong to individual deformable bodies.
    """

    kinematics: KinematicsDefinition
    balance: BalanceDefinition
