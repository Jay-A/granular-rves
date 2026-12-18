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
    """Declarative description of a body's continuum kinematics."""

    type: str
    parameters: Mapping[str, Any]

    def __post_init__(self) -> None:
        _validate_typed_parameters(
            self.type,
            self.parameters,
            label="kinematics",
        )


@dataclass(frozen=True)
class MaterialDefinition:
    """Declarative description of a body's constitutive material model."""

    type: str
    parameters: Mapping[str, Any]

    def __post_init__(self) -> None:
        _validate_typed_parameters(
            self.type,
            self.parameters,
            label="material",
        )


@dataclass(frozen=True)
class BalanceLawDefinition:
    """Declarative description of one problem-level balance law."""

    formulation: str | None
    parameters: Mapping[str, Any]

    def __post_init__(self) -> None:
        if self.formulation is not None:
            if not isinstance(self.formulation, str):
                raise TypeError("balance formulation must be a string or None.")
            if not self.formulation.strip():
                raise ValueError("balance formulation must not be empty.")

        if not isinstance(self.parameters, Mapping):
            raise TypeError("balance parameters must be a mapping.")


@dataclass(frozen=True)
class BalanceDefinition:
    """Collection of problem-level balance laws."""

    laws: Mapping[str, BalanceLawDefinition]

    def __post_init__(self) -> None:
        if not isinstance(self.laws, Mapping):
            raise TypeError("balance.laws must be a mapping.")

        for name, law in self.laws.items():
            if not isinstance(name, str):
                raise TypeError("Balance law names must be strings.")
            if not name.strip():
                raise ValueError("Balance law names must not be empty.")
            if not isinstance(law, BalanceLawDefinition):
                raise TypeError(
                    f"Balance law '{name}' must be a BalanceLawDefinition."
                )


@dataclass(frozen=True)
class MechanicsDefinition:
    """Problem-level mechanics definitions."""

    balance: BalanceDefinition
