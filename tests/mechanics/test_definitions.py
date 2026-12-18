from collections import UserDict
from dataclasses import FrozenInstanceError

import pytest

from granular_rves.mechanics.definitions import (
    BalanceDefinition,
    BalanceLawDefinition,
)


def test_balance_law_accepts_declaration_without_formulation():
    law = BalanceLawDefinition(formulation=None, parameters={})

    assert law.formulation is None
    assert law.parameters == {}


def test_balance_law_accepts_formulation_and_parameters():
    parameters = {"density": 1000.0}
    law = BalanceLawDefinition(
        formulation="conservative",
        parameters=parameters,
    )

    assert law.formulation == "conservative"
    assert law.parameters is parameters


def test_balance_law_accepts_general_mapping():
    parameters = UserDict({"coefficient": 2.0})
    law = BalanceLawDefinition(
        formulation=None,
        parameters=parameters,
    )

    assert law.parameters is parameters


@pytest.mark.parametrize("formulation", [1, [], {}])
def test_balance_law_rejects_non_string_formulation(formulation):
    with pytest.raises(TypeError, match="formulation"):
        BalanceLawDefinition(formulation=formulation, parameters={})


@pytest.mark.parametrize("formulation", ["", " ", "\t"])
def test_balance_law_rejects_empty_formulation(formulation):
    with pytest.raises(ValueError, match="must not be empty"):
        BalanceLawDefinition(formulation=formulation, parameters={})


@pytest.mark.parametrize("parameters", [None, [], "invalid"])
def test_balance_law_rejects_non_mapping_parameters(parameters):
    with pytest.raises(TypeError, match="parameters must be a mapping"):
        BalanceLawDefinition(formulation=None, parameters=parameters)


def test_balance_definition_accepts_empty_law_collection():
    balance = BalanceDefinition(laws={})

    assert dict(balance.laws) == {}


def test_balance_definition_accepts_multiple_laws():
    mass = BalanceLawDefinition(formulation=None, parameters={})
    momentum = BalanceLawDefinition(
        formulation="quasi_static",
        parameters={"inertia": False},
    )

    balance = BalanceDefinition(laws={"mass": mass, "momentum": momentum})

    assert list(balance.laws) == ["mass", "momentum"]
    assert balance.laws["mass"] is mass
    assert balance.laws["momentum"] is momentum


def test_balance_definition_accepts_general_mapping():
    law = BalanceLawDefinition(formulation=None, parameters={})
    laws = UserDict({"mass": law})

    balance = BalanceDefinition(laws=laws)

    assert balance.laws is laws


@pytest.mark.parametrize("laws", [None, [], "invalid"])
def test_balance_definition_rejects_non_mapping_laws(laws):
    with pytest.raises(TypeError, match="balance.laws must be a mapping"):
        BalanceDefinition(laws=laws)


@pytest.mark.parametrize(
    ("name", "message", "error"),
    [
        (1, "names must be strings", TypeError),
        ("", "must not be empty", ValueError),
        (" ", "must not be empty", ValueError),
    ],
)
def test_balance_definition_validates_law_names(name, message, error):
    law = BalanceLawDefinition(formulation=None, parameters={})

    with pytest.raises(error, match=message):
        BalanceDefinition(laws={name: law})


def test_balance_definition_rejects_invalid_law_value():
    with pytest.raises(TypeError, match="must be a BalanceLawDefinition"):
        BalanceDefinition(laws={"mass": {}})


def test_balance_definition_is_frozen():
    balance = BalanceDefinition(laws={})

    with pytest.raises(FrozenInstanceError):
        balance.laws = {"mass": BalanceLawDefinition(None, {})}
