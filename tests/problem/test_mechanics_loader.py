import pytest

from granular_rves.mechanics.definitions import (
    BalanceLawDefinition,
    MechanicsDefinition,
)
from granular_rves.problem.loader import _build_mechanics


def test_build_mechanics_accepts_all_declared_balance_laws():
    mechanics = _build_mechanics(
        {
            "balance": {
                "mass": {},
                "momentum": "quasi_static",
                "energy": None,
                "species": {
                    "formulation": "conservative",
                    "parameters": {"diffusivity": 0.1},
                },
            }
        }
    )

    assert isinstance(mechanics, MechanicsDefinition)
    assert list(mechanics.balance.laws) == [
        "mass",
        "momentum",
        "energy",
        "species",
    ]

    assert mechanics.balance.laws["mass"] == BalanceLawDefinition(
        formulation=None,
        parameters={},
    )
    assert mechanics.balance.laws["momentum"] == BalanceLawDefinition(
        formulation="quasi_static",
        parameters={},
    )
    assert mechanics.balance.laws["energy"] == BalanceLawDefinition(
        formulation=None,
        parameters={},
    )
    assert mechanics.balance.laws["species"] == BalanceLawDefinition(
        formulation="conservative",
        parameters={"diffusivity": 0.1},
    )


def test_build_mechanics_accepts_explicit_empty_parameters():
    mechanics = _build_mechanics(
        {
            "balance": {
                "momentum": {
                    "formulation": "dynamic",
                    "parameters": {},
                }
            }
        }
    )

    law = mechanics.balance.laws["momentum"]
    assert law.formulation == "dynamic"
    assert law.parameters == {}


@pytest.mark.parametrize(
    "data",
    [
        None,
        [],
        "invalid",
    ],
)
def test_build_mechanics_rejects_non_mapping_input(data):
    with pytest.raises(ValueError, match="mechanics must be a YAML mapping"):
        _build_mechanics(data)


def test_build_mechanics_requires_balance_section():
    with pytest.raises(ValueError, match="Missing required mechanics section"):
        _build_mechanics({})


@pytest.mark.parametrize("balance", [None, [], "invalid"])
def test_build_mechanics_rejects_non_mapping_balance(balance):
    with pytest.raises(ValueError, match="mechanics.balance must be a YAML mapping"):
        _build_mechanics({"balance": balance})


def test_build_mechanics_requires_at_least_one_law():
    with pytest.raises(ValueError, match="at least one balance law"):
        _build_mechanics({"balance": {}})


@pytest.mark.parametrize(
    ("law_name", "law_data", "message"),
    [
        ("momentum", 1, "must be a string or YAML mapping"),
        ("momentum", [], "must be a string or YAML mapping"),
        ("momentum", {"parameters": []}, "must be a YAML mapping"),
        ("momentum", {"unknown": True}, "Unknown configuration keys"),
        ("momentum", {"formulation": ""}, "must not be empty"),
        ("momentum", {"formulation": 1}, "formulation must be a string"),
    ],
)
def test_build_mechanics_rejects_invalid_law_configuration(
    law_name,
    law_data,
    message,
):
    with pytest.raises((TypeError, ValueError), match=message):
        _build_mechanics({"balance": {law_name: law_data}})


def test_build_mechanics_rejects_empty_law_name():
    with pytest.raises(ValueError, match="Balance law names"):
        _build_mechanics({"balance": {" ": {}}})


def test_build_mechanics_rejects_non_string_law_name():
    with pytest.raises(ValueError, match="Balance law names"):
        _build_mechanics({"balance": {1: {}}})
