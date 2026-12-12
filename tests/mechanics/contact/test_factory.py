"""Tests for contact-law construction."""

import pytest

from granular_rves.mechanics.contact import (
    FrictionlessContact,
    RoughContact,
    create_contact_law,
)


@pytest.mark.parametrize(
    ("definition", "expected_type"),
    [
        (
            {"type": "frictionless", "penalty_stiffness": 10.0},
            FrictionlessContact,
        ),
        (
            {
                "type": "rough",
                "penalty_stiffness": 10.0,
                "tangential_penalty_stiffness": 20.0,
            },
            RoughContact,
        ),
    ],
)
def test_create_contact_law(definition, expected_type):
    """Create the mechanics law identified by its configuration."""
    law = create_contact_law(definition)

    assert isinstance(law, expected_type)


@pytest.mark.parametrize(
    ("definition", "error", "message"),
    [
        ([], TypeError, "must be a mapping"),
        ({}, ValueError, "requires a non-empty 'type'"),
        ({"type": ""}, ValueError, "requires a non-empty 'type'"),
        ({"type": "cohesive"}, ValueError, "Unsupported contact law type"),
        (
            {"type": "frictionless"},
            ValueError,
            "requires 'penalty_stiffness'",
        ),
    ],
)
def test_create_contact_law_rejects_invalid_definition(
    definition,
    error,
    message,
):
    """Reject malformed or unsupported contact-law configurations."""
    with pytest.raises(error, match=message):
        create_contact_law(definition)
