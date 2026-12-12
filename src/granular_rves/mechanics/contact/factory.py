"""Factory functions for contact interaction laws."""

from collections.abc import Mapping
from typing import Any

from granular_rves.mechanics.contact.base import ContactLaw
from granular_rves.mechanics.contact.frictionless import FrictionlessContact
from granular_rves.mechanics.contact.rough import RoughContact


def create_contact_law(definition: Mapping[str, Any]) -> ContactLaw:
    """Create a contact law from its declarative configuration.

    Parameters
    ----------
    definition
        Mapping containing the contact law configuration. The required
        ``type`` entry identifies the physical contact behavior.

    Returns
    -------
    ContactLaw
        The corresponding mechanics contact-law object.

    Raises
    ------
    TypeError
        If the definition is not a mapping or its ``type`` is not a string.
    ValueError
        If the type is missing or unsupported.
    """
    if not isinstance(definition, Mapping):
        raise TypeError("Contact law definition must be a mapping.")

    law_type = definition.get("type")

    if not isinstance(law_type, str) or not law_type:
        raise ValueError("Contact law definition requires a non-empty 'type'.")

    factories = {
        "frictionless": FrictionlessContact,
        "rough": RoughContact,
    }

    try:
        law_class = factories[law_type]
    except KeyError as exc:
        raise ValueError(
            f"Unsupported contact law type {law_type!r}. "
            f"Expected one of {tuple(factories)}."
        ) from exc

    if law_type == "frictionless":
        try:
            penalty_stiffness = definition["penalty_stiffness"]
        except KeyError as exc:
            raise ValueError(
                "Frictionless contact requires 'penalty_stiffness'."
            ) from exc

        return FrictionlessContact(
            penalty_stiffness=penalty_stiffness,
        )

    if law_type == "rough":
        try:
            normal_stiffness = definition["penalty_stiffness"]
            tangential_stiffness = definition["tangential_penalty_stiffness"]
        except KeyError as exc:
            raise ValueError(
                f"Rough contact requires {exc.args[0]!r}."
            ) from exc

        return RoughContact(
            penalty_stiffness=normal_stiffness,
            tangential_penalty_stiffness=tangential_stiffness,
        )

    return law_class()
