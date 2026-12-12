"""Kinematic quantities describing relative contact-surface motion."""

import ufl


def normal_gap(relative_position, contact_normal):
    """Calculate the signed normal separation between two surfaces.

    Parameters
    ----------
    relative_position
        Spatial position difference ``x_slave - x_master``.
    contact_normal
        Unit normal pointing from the master surface toward the slave.

    Returns
    -------
    ufl.core.expr.Expr
        Signed normal gap. Positive values indicate separation;
        negative values indicate penetration.

    Notes
    -----
    Both arguments must be expressed in the current spatial
    configuration.
    """
    return ufl.dot(relative_position, contact_normal)


def tangential_relative_displacement(
    relative_displacement,
    contact_normal,
):
    """Project relative displacement onto the contact tangent plane.

    Parameters
    ----------
    relative_displacement
        Displacement difference ``u_slave - u_master``.
    contact_normal
        Unit contact normal.

    Returns
    -------
    ufl.core.expr.Expr
        Tangential component of the relative displacement.

    Notes
    -----
    The contact normal is assumed to be a unit vector. The returned
    vector is zero when the relative displacement is purely normal.
    """
    normal_component = ufl.dot(relative_displacement, contact_normal)
    return relative_displacement - normal_component * contact_normal
