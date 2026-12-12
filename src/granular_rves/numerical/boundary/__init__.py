"""Numerical boundary resolution and boundary-condition utilities."""

from granular_rves.numerical.boundary.dirichlet import (
    create_dirichlet_bcs,
    locate_dirichlet_dofs,
)
from granular_rves.numerical.boundary.domain import (
    DomainBoundaryFacets,
    resolve_domain_boundary_facets,
)
from granular_rves.numerical.boundary.facets import resolve_boundary_facets
from granular_rves.numerical.boundary.reference import create_boundary_measure

__all__ = [
    "DomainBoundaryFacets",
    "create_boundary_measure",
    "create_dirichlet_bcs",
    "locate_dirichlet_dofs",
    "resolve_boundary_facets",
    "resolve_domain_boundary_facets",
]
