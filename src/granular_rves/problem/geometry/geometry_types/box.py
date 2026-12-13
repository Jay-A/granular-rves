from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite
from typing import Any, ClassVar

from granular_rves.meshing.generation import GeometryEntities


@dataclass(frozen=True)
class Box:
    """Three-dimensional axis-aligned box geometry.

    A box is defined by two opposite corners, ``x0`` and ``x1``.
    Each upper coordinate must be strictly greater than its
    corresponding lower coordinate.

    The six boundary surfaces are identified as ``xm``, ``xp``,
    ``ym``, ``yp``, ``zm``, and ``zp``.

    This class creates OpenCASCADE geometry only. Mesh generation
    and physical-group assignment are handled by the meshing layer.
    """

    facet_names: ClassVar[tuple[str, ...]] = ("xm", "xp", "ym", "yp", "zm", "zp")

    x0: Sequence[float]
    x1: Sequence[float]

    def __post_init__(self) -> None:
        """Validate and normalize the box coordinates."""
        if len(self.x0) != 3:
            raise ValueError("x0 must contain exactly three coordinates.")

        if len(self.x1) != 3:
            raise ValueError("x1 must contain exactly three coordinates.")

        x0 = tuple(float(value) for value in self.x0)
        x1 = tuple(float(value) for value in self.x1)

        if not all(isfinite(value) for value in x0):
            raise ValueError("x0 must contain only finite coordinates.")

        if not all(isfinite(value) for value in x1):
            raise ValueError("x1 must contain only finite coordinates.")

        if any(upper <= lower for lower, upper in zip(x0, x1, strict=True)):
            raise ValueError(
                "Each coordinate of x1 must be greater than "
                "the corresponding coordinate of x0."
            )

        object.__setattr__(self, "x0", x0)
        object.__setattr__(self, "x1", x1)

    def build(self, model: Any) -> GeometryEntities:
        """Create the box in a Gmsh OpenCASCADE model.

        Parameters
        ----------
        model
            Gmsh model containing the OpenCASCADE geometry kernel.

        Returns
        -------
        GeometryEntities
            The box volume and its six named boundary surfaces.

        Raises
        ------
        ValueError
            If the generated CAD boundary cannot be identified as
            exactly six planar faces.
        """
        lengths = tuple(
            upper - lower for lower, upper in zip(self.x0, self.x1, strict=True)
        )

        volume_tag = model.occ.addBox(
            self.x0[0],
            self.x0[1],
            self.x0[2],
            lengths[0],
            lengths[1],
            lengths[2],
        )

        model.occ.synchronize()

        boundary = model.getBoundary(
            [(3, volume_tag)],
            combined=False,
            oriented=False,
        )

        surface_tags = [
            tag for dim, tag in boundary if dim == 2
        ]

        if len(surface_tags) != 6:
            raise ValueError(
                "Expected a box to have exactly six boundary surfaces, "
                f"found {len(surface_tags)}."
            )

        face_names = ("xm", "xp", "ym", "yp", "zm", "zp")
        surfaces: dict[str, int] = {}

        coordinate_scale = max(
            1.0,
            *(abs(value) for value in (*self.x0, *self.x1)),
            *lengths,
        )
        tolerance = 1.0e-7 * coordinate_scale

        for surface_tag in surface_tags:
            bbox = model.getBoundingBox(2, surface_tag)

            lower = (bbox[0], bbox[1], bbox[2])
            upper = (bbox[3], bbox[4], bbox[5])
            extents = tuple(
                upper[i] - lower[i] for i in range(3)
            )

            normal_axis = min(range(3), key=extents.__getitem__)
            center_coordinate = 0.5 * (
                lower[normal_axis] + upper[normal_axis]
            )

            if abs(center_coordinate - self.x0[normal_axis]) <= tolerance:
                face_name = face_names[2 * normal_axis]
            elif abs(center_coordinate - self.x1[normal_axis]) <= tolerance:
                face_name = face_names[2 * normal_axis + 1]
            else:
                raise ValueError(
                    "Could not identify a box boundary surface "
                    "from its bounding box."
                )

            if face_name in surfaces:
                raise ValueError(
                    f"Multiple CAD surfaces were identified as {face_name!r}."
                )

            surfaces[face_name] = surface_tag

        if set(surfaces) != set(face_names):
            raise ValueError(
                "Could not identify all six box boundary surfaces."
            )

        return GeometryEntities(
            volume=volume_tag,
            surfaces=surfaces,
        )
