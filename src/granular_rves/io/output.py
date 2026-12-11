"""Utilities for writing simulation results to ParaView."""
from __future__ import annotations

import csv
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from dolfinx.io import VTKFile

from granular_rves.io.cell_fields import CellAverageField
from granular_rves.io.field_registry import (
    CELL_FIELD_NAMES,
    create_cell_field_expressions,
)
from granular_rves.io.mesh_geometry import MeshGeometryUpdater


class ParaViewOutputManager:
    """Write material and spatial simulation fields for ParaView.

    Material output retains the reference mesh geometry. Spatial output
    updates the mesh geometry to the current deformed configuration.

    VTK support files are stored in a ``vtu`` subdirectory. The PVD
    collection files remain in the output directory and reference their
    supporting files through relative paths.
    """

    _SUPPORTED_FIELDS = CELL_FIELD_NAMES | {"displacement"}

    def __init__(self, definition: Any, output_directory: str | Path) -> None:
        self.enabled = definition.enabled
        self.fields = tuple(definition.fields)
        self.output_directory = Path(output_directory)
        self.vtu_directory = self.output_directory / "vtu"

        self._unknown_fields = set(self.fields) - self._SUPPORTED_FIELDS
        if self.enabled and self._unknown_fields:
            names = ", ".join(sorted(self._unknown_fields))
            raise ValueError(f"Unsupported ParaView output field(s): {names}.")

        self._geometry_updater = None
        self._material_writer = None
        self._spatial_writer = None
        self._comm = None
        self._initialized = False
        self._cell_fields = {}
        self._expression_displacement = None

    def initialize(
        self,
        mesh_data: Any,
        displacement: Any,
        constitutive: Any = None,
    ) -> None:
        """Create writers and write the initial state at load factor zero."""
        if not self.enabled:
            return
        if self._initialized:
            raise RuntimeError("ParaView output has already been initialized.")

        self.output_directory.mkdir(parents=True, exist_ok=True)
        self.vtu_directory.mkdir(parents=True, exist_ok=True)

        self._comm = mesh_data.mesh.comm
        self._geometry_updater = MeshGeometryUpdater(mesh_data.mesh)

        if "displacement" in self.fields:
            displacement.name = "displacement"

        try:
            cell_field_names = [
                name for name in self.fields if name in CELL_FIELD_NAMES
            ]
            self._expression_displacement = displacement
            expressions = create_cell_field_expressions(
                displacement,
                constitutive,
                cell_field_names,
            )
            self._cell_fields = {
                name: CellAverageField(
                    mesh_data.mesh,
                    expressions[name],
                    name,
                )
                for name in cell_field_names
            }

            self._material_writer = VTKFile(
                self._comm,
                self.vtu_directory / "material.pvd",
                "w",
            )
            self._spatial_writer = VTKFile(
                self._comm,
                self.vtu_directory / "spatial.pvd",
                "w",
            )
            self._initialized = True
            self.write_state(displacement, load_factor=0.0)
        except Exception:
            self.close()
            raise

    def write_state(self, displacement: Any, load_factor: float) -> None:
        """Write one state to material and spatial output."""
        if not self.enabled:
            return
        if not self._initialized:
            raise RuntimeError("ParaView output has not been initialized.")

        time = float(load_factor)
        self._geometry_updater.restore()

        try:
            expression_displacement = self._expression_displacement
            if expression_displacement is None:
                raise RuntimeError(
                    "Cell-field expressions have no displacement function."
                )
            if expression_displacement is not displacement:
                if (
                    expression_displacement.x.array.shape
                    != displacement.x.array.shape
                ):
                    raise ValueError(
                        "Displacement functions have incompatible layouts."
                    )
                expression_displacement.x.array[:] = displacement.x.array
                expression_displacement.x.scatter_forward()

            functions = []
            if "displacement" in self.fields:
                functions.append(displacement)

            displacement_values = displacement.x.array
            print(
                "DISPLACEMENT:",
                f"min={displacement_values.min():.6e},",
                f"max={displacement_values.max():.6e}",
            )

            for name, field in self._cell_fields.items():
                function = field.update()
                values = function.x.array
                print(
                    f"FIELD {name}: min={values.min():.6e}, "
                    f"max={values.max():.6e}"
                )
                functions.append(function)

            if functions:
                self._material_writer.write_function(functions, time)
            else:
                self._material_writer.write_mesh(
                    self._geometry_updater.mesh,
                    time,
                )

            self._geometry_updater.update(displacement)

            if functions:
                self._spatial_writer.write_function(functions, time)
            else:
                self._spatial_writer.write_mesh(
                    self._geometry_updater.mesh,
                    time,
                )
        finally:
            self._geometry_updater.restore()

    def write_final(self, displacement: Any) -> None:
        """Write the final converged state at normalized time one."""
        self.write_state(displacement, load_factor=1.0)

    def _publish_collection(self, name: str) -> None:
        """Move a PVD collection to the output root and update its paths."""
        source = self.vtu_directory / f"{name}.pvd"
        destination = self.output_directory / f"{name}.pvd"

        if not source.exists():
            return

        tree = ET.parse(source)
        root = tree.getroot()

        for dataset in root.findall(".//DataSet"):
            filename = dataset.get("file")
            if filename is not None:
                dataset.set(
                    "file",
                    (Path("vtu") / filename).as_posix(),
                )

        tree.write(
            destination,
            encoding="utf-8",
            xml_declaration=True,
        )
        source.unlink()

    def close(self) -> None:
        """Close writers and publish the PVD collections."""
        writers = (self._spatial_writer, self._material_writer)
        self._spatial_writer = None
        self._material_writer = None
        self._initialized = False

        first_error = None
        for writer in writers:
            if writer is not None:
                try:
                    writer.close()
                except Exception as error:
                    if first_error is None:
                        first_error = error

        # Release writer references before publishing the collections.
        del writers, writer

        if first_error is not None:
            self._comm = None
            raise first_error

        if self._comm is not None:
            self._comm.barrier()

            if self._comm.rank == 0:
                self._publish_collection("material")
                self._publish_collection("spatial")

            self._comm.barrier()
            self._comm = None


def write_reaction_history(
    reaction_history: list[dict[str, Any]],
    output_directory: str | Path,
) -> Path:
    """Write reaction history to CSV."""
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)

    output_file = output_directory / "reaction_history.csv"
    with output_file.open("w", newline="") as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=["name", "step", "load_factor", "time", "reaction"],
        )
        writer.writeheader()
        writer.writerows(reaction_history)

    return output_file
