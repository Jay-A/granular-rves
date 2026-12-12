from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np
from dolfinx import fem

from granular_rves.io.output import ParaViewOutputManager
from granular_rves.problem.geometry.geometry_types.cylinder import Cylinder
from granular_rves.problem.geometry.meshing import MeshSettings, create_mesh


def test_paraview_output_writes_material_and_spatial_states():
    mesh_data = create_mesh(
        [Cylinder(x0=(0, 0, 0), x1=(0, 0, 2), radius=1.0)],
        MeshSettings(characteristic_length=0.5),
    )
    mesh = mesh_data.mesh
    reference_coordinates = mesh.geometry.x.copy()

    displacement = fem.Function(
        fem.functionspace(mesh, ("Lagrange", 1, (3,)))
    )

    output_directory = (
        Path(tempfile.gettempdir()) / "granular-rves-vtk-output-test"
    )
    if mesh.comm.rank == 0:
        shutil.rmtree(output_directory, ignore_errors=True)
        output_directory.mkdir(parents=True)
    mesh.comm.barrier()

    manager = ParaViewOutputManager(
        SimpleNamespace(enabled=True, fields=("displacement",)),
        output_directory,
    )

    try:
        manager.initialize(mesh_data, displacement)

        stretch = np.array([0.1, 0.0, 0.0])
        displacement.interpolate(lambda x: stretch[:, None] * x)
        manager.write_state(displacement, load_factor=0.5)

        final_stretch = np.array([0.2, 0.0, 0.0])
        displacement.interpolate(lambda x: final_stretch[:, None] * x)
        manager.write_final(displacement)
    finally:
        manager.close()

    mesh.comm.barrier()
    np.testing.assert_array_equal(mesh.geometry.x, reference_coordinates)

    vtu_directory = output_directory / "vtu"
    assert vtu_directory.is_dir()

    for collection_name in ("material.pvd", "spatial.pvd"):
        collection_path = output_directory / collection_name
        assert collection_path.exists()

        collection = ET.parse(collection_path).getroot()
        datasets = collection.findall(".//DataSet")

        assert len(datasets) == 3
        assert [float(dataset.attrib["timestep"]) for dataset in datasets] == [
            0.0,
            0.5,
            1.0,
        ]

        for dataset in datasets:
            relative_path = Path(dataset.attrib["file"])
            assert relative_path.parts[0] == "vtu"

            referenced_file = output_directory / relative_path
            assert referenced_file.exists(), (
                f"Missing VTK dataset: {referenced_file}"
            )

        assert not (vtu_directory / collection_name).exists()

    assert not list(output_directory.glob("*.vtu"))
    assert not list(output_directory.glob("*.pvtu"))


def test_paraview_output_rejects_unknown_fields(tmp_path):
    definition = SimpleNamespace(
        enabled=True,
        fields=("displacement", "unknown_field"),
    )

    try:
        ParaViewOutputManager(definition, tmp_path)
    except ValueError as error:
        assert "unknown_field" in str(error)
    else:
        raise AssertionError("Expected unsupported field to be rejected.")


def test_vtk_writes_point_and_cell_fields_together(tmp_path):
    from dolfinx.io import VTKFile

    mesh_data = create_mesh(
        [Cylinder(x0=(0, 0, 0), x1=(0, 0, 2), radius=1.0)],
        MeshSettings(characteristic_length=0.5),
    )
    mesh = mesh_data.mesh

    displacement = fem.Function(
        fem.functionspace(mesh, ("Lagrange", 1, (3,))),
        name="displacement",
    )
    displacement.x.array[:] = 0.0

    cell_field = fem.Function(
        fem.functionspace(mesh, ("DG", 0)),
        name="jacobian",
    )
    cell_field.x.array[:] = 1.25

    writer = VTKFile(mesh.comm, tmp_path / "mixed.pvd", "w")
    try:
        writer.write_function([displacement, cell_field], 0.0)
    finally:
        writer.close()

    mesh.comm.barrier()

    if mesh.comm.rank == 0:
        collection = ET.parse(tmp_path / "mixed.pvd").getroot()
        datasets = collection.findall(".//DataSet")
        assert len(datasets) == 1

        dataset_path = tmp_path / datasets[0].attrib["file"]
        vtk_root = ET.parse(dataset_path).getroot()
        piece = vtk_root.find(".//Piece")
        assert piece is not None

        if "Source" in piece.attrib:
            piece_path = dataset_path.parent / piece.attrib["Source"]
            piece = ET.parse(piece_path).getroot().find(".//Piece")
            assert piece is not None

        point_data = piece.find("./PointData")
        cell_data = piece.find("./CellData")
        point_names = (
            {item.attrib["Name"] for item in point_data.findall("DataArray")}
            if point_data is not None
            else set()
        )
        cell_names = (
            {item.attrib["Name"] for item in cell_data.findall("DataArray")}
            if cell_data is not None
            else set()
        )

        assert "displacement" in point_names
        assert "jacobian" in cell_names


def test_paraview_output_writes_all_finite_strain_fields(tmp_path):
    from granular_rves.mechanics.constitutive.neo_hookean import NeoHookean

    fields = (
        "displacement",
        "deformation_gradient",
        "jacobian",
        "green_lagrange_strain",
        "cauchy_stress",
        "von_mises_stress",
    )
    mesh_data = create_mesh(
        [Cylinder(x0=(0, 0, 0), x1=(0, 0, 2), radius=1.0)],
        MeshSettings(characteristic_length=0.5),
    )
    mesh = mesh_data.mesh

    displacement = fem.Function(
        fem.functionspace(mesh, ("Lagrange", 1, (3,)))
    )

    manager = ParaViewOutputManager(
        SimpleNamespace(enabled=True, fields=fields),
        tmp_path,
    )
    constitutive = NeoHookean(1000.0, 0.25)

    try:
        manager.initialize(mesh_data, displacement, constitutive)

        displacement.interpolate(
            lambda x: np.vstack(
                (
                    0.1 * x[0],
                    np.zeros_like(x[1]),
                    np.zeros_like(x[2]),
                )
            )
        )
        manager.write_final(displacement)

        expected_F = np.diag([1.1, 1.0, 1.0])
        expected_E = np.diag([0.105, 0.0, 0.0])
        expected_cauchy = np.diag(
            [111.0218835652, 34.6582472017, 34.6582472017]
        )

        cell_values = {
            name: field.function.x.array
            for name, field in manager._cell_fields.items()
        }

        np.testing.assert_allclose(
            cell_values["deformation_gradient"].reshape(-1, 3, 3),
            np.broadcast_to(
                expected_F,
                cell_values["deformation_gradient"].reshape(-1, 3, 3).shape,
            ),
            rtol=1e-9,
            atol=1e-10,
        )
        np.testing.assert_allclose(
            cell_values["jacobian"],
            1.1,
            rtol=1e-9,
            atol=1e-10,
        )
        np.testing.assert_allclose(
            cell_values["green_lagrange_strain"].reshape(-1, 3, 3),
            np.broadcast_to(
                expected_E,
                cell_values["green_lagrange_strain"].reshape(-1, 3, 3).shape,
            ),
            rtol=1e-9,
            atol=1e-10,
        )
        np.testing.assert_allclose(
            cell_values["cauchy_stress"].reshape(-1, 3, 3),
            np.broadcast_to(
                expected_cauchy,
                cell_values["cauchy_stress"].reshape(-1, 3, 3).shape,
            ),
            rtol=1e-9,
            atol=1e-8,
        )
        np.testing.assert_allclose(
            cell_values["von_mises_stress"],
            76.3636363636,
            rtol=1e-9,
            atol=1e-8,
        )
    finally:
        manager.close()

    mesh.comm.barrier()

    if mesh.comm.rank == 0:
        expected_point_fields = {"displacement"}
        expected_cell_fields = {
            "deformation_gradient",
            "jacobian",
            "green_lagrange_strain",
            "cauchy_stress",
            "von_mises_stress",
        }

        for collection_name in ("material.pvd", "spatial.pvd"):
            collection = ET.parse(tmp_path / collection_name).getroot()
            datasets = collection.findall(".//DataSet")
            assert len(datasets) == 2

            dataset_path = tmp_path / datasets[-1].attrib["file"]
            vtk_root = ET.parse(dataset_path).getroot()
            piece = vtk_root.find(".//Piece")
            assert piece is not None

            if "Source" in piece.attrib:
                piece_path = dataset_path.parent / piece.attrib["Source"]
                piece = ET.parse(piece_path).getroot().find(".//Piece")
                assert piece is not None

            point_data = piece.find("./PointData")
            cell_data = piece.find("./CellData")

            point_names = (
                {array.attrib["Name"] for array in point_data.findall("DataArray")}
                if point_data is not None
                else set()
            )
            cell_names = (
                {array.attrib["Name"] for array in cell_data.findall("DataArray")}
                if cell_data is not None
                else set()
            )

            assert expected_point_fields <= point_names
            assert expected_cell_fields <= cell_names
