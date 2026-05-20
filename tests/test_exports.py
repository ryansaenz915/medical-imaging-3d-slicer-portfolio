from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
import pyvista as pv

from medical_imaging_portfolio.io_utils import ensure_dir, example_output_dir, save_nifti
from medical_imaging_portfolio.mesh_export import export_stl, export_vtk, mask_to_surface_mesh


def test_output_dirs_created() -> None:
    out = example_output_dir("01_synthetic_ct_lung_segmentation")
    assert out.exists()
    assert out.is_dir()


def test_save_nifti_file(tmp_path: Path) -> None:
    arr = np.random.rand(12, 10, 8).astype(np.float32)
    out = tmp_path / "sample.nii.gz"
    save_nifti(arr, out, spacing=(1.0, 1.0, 2.0))
    assert out.exists()
    img = nib.load(str(out))
    assert img.shape == arr.shape


def test_mesh_export_files(tmp_path: Path) -> None:
    mask = np.zeros((30, 30, 20), dtype=np.uint8)
    mask[8:22, 8:22, 5:16] = 1
    mesh = mask_to_surface_mesh(mask, spacing=(1.0, 1.0, 1.5))

    stl_path = tmp_path / "mesh.stl"
    vtk_path = tmp_path / "mesh.vtk"
    export_stl(mesh, stl_path)
    export_vtk(mesh, vtk_path)

    assert stl_path.exists()
    assert vtk_path.exists()
    mesh2 = pv.read(vtk_path)
    assert mesh2.n_points > 0


def test_ensure_dir(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "dir"
    out = ensure_dir(target)
    assert out.exists()
