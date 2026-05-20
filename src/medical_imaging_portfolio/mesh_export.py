"""Binary-mask to mesh conversion and export helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyvista as pv
from skimage.measure import marching_cubes


def mask_to_surface_mesh(mask: np.ndarray, spacing: tuple[float, float, float] = (1.0, 1.0, 1.0)) -> pv.PolyData:
    binary = mask.astype(bool)
    if binary.sum() == 0:
        raise ValueError("Cannot create surface mesh from empty mask")

    verts, faces, _, _ = marching_cubes(binary.astype(np.float32), level=0.5, spacing=spacing)
    faces_pv = np.hstack([np.full((faces.shape[0], 1), 3, dtype=np.int64), faces.astype(np.int64)]).ravel()
    mesh = pv.PolyData(verts, faces_pv)
    return mesh


def export_stl(mesh: pv.PolyData, output_path: Path | str) -> Path:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    mesh.save(out)
    return out


def export_vtk(mesh: pv.PolyData, output_path: Path | str) -> Path:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    mesh.save(out)
    return out
