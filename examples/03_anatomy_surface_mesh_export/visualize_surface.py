from __future__ import annotations

import sys
from pathlib import Path

import nibabel as nib
import pyvista as pv

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from medical_imaging_portfolio.io_utils import example_output_dir
from medical_imaging_portfolio.mesh_export import mask_to_surface_mesh
from medical_imaging_portfolio.visualization import save_mesh_preview


def main() -> None:
    mask_path = ROOT / "data" / "generated" / "anatomy_mask.nii.gz"
    mesh_path = ROOT / "data" / "generated" / "anatomy_surface.vtk"
    if not mask_path.exists() or not mesh_path.exists():
        raise FileNotFoundError("Run generate_data.py first for example 03.")

    out = example_output_dir("03_anatomy_surface_mesh_export")
    mesh = pv.read(mesh_path)
    save_mesh_preview(mesh, out / "surface_mesh_preview.png")

    mask = nib.load(str(mask_path)).get_fdata() > 0.5
    context_mesh = mask_to_surface_mesh(mask.astype("uint8"), spacing=(1.0, 1.0, 1.5))

    p = pv.Plotter(off_screen=True)
    p.set_background("white")
    p.add_mesh(context_mesh, color="#2a9d8f", opacity=0.65, smooth_shading=True)
    p.add_mesh(context_mesh.slice(normal="z"), color="#e76f51", line_width=2)
    p.camera_position = ((220, -180, 140), (0, 0, 0), (0, 0, 1))
    p.screenshot(out / "surface_with_slice_context.png")
    p.close()

    print(f"Saved outputs in {out}")


if __name__ == "__main__":
    main()
