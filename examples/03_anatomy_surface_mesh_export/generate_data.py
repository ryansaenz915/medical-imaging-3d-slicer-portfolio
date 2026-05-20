from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from medical_imaging_portfolio.io_utils import generated_data_dir, save_nifti
from medical_imaging_portfolio.mesh_export import export_stl, export_vtk, mask_to_surface_mesh
from medical_imaging_portfolio.synthetic_volumes import create_anatomy_like_mask


def main() -> None:
    mask, meta = create_anatomy_like_mask(shape=(128, 128, 96), seed=29)
    gdir = generated_data_dir()

    save_nifti(mask.astype(float), gdir / "anatomy_mask.nii.gz", spacing=meta["spacing"])

    mesh = mask_to_surface_mesh(mask, spacing=meta["spacing"])
    export_stl(mesh, gdir / "anatomy_surface.stl")
    export_vtk(mesh, gdir / "anatomy_surface.vtk")
    print("Wrote anatomy mesh files")


if __name__ == "__main__":
    main()
