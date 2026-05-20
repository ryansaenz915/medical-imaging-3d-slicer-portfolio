from __future__ import annotations

import sys
from pathlib import Path

import nibabel as nib

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from medical_imaging_portfolio.io_utils import example_output_dir
from medical_imaging_portfolio.mesh_export import mask_to_surface_mesh
from medical_imaging_portfolio.visualization import save_mesh_preview, save_slice_overlay


def main() -> None:
    volume_path = ROOT / "data" / "generated" / "synthetic_ct_lung_volume.nii.gz"
    mask_path = ROOT / "data" / "generated" / "synthetic_ct_lung_mask.nii.gz"
    if not volume_path.exists() or not mask_path.exists():
        raise FileNotFoundError("Run generate_data.py first for example 01.")

    volume = nib.load(str(volume_path)).get_fdata().astype("float32")
    mask = nib.load(str(mask_path)).get_fdata() > 0.5

    out = example_output_dir("01_synthetic_ct_lung_segmentation")
    save_slice_overlay(volume, mask, out / "axial_overlay.png", axis="axial")
    save_slice_overlay(volume, mask, out / "coronal_overlay.png", axis="coronal")

    mesh = mask_to_surface_mesh(mask.astype("uint8"), spacing=(1.6, 1.6, 2.2))
    save_mesh_preview(mesh, out / "lung_3d_preview.png")
    print(f"Saved outputs in {out}")


if __name__ == "__main__":
    main()
