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
from medical_imaging_portfolio.visualization import save_mesh_preview, save_multislice_panel, save_slice_overlay


def main() -> None:
    volume_path = ROOT / "data" / "generated" / "synthetic_brain_mri.nii.gz"
    lesion_path = ROOT / "data" / "generated" / "synthetic_brain_lesion_mask.nii.gz"
    if not volume_path.exists() or not lesion_path.exists():
        raise FileNotFoundError("Run generate_data.py first for example 02.")

    volume = nib.load(str(volume_path)).get_fdata().astype("float32")
    lesion = nib.load(str(lesion_path)).get_fdata() > 0.5

    out = example_output_dir("02_brain_mri_lesion_annotation")
    save_slice_overlay(volume, lesion, out / "brain_axial_overlay.png", axis="axial")
    save_multislice_panel(volume, lesion, out / "brain_multislice_panel.png")

    mesh = mask_to_surface_mesh(lesion.astype("uint8"), spacing=(1.2, 1.2, 1.8))
    save_mesh_preview(mesh, out / "lesion_surface_preview.png")
    print(f"Saved outputs in {out}")


if __name__ == "__main__":
    main()
