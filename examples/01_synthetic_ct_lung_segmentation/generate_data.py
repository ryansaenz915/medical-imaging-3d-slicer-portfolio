from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from medical_imaging_portfolio.io_utils import generated_data_dir, save_nifti, save_nrrd_if_available
from medical_imaging_portfolio.segmentation import combine_masks
from medical_imaging_portfolio.synthetic_volumes import create_ct_lung_volume


def main() -> None:
    volume, masks, meta = create_ct_lung_volume(shape=(128, 128, 96), seed=11)
    combined = combine_masks([masks["left_lung_mask"], masks["right_lung_mask"]])

    gdir = generated_data_dir()
    vol_nii = gdir / "synthetic_ct_lung_volume.nii.gz"
    mask_nii = gdir / "synthetic_ct_lung_mask.nii.gz"
    save_nifti(volume, vol_nii, spacing=meta["spacing"])
    save_nifti(combined.astype(float), mask_nii, spacing=meta["spacing"])

    vol_nrrd = save_nrrd_if_available(volume, gdir / "synthetic_ct_lung_volume.nrrd", spacing=meta["spacing"])
    mask_nrrd = save_nrrd_if_available(combined.astype(float), gdir / "synthetic_ct_lung_mask.nrrd", spacing=meta["spacing"])

    print(f"Wrote {vol_nii}")
    print(f"Wrote {mask_nii}")
    if vol_nrrd is not None and mask_nrrd is not None:
        print(f"Wrote {vol_nrrd}")
        print(f"Wrote {mask_nrrd}")


if __name__ == "__main__":
    main()
