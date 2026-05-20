from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from medical_imaging_portfolio.io_utils import generated_data_dir, save_nifti
from medical_imaging_portfolio.synthetic_volumes import create_brain_mri_volume


def main() -> None:
    volume, masks, meta = create_brain_mri_volume(shape=(128, 128, 96), seed=19)
    gdir = generated_data_dir()

    save_nifti(volume, gdir / "synthetic_brain_mri.nii.gz", spacing=meta["spacing"])
    save_nifti(masks["lesion_mask"].astype(float), gdir / "synthetic_brain_lesion_mask.nii.gz", spacing=meta["spacing"])
    save_nifti(masks["edema_mask"].astype(float), gdir / "synthetic_brain_edema_mask.nii.gz", spacing=meta["spacing"])

    print("Wrote synthetic brain MRI and lesion masks")


if __name__ == "__main__":
    main()
