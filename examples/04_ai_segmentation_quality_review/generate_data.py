from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from medical_imaging_portfolio.io_utils import generated_data_dir, save_nifti
from medical_imaging_portfolio.segmentation import combine_masks, perturb_mask_for_prediction
from medical_imaging_portfolio.synthetic_volumes import create_ct_lung_volume


def main() -> None:
    volume, masks, meta = create_ct_lung_volume(shape=(128, 128, 96), seed=41)
    ground_truth = combine_masks([masks["left_lung_mask"], masks["right_lung_mask"]])
    prediction = perturb_mask_for_prediction(ground_truth, seed=7)

    gdir = generated_data_dir()
    save_nifti(volume, gdir / "qa_image_volume.nii.gz", spacing=meta["spacing"])
    save_nifti(ground_truth.astype(float), gdir / "qa_ground_truth_mask.nii.gz", spacing=meta["spacing"])
    save_nifti(prediction.astype(float), gdir / "qa_predicted_mask.nii.gz", spacing=meta["spacing"])

    print("Wrote QA image and segmentation masks")


if __name__ == "__main__":
    main()
