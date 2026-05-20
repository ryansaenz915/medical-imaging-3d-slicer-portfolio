from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from medical_imaging_portfolio.io_utils import example_output_dir
from medical_imaging_portfolio.segmentation import create_fp_fn_error_map
from medical_imaging_portfolio.visualization import save_error_overlay


def main() -> None:
    vol_path = ROOT / "data" / "generated" / "qa_image_volume.nii.gz"
    gt_path = ROOT / "data" / "generated" / "qa_ground_truth_mask.nii.gz"
    pred_path = ROOT / "data" / "generated" / "qa_predicted_mask.nii.gz"
    if not vol_path.exists() or not gt_path.exists() or not pred_path.exists():
        raise FileNotFoundError("Run generate_data.py first for example 04.")

    volume = nib.load(str(vol_path)).get_fdata().astype("float32")
    gt = nib.load(str(gt_path)).get_fdata() > 0.5
    pred = nib.load(str(pred_path)).get_fdata() > 0.5

    out = example_output_dir("04_ai_segmentation_quality_review")
    save_error_overlay(volume, gt, pred, out / "error_overlay.png")

    err = create_fp_fn_error_map(gt, pred)
    z = volume.shape[2] // 2

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), dpi=140)
    axes[0].imshow(volume[:, :, z].T, cmap="gray", origin="lower")
    axes[0].imshow(np.ma.masked_where(err["false_positive"][:, :, z].T < 0.5, err["false_positive"][:, :, z].T), cmap="Reds", alpha=0.55, origin="lower")
    axes[0].set_title("False Positive Regions")
    axes[0].axis("off")

    axes[1].imshow(volume[:, :, z].T, cmap="gray", origin="lower")
    axes[1].imshow(np.ma.masked_where(err["false_negative"][:, :, z].T < 0.5, err["false_negative"][:, :, z].T), cmap="Blues", alpha=0.55, origin="lower")
    axes[1].set_title("False Negative Regions")
    axes[1].axis("off")

    fig.tight_layout()
    fig.savefig(out / "fp_fn_review_panel.png")
    plt.close(fig)
    print(f"Saved outputs in {out}")


if __name__ == "__main__":
    main()
