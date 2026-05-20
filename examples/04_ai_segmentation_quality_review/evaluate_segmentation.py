from __future__ import annotations

import sys
from pathlib import Path

import nibabel as nib
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from medical_imaging_portfolio.io_utils import example_output_dir
from medical_imaging_portfolio.metrics import (
    dice_score,
    false_negative_count,
    false_positive_count,
    iou_score,
    volume_difference_percent,
)


def main() -> None:
    gt_path = ROOT / "data" / "generated" / "qa_ground_truth_mask.nii.gz"
    pred_path = ROOT / "data" / "generated" / "qa_predicted_mask.nii.gz"
    if not gt_path.exists() or not pred_path.exists():
        raise FileNotFoundError("Run generate_data.py first for example 04.")

    gt = nib.load(str(gt_path)).get_fdata() > 0.5
    pred = nib.load(str(pred_path)).get_fdata() > 0.5

    metrics = {
        "dice_score": [dice_score(gt, pred)],
        "iou_score": [iou_score(gt, pred)],
        "false_positive_voxels": [false_positive_count(gt, pred)],
        "false_negative_voxels": [false_negative_count(gt, pred)],
        "volume_difference_percent": [volume_difference_percent(gt, pred)],
    }

    out_dir = example_output_dir("04_ai_segmentation_quality_review")
    out_csv = out_dir / "metrics_summary.csv"
    pd.DataFrame(metrics).to_csv(out_csv, index=False)
    print(f"Wrote {out_csv}")


if __name__ == "__main__":
    main()
