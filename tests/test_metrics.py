from __future__ import annotations

import numpy as np

from medical_imaging_portfolio.metrics import (
    dice_score,
    false_negative_count,
    false_positive_count,
    iou_score,
    volume_difference_percent,
)


def test_dice_identical_masks() -> None:
    a = np.zeros((20, 20, 20), dtype=np.uint8)
    a[4:10, 4:10, 4:10] = 1
    assert dice_score(a, a) == 1.0
    assert iou_score(a, a) == 1.0


def test_dice_lower_for_perturbed_masks() -> None:
    a = np.zeros((20, 20, 20), dtype=np.uint8)
    b = np.zeros((20, 20, 20), dtype=np.uint8)
    a[4:12, 4:12, 4:12] = 1
    b[5:13, 4:12, 4:12] = 1
    assert dice_score(a, b) < 1.0
    assert iou_score(a, b) < 1.0


def test_fp_fn_counts_and_volume_difference() -> None:
    gt = np.zeros((10, 10, 10), dtype=np.uint8)
    pred = np.zeros((10, 10, 10), dtype=np.uint8)
    gt[2:5, 2:5, 2:5] = 1
    pred[3:6, 2:5, 2:5] = 1

    fp = false_positive_count(gt, pred)
    fn = false_negative_count(gt, pred)
    assert fp > 0
    assert fn > 0
    assert isinstance(volume_difference_percent(gt, pred), float)
