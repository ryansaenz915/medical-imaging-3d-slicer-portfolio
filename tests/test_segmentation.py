from __future__ import annotations

import numpy as np

from medical_imaging_portfolio.segmentation import (
    combine_masks,
    create_fp_fn_error_map,
    perturb_mask_for_prediction,
    threshold_mask,
)


def test_threshold_mask_binary() -> None:
    vol = np.array([[-2.0, -0.2, 0.1], [0.5, 1.2, 2.0]])
    mask = threshold_mask(vol, lower=0.0, upper=1.0)
    assert set(np.unique(mask).tolist()).issubset({0, 1})
    assert int(mask.sum()) == 2


def test_combine_masks() -> None:
    a = np.zeros((8, 8, 8), dtype=np.uint8)
    b = np.zeros((8, 8, 8), dtype=np.uint8)
    a[1:3, 1:3, 1:3] = 1
    b[2:5, 2:5, 2:5] = 1
    combined = combine_masks([a, b])
    assert combined.sum() >= a.sum()
    assert combined.sum() >= b.sum()


def test_perturb_and_error_map() -> None:
    gt = np.zeros((32, 32, 24), dtype=np.uint8)
    gt[10:20, 10:20, 8:16] = 1
    pred = perturb_mask_for_prediction(gt, seed=12)
    assert pred.shape == gt.shape
    assert not np.array_equal(pred, gt)

    err = create_fp_fn_error_map(gt, pred)
    assert set(err.keys()) == {"true_positive", "false_positive", "false_negative"}
    assert err["false_positive"].sum() >= 0
    assert err["false_negative"].sum() >= 0
