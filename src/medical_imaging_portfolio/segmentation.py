"""Segmentation helper functions for QA and simulated predictions."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion


def threshold_mask(volume: np.ndarray, lower: float, upper: float) -> np.ndarray:
    return np.logical_and(volume >= lower, volume <= upper).astype(np.uint8)


def combine_masks(mask_list: list[np.ndarray]) -> np.ndarray:
    if not mask_list:
        raise ValueError("mask_list must not be empty")
    combined = np.zeros_like(mask_list[0], dtype=bool)
    for mask in mask_list:
        combined |= mask.astype(bool)
    return combined.astype(np.uint8)


def perturb_mask_for_prediction(mask: np.ndarray, seed: int = 5) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pred = mask.astype(bool)

    pred = binary_dilation(pred, iterations=1)
    pred = binary_erosion(pred, iterations=1)

    shape = pred.shape
    xx, yy, zz = np.meshgrid(
        np.linspace(-1.0, 1.0, shape[0]),
        np.linspace(-1.0, 1.0, shape[1]),
        np.linspace(-1.0, 1.0, shape[2]),
        indexing="ij",
    )

    fp_blob = (xx + 0.42) ** 2 + (yy - 0.35) ** 2 + (zz + 0.15) ** 2 <= 0.09**2
    pred = np.logical_or(pred, fp_blob)

    fn_blob = (xx - 0.15) ** 2 + (yy + 0.05) ** 2 + (zz - 0.08) ** 2 <= 0.1**2
    pred = np.logical_and(pred, ~fn_blob)

    random_flip = rng.random(shape) < 0.0008
    pred = np.logical_xor(pred, random_flip)

    return pred.astype(np.uint8)


def create_fp_fn_error_map(ground_truth: np.ndarray, prediction: np.ndarray) -> dict[str, np.ndarray]:
    gt = ground_truth.astype(bool)
    pred = prediction.astype(bool)
    tp = np.logical_and(gt, pred)
    fp = np.logical_and(~gt, pred)
    fn = np.logical_and(gt, ~pred)
    return {
        "true_positive": tp.astype(np.uint8),
        "false_positive": fp.astype(np.uint8),
        "false_negative": fn.astype(np.uint8),
    }
