"""Segmentation quality metrics."""

from __future__ import annotations

import numpy as np


def _bool_pair(ground_truth: np.ndarray, prediction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    gt = ground_truth.astype(bool)
    pred = prediction.astype(bool)
    if gt.shape != pred.shape:
        raise ValueError("ground_truth and prediction must have identical shapes")
    return gt, pred


def dice_score(ground_truth: np.ndarray, prediction: np.ndarray) -> float:
    gt, pred = _bool_pair(ground_truth, prediction)
    intersection = np.logical_and(gt, pred).sum(dtype=float)
    total = gt.sum(dtype=float) + pred.sum(dtype=float)
    if total == 0.0:
        return 1.0
    return float((2.0 * intersection) / total)


def iou_score(ground_truth: np.ndarray, prediction: np.ndarray) -> float:
    gt, pred = _bool_pair(ground_truth, prediction)
    intersection = np.logical_and(gt, pred).sum(dtype=float)
    union = np.logical_or(gt, pred).sum(dtype=float)
    if union == 0.0:
        return 1.0
    return float(intersection / union)


def false_positive_count(ground_truth: np.ndarray, prediction: np.ndarray) -> int:
    gt, pred = _bool_pair(ground_truth, prediction)
    return int(np.logical_and(~gt, pred).sum())


def false_negative_count(ground_truth: np.ndarray, prediction: np.ndarray) -> int:
    gt, pred = _bool_pair(ground_truth, prediction)
    return int(np.logical_and(gt, ~pred).sum())


def volume_difference_percent(ground_truth: np.ndarray, prediction: np.ndarray) -> float:
    gt, pred = _bool_pair(ground_truth, prediction)
    gt_vol = gt.sum(dtype=float)
    pred_vol = pred.sum(dtype=float)
    if gt_vol == 0.0:
        return 0.0 if pred_vol == 0.0 else 100.0
    return float(((pred_vol - gt_vol) / gt_vol) * 100.0)
