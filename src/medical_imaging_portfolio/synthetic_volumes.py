"""Synthetic CT/MRI-style volume generators."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter


def _grid(shape: tuple[int, int, int]):
    x = np.linspace(-1.0, 1.0, shape[0])
    y = np.linspace(-1.0, 1.0, shape[1])
    z = np.linspace(-1.0, 1.0, shape[2])
    return np.meshgrid(x, y, z, indexing="ij")


def create_lesion_mask(shape: tuple[int, int, int], center: tuple[float, float, float], radius: float) -> np.ndarray:
    xx, yy, zz = _grid(shape)
    cx, cy, cz = center
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2 + (zz - cz) ** 2)
    return (dist <= radius).astype(np.uint8)


def create_ct_lung_volume(shape: tuple[int, int, int] = (128, 128, 96), seed: int = 11):
    rng = np.random.default_rng(seed)
    xx, yy, zz = _grid(shape)

    body = ((xx / 0.95) ** 2 + (yy / 0.85) ** 2 + (zz / 0.95) ** 2) <= 1.0
    left_lung = ((xx + 0.28) / 0.34) ** 2 + (yy / 0.45) ** 2 + (zz / 0.62) ** 2 <= 1.0
    right_lung = ((xx - 0.28) / 0.34) ** 2 + (yy / 0.45) ** 2 + (zz / 0.62) ** 2 <= 1.0
    combined = left_lung | right_lung

    volume = np.full(shape, -1000.0, dtype=np.float32)
    volume[body] = -80.0 + 20.0 * np.sin(3.0 * zz[body])
    volume[combined] = -820.0 + 30.0 * np.cos(4.0 * xx[combined])

    vessel = ((xx / 0.06) ** 2 + ((yy + 0.05) / 0.08) ** 2 + ((zz + 0.1) / 0.45) ** 2) <= 1.0
    volume[vessel & combined] = -250.0

    nodule_mask = create_lesion_mask(shape, center=(-0.18, 0.12, -0.05), radius=0.09)
    volume[nodule_mask.astype(bool)] = 120.0

    noise = gaussian_filter(rng.normal(0.0, 18.0, size=shape), sigma=1.1)
    volume = np.clip(volume + noise.astype(np.float32), -1024.0, 250.0)

    masks = {
        "left_lung_mask": left_lung.astype(np.uint8),
        "right_lung_mask": right_lung.astype(np.uint8),
        "combined_lung_mask": combined.astype(np.uint8),
        "optional_nodule_mask": nodule_mask.astype(np.uint8),
    }
    metadata = {
        "spacing": (1.6, 1.6, 2.2),
        "shape": shape,
        "intensity_range": (-1024.0, 250.0),
    }
    return volume.astype(np.float32), masks, metadata


def create_brain_mri_volume(shape: tuple[int, int, int] = (128, 128, 96), seed: int = 19):
    rng = np.random.default_rng(seed)
    xx, yy, zz = _grid(shape)

    brain = ((xx / 0.78) ** 2 + (yy / 0.92) ** 2 + (zz / 0.72) ** 2) <= 1.0
    wm_like = np.exp(-((xx / 0.55) ** 2 + (yy / 0.62) ** 2 + (zz / 0.55) ** 2))
    gm_like = np.exp(-((xx / 0.74) ** 2 + (yy / 0.80) ** 2 + (zz / 0.66) ** 2))

    volume = np.zeros(shape, dtype=np.float32)
    volume[brain] = 55.0 + 35.0 * gm_like[brain] + 25.0 * wm_like[brain]

    lesion_mask = create_lesion_mask(shape, center=(0.18, -0.08, 0.06), radius=0.12)
    edema_mask = create_lesion_mask(shape, center=(0.2, -0.1, 0.06), radius=0.18)
    edema_mask = np.logical_and(edema_mask, brain).astype(np.uint8)
    lesion_mask = np.logical_and(lesion_mask, brain).astype(np.uint8)

    volume[edema_mask.astype(bool)] += 22.0
    volume[lesion_mask.astype(bool)] += 45.0

    noise = gaussian_filter(rng.normal(0.0, 4.0, size=shape), sigma=0.8)
    bias = 8.0 * zz
    volume = np.clip(volume + noise + bias, 0.0, 220.0).astype(np.float32)

    masks = {
        "lesion_mask": lesion_mask.astype(np.uint8),
        "edema_mask": edema_mask.astype(np.uint8),
        "brain_mask": brain.astype(np.uint8),
    }
    metadata = {
        "spacing": (1.2, 1.2, 1.8),
        "shape": shape,
    }
    return volume, masks, metadata


def create_anatomy_like_mask(shape: tuple[int, int, int] = (128, 128, 96), seed: int = 29):
    rng = np.random.default_rng(seed)
    xx, yy, zz = _grid(shape)

    base = ((xx / 0.35) ** 2 + (yy / 0.24) ** 2 + (zz / 0.78) ** 2) <= 1.0
    branch1 = (((xx + 0.22) / 0.16) ** 2 + ((yy - 0.1) / 0.13) ** 2 + ((zz - 0.05) / 0.36) ** 2) <= 1.0
    branch2 = (((xx - 0.18) / 0.15) ** 2 + ((yy + 0.12) / 0.11) ** 2 + ((zz + 0.08) / 0.32) ** 2) <= 1.0

    mask = (base | branch1 | branch2).astype(np.uint8)
    # Add slight irregularity for realism.
    jitter = gaussian_filter(rng.normal(0.0, 1.0, size=shape), sigma=1.2)
    mask = np.logical_or(mask, np.logical_and(jitter > 1.5, base)).astype(np.uint8)

    metadata = {
        "spacing": (1.0, 1.0, 1.5),
        "shape": shape,
    }
    return mask, metadata
