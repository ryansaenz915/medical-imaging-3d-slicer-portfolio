from __future__ import annotations

import numpy as np

from medical_imaging_portfolio.synthetic_volumes import (
    create_anatomy_like_mask,
    create_brain_mri_volume,
    create_ct_lung_volume,
    create_lesion_mask,
)


def _is_binary(arr: np.ndarray) -> bool:
    vals = np.unique(arr)
    return set(vals.tolist()).issubset({0, 1})


def test_ct_volume_shapes_and_masks() -> None:
    vol, masks, meta = create_ct_lung_volume(shape=(64, 64, 48), seed=3)
    assert vol.shape == (64, 64, 48)
    assert np.isfinite(vol).all()
    assert meta["shape"] == (64, 64, 48)
    for key in ["left_lung_mask", "right_lung_mask", "combined_lung_mask", "optional_nodule_mask"]:
        assert masks[key].shape == vol.shape
        assert _is_binary(masks[key])


def test_brain_volume_and_lesion_mask() -> None:
    vol, masks, _ = create_brain_mri_volume(shape=(64, 64, 48), seed=9)
    assert vol.shape == (64, 64, 48)
    assert np.isfinite(vol).all()
    assert _is_binary(masks["lesion_mask"])
    assert _is_binary(masks["edema_mask"])


def test_create_lesion_mask_binary() -> None:
    mask = create_lesion_mask((40, 42, 30), center=(0.0, 0.0, 0.0), radius=0.2)
    assert mask.shape == (40, 42, 30)
    assert _is_binary(mask)
    assert mask.sum() > 0


def test_anatomy_like_mask_binary() -> None:
    mask, meta = create_anatomy_like_mask(shape=(50, 52, 38), seed=15)
    assert mask.shape == (50, 52, 38)
    assert _is_binary(mask)
    assert meta["shape"] == (50, 52, 38)
