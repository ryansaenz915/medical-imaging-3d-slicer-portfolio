"""Visualization helpers for overlays and 3D previews."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
from matplotlib.patches import Patch


def _slice_view(volume: np.ndarray, axis: str, index: int) -> np.ndarray:
    if axis == "axial":
        return volume[:, :, index]
    if axis == "coronal":
        return volume[:, index, :]
    if axis == "sagittal":
        return volume[index, :, :]
    raise ValueError("axis must be one of: axial, coronal, sagittal")


def save_slice_overlay(
    volume: np.ndarray,
    mask: np.ndarray,
    output_path: Path | str,
    axis: str = "axial",
    slice_index: int | None = None,
) -> Path:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    if slice_index is None:
        axis_len = volume.shape[2] if axis == "axial" else (volume.shape[1] if axis == "coronal" else volume.shape[0])
        slice_index = axis_len // 2

    img = _slice_view(volume, axis, slice_index)
    msk = _slice_view(mask.astype(float), axis, slice_index)

    fig, ax = plt.subplots(figsize=(6, 5), dpi=140)
    ax.imshow(img.T, cmap="gray", origin="lower")
    ax.imshow(np.ma.masked_where(msk.T < 0.5, msk.T), cmap="autumn", alpha=0.45, origin="lower")
    ax.set_title(f"{axis.capitalize()} Overlay")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def save_multislice_panel(volume: np.ndarray, mask: np.ndarray, output_path: Path | str) -> Path:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    z_indices = [int(volume.shape[2] * p) for p in (0.3, 0.5, 0.7)]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), dpi=140)

    for ax, idx in zip(axes, z_indices):
        img = volume[:, :, idx]
        msk = mask[:, :, idx]
        ax.imshow(img.T, cmap="gray", origin="lower")
        ax.imshow(np.ma.masked_where(msk.T < 0.5, msk.T), cmap="cool", alpha=0.45, origin="lower")
        ax.set_title(f"Axial z={idx}")
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def save_error_overlay(volume: np.ndarray, ground_truth: np.ndarray, prediction: np.ndarray, output_path: Path | str) -> Path:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    z = volume.shape[2] // 2
    img = volume[:, :, z]
    gt = ground_truth[:, :, z].astype(bool)
    pred = prediction[:, :, z].astype(bool)

    tp = np.logical_and(gt, pred)
    fp = np.logical_and(~gt, pred)
    fn = np.logical_and(gt, ~pred)

    overlay = np.zeros((*img.shape, 3), dtype=float)
    overlay[tp] = [0.2, 0.85, 0.2]
    overlay[fp] = [0.95, 0.2, 0.2]
    overlay[fn] = [1.0, 0.9, 0.1]

    fig, ax = plt.subplots(figsize=(6, 5), dpi=140)
    ax.imshow(img.T, cmap="gray", origin="lower")
    ax.imshow(np.transpose(overlay, (1, 0, 2)), alpha=0.55, origin="lower")
    ax.set_title("Segmentation Error Overlay")
    ax.axis("off")
    legend = [
        Patch(facecolor=(0.2, 0.85, 0.2), label="True Positive"),
        Patch(facecolor=(0.95, 0.2, 0.2), label="False Positive"),
        Patch(facecolor=(1.0, 0.9, 0.1), label="False Negative"),
    ]
    ax.legend(handles=legend, loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def save_mesh_preview(mesh: pv.PolyData, output_path: Path | str) -> Path:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    plotter = pv.Plotter(off_screen=True)
    plotter.set_background("#0f111a")
    plotter.add_mesh(mesh, color="#52b788", smooth_shading=True, opacity=0.95)
    plotter.add_axes()
    plotter.camera_position = ((180.0, -220.0, 160.0), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    plotter.screenshot(out)
    plotter.close()
    return out
