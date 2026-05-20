"""I/O and path helpers for generated medical imaging assets."""

from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def ensure_dir(path: Path | str) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def generated_data_dir() -> Path:
    return ensure_dir(project_root() / "data" / "generated")


def example_output_dir(example_name: str) -> Path:
    return ensure_dir(project_root() / "examples" / example_name / "outputs")


def save_nifti(array: np.ndarray, output_path: Path | str, spacing: tuple[float, float, float] = (1.0, 1.0, 1.0)) -> Path:
    out = Path(output_path)
    ensure_dir(out.parent)
    affine = np.diag([spacing[0], spacing[1], spacing[2], 1.0])
    image = nib.Nifti1Image(np.asarray(array, dtype=np.float32), affine=affine)
    nib.save(image, str(out))
    return out


def save_nrrd_if_available(array: np.ndarray, output_path: Path | str, spacing: tuple[float, float, float] = (1.0, 1.0, 1.0)) -> Path | None:
    out = Path(output_path)
    ensure_dir(out.parent)
    try:
        import SimpleITK as sitk
    except Exception:
        return None

    image = sitk.GetImageFromArray(np.asarray(array, dtype=np.float32))
    image.SetSpacing((float(spacing[2]), float(spacing[1]), float(spacing[0])))
    sitk.WriteImage(image, str(out))
    return out
