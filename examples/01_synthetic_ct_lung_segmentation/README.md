# Example 01: Synthetic CT Lung Segmentation

This example creates a synthetic thoracic CT-style volume and lung segmentation mask for annotation review workflows.

## Why it matters
- Mimics core CT organ segmentation review tasks.
- Supports annotation QA and boundary refinement.
- Produces 3D Slicer-compatible assets for AI research workflows.

## Outputs
- `data/generated/synthetic_ct_lung_volume.nii.gz`
- `data/generated/synthetic_ct_lung_mask.nii.gz`
- `data/generated/synthetic_ct_lung_volume.nrrd` (if available)
- `data/generated/synthetic_ct_lung_mask.nrrd` (if available)
- `outputs/axial_overlay.png`
- `outputs/coronal_overlay.png`
- `outputs/lung_3d_preview.png`

## Run
```bash
python examples/01_synthetic_ct_lung_segmentation/generate_data.py
python examples/01_synthetic_ct_lung_segmentation/visualize_volume.py
```
