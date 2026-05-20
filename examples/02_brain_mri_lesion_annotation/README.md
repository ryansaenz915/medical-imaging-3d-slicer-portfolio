# Example 02: Brain MRI Lesion Annotation

This example creates a synthetic MRI-like brain volume with lesion and edema-style masks.

## Why it matters
- Supports lesion annotation workflows in MRI-style data.
- Demonstrates mask overlay and boundary consistency review.
- Mimics human-in-the-loop QA for AI-generated medical imaging assets.

## Outputs
- `data/generated/synthetic_brain_mri.nii.gz`
- `data/generated/synthetic_brain_lesion_mask.nii.gz`
- `outputs/brain_axial_overlay.png`
- `outputs/brain_multislice_panel.png`
- `outputs/lesion_surface_preview.png`

## Run
```bash
python examples/02_brain_mri_lesion_annotation/generate_data.py
python examples/02_brain_mri_lesion_annotation/visualize_volume.py
```
