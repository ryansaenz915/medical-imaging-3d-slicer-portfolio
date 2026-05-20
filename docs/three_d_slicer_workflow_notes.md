# 3D Slicer Workflow Notes

3D Slicer is used for loading, inspecting, segmenting, and reviewing volumetric medical imaging data.

## File format context
- NIfTI (`.nii.gz`) and NRRD (`.nrrd`) are common research-friendly volume formats.
- DICOM is common in clinical pipelines and can be imported directly in Slicer.
- STL/VTK model files are used for 3D surface inspection and downstream geometry workflows.

## Segmentation review flow
1. Load CT/MRI volume.
2. Load labelmap segmentation.
3. Convert labelmap to segmentation if needed.
4. Review axial/coronal/sagittal consistency.
5. Adjust opacity and contour display.
6. Validate boundary plausibility and anatomy continuity.

## Surface inspection flow
- Generate surfaces from binary masks.
- Load STL/VTK in Models module.
- Compare mesh against source segmentation and slice context.

These workflows are directly relevant to AI research projects that require reproducible medical imaging asset generation, annotation review, and segmentation QA.
