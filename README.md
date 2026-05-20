# Medical Imaging Portfolio: 3D Slicer-Compatible Workflows for AI Research Assets

## Short Summary
This repository demonstrates reproducible medical imaging workflows using synthetic CT/MRI-style volumes, segmentation masks, NIfTI/NRRD exports, surface mesh exports, Python visualization, and 3D Slicer workflow documentation.

## Candidate Positioning
This portfolio is designed as a focused, practical 3D Slicer-ready workflow demonstration built from adjacent experience in ML-driven scientific modeling, human physiology-inspired modeling, biomedical data interpretation, Python automation, and 3D visualization.

## Why This Repo Exists
AI research projects involving medical images often require:
- Clean image volumes
- Segmentation masks
- Annotation refinement
- Lesion or organ boundary review
- 3D rendering
- Reproducible asset creation
- Visual QA of model outputs
- Clear review criteria for human evaluators

## Portfolio Examples
1. Synthetic CT Lung Segmentation: Simulated CT volume with lung-like regions and binary segmentation masks.
2. Brain MRI Lesion Annotation: Synthetic MRI-style image with lesion candidates and annotation overlays.
3. Anatomy Surface Mesh Export: Convert segmentation masks into 3D surface meshes suitable for inspection.
4. AI Segmentation Quality Review: Compare ground-truth masks against simulated AI-predicted masks and visualize errors.

## Skills Demonstrated
- 3D medical image volume generation
- NIfTI export
- NRRD export
- Segmentation mask creation
- Binary labelmap workflows
- 3D surface extraction
- STL/VTK mesh export
- Slice visualization
- Overlay visualization
- Dice score and IoU evaluation
- False positive and false negative review
- Annotation QA
- Synthetic medical data generation
- Reproducible AI research asset workflows
- 3D Slicer-compatible file organization

## Quickstart
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python examples/01_synthetic_ct_lung_segmentation/generate_data.py
python examples/01_synthetic_ct_lung_segmentation/visualize_volume.py
pytest
```

Windows PowerShell:
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python examples\01_synthetic_ct_lung_segmentation\generate_data.py
python examples\01_synthetic_ct_lung_segmentation\visualize_volume.py
pytest
```

## 3D Slicer Usage
Generated `.nii.gz`, `.nrrd`, `.stl`, and `.vtk` files can be loaded in 3D Slicer.

1. Open 3D Slicer.
2. Drag a generated image volume into the scene.
3. Load segmentation mask as labelmap or segmentation.
4. Inspect axial, sagittal, and coronal views.
5. Use Segmentations or Segment Editor to refine masks.
6. Use Volume Rendering for 3D volume inspection.
7. Use Models module to inspect exported STL/VTK meshes.
8. Compare segmentation overlays for quality review.

## Portfolio Screenshots
See `screenshots/README.md` for placeholder guidance and naming conventions.

## Survey Response Draft
A short survey response draft is included in `docs/survey_response_draft.md`.
