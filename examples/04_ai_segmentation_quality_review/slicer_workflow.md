# 3D Slicer Workflow: AI Segmentation Quality Review

1. Load `data/generated/qa_image_volume.nii.gz`.
2. Load `data/generated/qa_ground_truth_mask.nii.gz`.
3. Load `data/generated/qa_predicted_mask.nii.gz`.
4. Compare masks in axial, coronal, and sagittal views.
5. Inspect boundary mismatch regions.
6. Identify false positives and false negatives.
7. Check model plausibility in 3D segment view.
8. Use segment statistics concepts for quantitative review.
9. Record pass/fail QA notes and refinement actions.
