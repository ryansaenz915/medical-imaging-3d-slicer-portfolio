# Example 04: AI Segmentation Quality Review

This example simulates AI segmentation QA by comparing ground-truth and predicted masks.

## Why it matters
- Demonstrates practical model-evaluation overlays for medical imaging.
- Surfaces false positives, false negatives, and boundary drift.
- Provides metrics and visual artifacts for human-in-the-loop review.

## Outputs
- `data/generated/qa_image_volume.nii.gz`
- `data/generated/qa_ground_truth_mask.nii.gz`
- `data/generated/qa_predicted_mask.nii.gz`
- `outputs/error_overlay.png`
- `outputs/fp_fn_review_panel.png`
- `outputs/metrics_summary.csv`

## Run
```bash
python examples/04_ai_segmentation_quality_review/generate_data.py
python examples/04_ai_segmentation_quality_review/evaluate_segmentation.py
python examples/04_ai_segmentation_quality_review/visualize_errors.py
```
