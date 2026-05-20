# Example 03: Anatomy Surface Mesh Export

This example converts a synthetic anatomy-like binary mask into STL/VTK surface meshes.

## Why it matters
- Demonstrates segmentation-to-surface conversion.
- Produces inspection-ready 3D assets for Slicer and related tools.
- Supports AI research pipelines that require mesh-based visual QA.

## Outputs
- `data/generated/anatomy_surface.stl`
- `data/generated/anatomy_surface.vtk`
- `outputs/surface_mesh_preview.png`
- `outputs/surface_with_slice_context.png`

## Run
```bash
python examples/03_anatomy_surface_mesh_export/generate_data.py
python examples/03_anatomy_surface_mesh_export/visualize_surface.py
```
