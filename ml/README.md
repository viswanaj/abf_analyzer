# ML Event Detector Scaffold

This branch contains a starter layout for building an inward/outward VC event detector.

## Suggested workflow

1. Export candidate events from `vc_event_viewer.py` into a labeled dataset.
2. Build engineered features from event windows.
3. Train a baseline classifier.
4. Evaluate on held-out recordings (split by file/cell, not random windows).
5. Integrate model scoring back into the viewer.

## Folder structure

- `ml/config/` - config files for data paths and model hyperparameters
- `ml/data/` - local data folders (ignored by git except placeholders)
- `ml/notebooks/` - exploratory analysis notebooks
- `ml/src/` - reusable Python scripts/modules
