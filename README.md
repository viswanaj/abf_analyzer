# ABF Analyzer (5-Minute Quickstart)

## 1) Setup (once)

```bash
cd /Users/jayashri/Desktop/abf_analyzer
.venv/bin/python3 -m pip install pyabf numpy plotly dash
```

## 2) Build metadata database

```bash
cd /Users/jayashri/Desktop/abf_analyzer
.venv/bin/python3 -c "import abf_metadata; print(abf_metadata.compile_metadata('/path/to/abf_folder'))"
```

This creates:
- `/path/to/abf_folder/abf_metadata.json`
- `/path/to/abf_folder/abf_metadata.csv`

## 3) Launch viewers

### Current clamp (port 8050)
```bash
.venv/bin/python3 current_clamp_viewer.py /path/to/abf_folder/abf_metadata.json
```

### VC Membrane Test (port 8051)
```bash
.venv/bin/python3 membrane_test_viewer.py /path/to/abf_folder/abf_metadata.json
```

### Other VC event explorer (port 8052)
```bash
.venv/bin/python3 vc_event_viewer.py /path/to/abf_folder/abf_metadata.json
```

## 4) Optional: export Membrane Test metrics

```bash
.venv/bin/python3 membrane_test_features.py /path/to/abf_folder/abf_metadata.json --from-metadata
```

## Quick troubleshooting

- `ModuleNotFoundError`: rerun step 1.
- Port already in use: add `--port 8060` (or another free port).
- No files shown: regenerate metadata from the correct ABF folder.

