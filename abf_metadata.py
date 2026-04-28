"""
Read ABF metadata via pyabf and export summaries for a directory of files.
"""

from __future__ import annotations

import csv
import datetime
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Set, Tuple, Union

import numpy as np
import pyabf

# Acquisition mode codes (Axon / pCLAMP conventions used in ABF headers).
_OPERATION_MODE_LABELS: Mapping[int, str] = {
    1: "variable_length_events",
    2: "loss_free_oscillation",
    3: "gap_free",
    4: "high_speed_oscillation",
    5: "episodic_stimulation",
}

# Metadata attributes read from a loaded pyabf.ABF (no sweep data load required).
_METADATA_ATTRS: Tuple[str, ...] = (
    "abfDateTime",
    "abfDateTimeString",
    "abfFileComment",
    "abfFilePath",
    "abfFolderPath",
    "abfID",
    "abfVersion",
    "abfVersionString",
    "adcNames",
    "adcUnits",
    "channelCount",
    "channelList",
    "creator",
    "creatorVersion",
    "creatorVersionString",
    "dacNames",
    "dacUnits",
    "dataByteStart",
    "dataLengthMin",
    "dataLengthSec",
    "dataPointByteSize",
    "dataPointCount",
    "dataPointsPerMs",
    "dataRate",
    "dataSecPerPoint",
    "fileGUID",
    "holdingCommand",
    "nOperationMode",
    "protocol",
    "protocolPath",
    "sampleRate",
    "stimulusFileFolder",
    "sweepCount",
    "sweepIntervalSec",
    "sweepLengthSec",
    "sweepList",
    "sweepPointCount",
    "sweepTimesMin",
    "sweepTimesSec",
    "tagComments",
    "tagSweeps",
    "tagTimesMin",
    "tagTimesSec",
    "userList",
    "userListEnable",
    "userListParamToVary",
    "userListParamToVaryName",
    "userListRepeat",
)


def _infer_clamp_mode(adc_units: List[str]) -> str:
    """Infer voltage- vs current-clamp style recording from primary ADC units."""
    if not adc_units:
        return "unknown"
    u = (adc_units[0] or "").strip()
    if u == "pA":
        return "voltage_clamp"
    if u == "mV":
        return "current_clamp"
    return "unknown"


def _jsonify_value(val: Any) -> Any:
    """Convert pyabf / numpy values to JSON-serializable structures."""
    if val is None or isinstance(val, (str, bool)):
        return val
    if isinstance(val, (int, float)):
        if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
            return None
        return val
    if isinstance(val, datetime.datetime):
        return val.isoformat()
    if isinstance(val, np.integer):
        return int(val)
    if isinstance(val, np.floating):
        x = float(val)
        if math.isnan(x) or math.isinf(x):
            return None
        return x
    if isinstance(val, np.ndarray):
        return val.tolist()
    if isinstance(val, dict):
        return {str(k): _jsonify_value(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_jsonify_value(x) for x in val]
    return str(val)


def _flatten_for_csv_row(flat: Dict[str, Any]) -> Dict[str, str]:
    """Turn nested / sequence values into strings suitable for one CSV row."""
    out: Dict[str, str] = {}
    for key, val in flat.items():
        if val is None:
            out[key] = ""
        elif isinstance(val, bool):
            out[key] = "true" if val else "false"
        elif isinstance(val, (int, float, str)):
            out[key] = str(val)
        elif isinstance(val, (list, tuple)):
            parts = []
            for x in val:
                j = _jsonify_value(x)
                if isinstance(j, (list, dict)):
                    parts.append(json.dumps(j, ensure_ascii=False))
                else:
                    parts.append("" if j is None else str(j))
            out[key] = ";".join(parts)
        elif isinstance(val, dict):
            out[key] = json.dumps(_jsonify_value(val), ensure_ascii=False)
        else:
            out[key] = str(val)
    return out


def extract_metadata(
    path: Union[str, Path],
    *,
    load_data: bool = False,
    include_file_uuid: bool = False,
) -> Dict[str, Any]:
    """
    Load one ABF file and return its header metadata as a plain dict.

    By default sweep waveform data is not read (faster for batch use). Set
    load_data=True if you need full in-memory traces. fileUUID is omitted by
    default because it hashes the entire file on each access.
    """
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Not an ABF file: {path}")

    abf = pyabf.ABF(
        str(path),
        loadData=load_data,
        cacheStimulusFiles=False,
    )

    metadata: Dict[str, Any] = {}
    for name in _METADATA_ATTRS:
        metadata[name] = getattr(abf, name)

    metadata["operation_mode_label"] = _OPERATION_MODE_LABELS.get(
        int(metadata["nOperationMode"]), "unknown"
    )
    metadata["clamp_mode_inferred"] = _infer_clamp_mode(list(metadata["adcUnits"]))

    if include_file_uuid:
        metadata["fileUUID"] = abf.fileUUID

    return _jsonify_value(metadata)


def _iter_abf_paths(directory: Union[str, Path]) -> List[Path]:
    root = Path(directory).expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"Not a directory: {root}")
    paths = sorted(
        p
        for p in root.iterdir()
        if p.is_file() and p.suffix.lower() == ".abf"
    )
    return paths


def _merge_fieldnames(rows: List[Dict[str, Any]]) -> List[str]:
    """Stable union of keys in row order (first row first, then new keys)."""
    ordered: List[str] = []
    seen: Set[str] = set()
    for r in rows:
        for k in r:
            if k not in seen:
                seen.add(k)
                ordered.append(k)
    return ordered


def compile_metadata(
    directory: Union[str, Path],
    output_dir: Optional[Union[str, Path]] = None,
    *,
    csv_name: str = "abf_metadata.csv",
    json_name: str = "abf_metadata.json",
    load_data: bool = False,
    include_file_uuid: bool = False,
    continue_on_error: bool = True,
) -> Tuple[Path, Path]:
    """
    Scan a directory for ``*.abf`` files, collect :func:`extract_metadata` for
    each, and write ``csv_name`` and ``json_name`` under ``output_dir`` (defaults
    to ``directory``).

    If ``continue_on_error`` is True, unreadable files still produce a row with
    ``abfFilePath``, ``abfID``, and ``_error``; otherwise the first failure is
    re-raised.

    Returns (csv_path, json_path).
    """
    root = Path(directory).expanduser().resolve()
    out = Path(output_dir).expanduser().resolve() if output_dir else root
    out.mkdir(parents=True, exist_ok=True)

    abf_paths = _iter_abf_paths(root)
    rows: List[Dict[str, Any]] = []
    for abf_path in abf_paths:
        try:
            meta = extract_metadata(
                abf_path,
                load_data=load_data,
                include_file_uuid=include_file_uuid,
            )
            rows.append(meta)
        except Exception as exc:
            if not continue_on_error:
                raise
            rows.append(
                {
                    "abfFilePath": str(abf_path.resolve()),
                    "abfID": abf_path.stem,
                    "_error": f"{type(exc).__name__}: {exc}",
                }
            )

    json_path = out / json_name
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)

    csv_path = out / csv_name
    if not rows:
        fieldnames = ["abfFilePath", "abfID"]
    else:
        fieldnames = _merge_fieldnames(rows)

    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for meta in rows:
            writer.writerow(_flatten_for_csv_row(meta))

    return csv_path, json_path

if __name__ == "__main__":
    csv_path, json_path = compile_metadata("/Users/jayashri/Desktop/abf/")
    print(csv_path)
    print(json_path)