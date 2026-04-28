"""
Normalize ground-truth event label CSVs and join them to abf_metadata exports.

Canonical columns are written for ML pipelines and viewers. See ml/config/example_label_mapping.yaml.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence, Tuple

from current_clamp_viewer import _abf_path_from_row, load_metadata_rows

# Metadata fields copied onto each label row when join succeeds.
_DEFAULT_META_FIELDS: Tuple[str, ...] = (
    "protocol",
    "abfDateTimeString",
    "abfDateTime",
    "clamp_mode_inferred",
    "sweepCount",
    "dataRate",
    "sampleRate",
    "abfFileComment",
    "nOperationMode",
)


def _load_mapping_file(path: Path) -> Dict[str, Any]:
    path = path.expanduser().resolve()
    suf = path.suffix.lower()
    with open(path, encoding="utf-8") as f:
        if suf in (".yaml", ".yml"):
            try:
                import yaml  # type: ignore
            except ImportError as e:
                raise ImportError(
                    "PyYAML is required for .yaml mappings (pip install pyyaml)"
                ) from e
            data = yaml.safe_load(f)
        elif suf == ".json":
            data = json.load(f)
        else:
            raise ValueError(f"Unsupported mapping format: {suf} (use .yaml, .yml, or .json)")
    if not isinstance(data, dict):
        raise ValueError("Mapping file must contain a JSON/YAML object")
    return data


def load_label_csv(path: Path) -> List[Dict[str, str]]:
    path = path.expanduser().resolve()
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def build_metadata_indexes(
    metadata_rows: Sequence[Mapping[str, Any]],
) -> Tuple[Dict[str, Mapping[str, Any]], Dict[str, List[Mapping[str, Any]]]]:
    """
    resolved abf path -> row (last wins), and stem -> list of rows (for fallback).
    """
    by_resolved: Dict[str, Mapping[str, Any]] = {}
    by_stem: Dict[str, List[Mapping[str, Any]]] = {}
    for row in metadata_rows:
        if row.get("_error"):
            continue
        p = _abf_path_from_row(row)
        if not p:
            continue
        raw = Path(str(p).strip())
        try:
            resolved = str(raw.expanduser().resolve())
        except (OSError, RuntimeError):
            resolved = str(raw.expanduser())
        by_resolved[resolved] = row
        stem = raw.stem
        by_stem.setdefault(stem, []).append(row)
    return by_resolved, by_stem


def _match_metadata_row(
    file_value: str,
    by_resolved: Dict[str, Mapping[str, Any]],
    by_stem: Dict[str, List[Mapping[str, Any]]],
) -> Tuple[Optional[Mapping[str, Any]], str]:
    """
    Return (metadata_row_or_none, metadata_match).
    """
    if not (file_value or "").strip():
        return None, "unmatched"
    raw = Path(file_value.strip())
    try:
        resolved = str(raw.expanduser().resolve())
    except (OSError, RuntimeError):
        resolved = str(raw.expanduser())
    if resolved in by_resolved:
        return by_resolved[resolved], "exact_path"
    stem = raw.stem
    candidates = by_stem.get(stem, [])
    if len(candidates) == 1:
        return candidates[0], "stem_match"
    if len(candidates) > 1:
        # Ambiguous stem: still attach first but flag
        return candidates[0], "stem_match_ambiguous"
    return None, "unmatched"


def apply_column_mapping(
    rows: Sequence[Mapping[str, str]],
    mapping: Mapping[str, Any],
) -> List[Dict[str, Any]]:
    """
    Map arbitrary CSV columns to canonical keys.

    Mapping keys:
      abf_path_column (required): source column for file path or stem
      sweep_column (optional): default sweep 0
      time_s_column (optional)
      time_unit: "s" | "ms" | "auto" — scale time to seconds
      label_column (optional)
      onset_s_column, offset_s_column, peak_s_column (optional)
    """
    abf_col = mapping.get("abf_path_column") or mapping.get("file_column")
    if not abf_col:
        raise ValueError("mapping must set abf_path_column (or file_column)")

    sweep_col = mapping.get("sweep_column")
    time_col = mapping.get("time_s_column") or mapping.get("time_column")
    time_unit = str(mapping.get("time_unit", "s")).lower()
    label_col = mapping.get("label_column")
    onset_col = mapping.get("onset_s_column")
    offset_col = mapping.get("offset_s_column")
    peak_col = mapping.get("peak_s_column")

    out: List[Dict[str, Any]] = []
    for i, row in enumerate(rows):
        def _get(col: Optional[str]) -> str:
            if not col:
                return ""
            return (row.get(col) or "").strip()

        rec: Dict[str, Any] = {
            "source_row": i + 1,
            "abf_path_raw": _get(abf_col),
        }
        if sweep_col and _get(sweep_col):
            try:
                rec["sweep"] = int(float(_get(sweep_col)))
            except ValueError:
                rec["sweep"] = _get(sweep_col)
        else:
            rec["sweep"] = int(mapping.get("default_sweep", 0))

        t_raw = _get(time_col) if time_col else ""
        if t_raw:
            try:
                tv = float(t_raw)
                if time_unit == "ms":
                    tv *= 1e-3
                elif time_unit == "auto":
                    # Heuristic: values > 1e3 treated as ms (typical ms scale for short sweeps)
                    if abs(tv) > 500 and abs(tv) > 2.0:
                        tv *= 1e-3
                rec["time_s"] = tv
            except ValueError:
                rec["time_s"] = t_raw
        else:
            rec["time_s"] = ""

        if label_col:
            rec["label"] = _get(label_col)

        for key, col in (
            ("onset_s", onset_col),
            ("offset_s", offset_col),
            ("peak_s", peak_col),
        ):
            if col:
                s = _get(col)
                if s:
                    try:
                        v = float(s)
                        if time_unit == "ms":
                            v *= 1e-3
                        elif time_unit == "auto":
                            if abs(v) > 500 and abs(v) > 2.0:
                                v *= 1e-3
                        rec[key] = v
                    except ValueError:
                        rec[key] = s
        out.append(rec)
    return out


def join_labels_to_metadata(
    label_rows: Sequence[Mapping[str, Any]],
    metadata_rows: Sequence[Mapping[str, Any]],
    *,
    meta_fields: Optional[Sequence[str]] = None,
    source_file: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Enrich normalized label rows with metadata paths and selected meta_* fields.
    """
    fields = tuple(meta_fields) if meta_fields is not None else _DEFAULT_META_FIELDS
    by_resolved, by_stem = build_metadata_indexes(metadata_rows)
    enriched: List[Dict[str, Any]] = []

    for row in label_rows:
        d = dict(row)
        if source_file:
            d["source_file"] = source_file
        raw_path = str(d.get("abf_path_raw") or d.get("abfFilePath") or "")
        meta, how = _match_metadata_row(raw_path, by_resolved, by_stem)
        d["metadata_match"] = how
        if meta is None:
            d["abfFilePath"] = ""
            d["abfID"] = Path(raw_path).stem if raw_path else ""
            for k in fields:
                d[f"meta_{k}"] = ""
        else:
            mp = _abf_path_from_row(meta)
            try:
                d["abfFilePath"] = str(Path(mp).expanduser().resolve()) if mp else ""
            except (OSError, RuntimeError):
                d["abfFilePath"] = str(mp) if mp else ""
            d["abfID"] = str(meta.get("abfID") or Path(mp or raw_path).stem)
            for k in fields:
                v = meta.get(k)
                d[f"meta_{k}"] = "" if v is None else v
            # Convenience duplicates (common keys)
            d["protocol"] = meta.get("protocol", "")
            d["abfDateTimeString"] = meta.get("abfDateTimeString", "")
            d["clamp_mode_inferred"] = meta.get("clamp_mode_inferred", "")
        enriched.append(d)
    return enriched


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: List[str] = []
    seen = set()
    for r in rows:
        for k in r.keys():
            if k not in seen:
                seen.add(k)
                fieldnames.append(str(k))
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: _stringify_cell(r.get(k)) for k in fieldnames})


def write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, default=_json_default) + "\n")


def _stringify_cell(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, (dict, list)):
        return json.dumps(v, default=_json_default)
    return str(v)


def _json_default(o: Any) -> Any:
    if isinstance(o, Path):
        return str(o)
    raise TypeError


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Join event label CSVs to abf_metadata.json/csv and write canonical tables."
    )
    parser.add_argument("--metadata", required=True, type=Path, help="abf_metadata export (.json or .csv)")
    parser.add_argument("--labels", required=True, type=Path, help="Ground-truth label CSV")
    parser.add_argument(
        "--mapping",
        required=True,
        type=Path,
        help="Column mapping (.yaml / .yml / .json); see ml/config/example_label_mapping.yaml",
    )
    parser.add_argument(
        "-o",
        "--output",
        required=True,
        type=Path,
        help="Output CSV path",
    )
    parser.add_argument(
        "--jsonl",
        type=Path,
        default=None,
        help="Optional JSON Lines output path",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    mapping = _load_mapping_file(args.mapping)
    meta = load_metadata_rows(args.metadata.expanduser().resolve())
    raw_rows = load_label_csv(args.labels.expanduser().resolve())
    mapped = apply_column_mapping(raw_rows, mapping)
    joined = join_labels_to_metadata(
        mapped,
        meta,
        source_file=str(args.labels.expanduser().resolve()),
    )
    write_csv(args.output, joined)
    print(f"Wrote {args.output}", file=sys.stderr)
    if args.jsonl:
        write_jsonl(args.jsonl, joined)
        print(f"Wrote {args.jsonl}", file=sys.stderr)


if __name__ == "__main__":
    main()
