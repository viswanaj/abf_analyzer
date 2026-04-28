"""Tests for event_label_tables metadata joins."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from event_label_tables import (
    apply_column_mapping,
    build_metadata_indexes,
    join_labels_to_metadata,
    load_label_csv,
    _match_metadata_row,
)


@pytest.fixture
def tmp_meta_paths(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Two fake ABF paths and metadata JSON."""
    f1 = tmp_path / "cell001_001.abf"
    f2 = tmp_path / "cell002_001.abf"
    f1.write_bytes(b"")
    f2.write_bytes(b"")
    r1 = str(f1.resolve())
    r2 = str(f2.resolve())
    meta = [
        {
            "abfFilePath": r1,
            "abfID": "cell001_001",
            "protocol": "VC_test",
            "abfDateTimeString": "2024-01-01",
            "clamp_mode_inferred": "voltage_clamp",
            "sweepCount": 10,
        },
        {
            "abfFilePath": r2,
            "abfID": "cell002_001",
            "protocol": "VC_test2",
            "abfDateTimeString": "2024-01-02",
            "clamp_mode_inferred": "voltage_clamp",
            "sweepCount": 5,
        },
    ]
    meta_path = tmp_path / "meta.json"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    return f1, f2, meta_path


def test_exact_path_match(tmp_meta_paths: tuple[Path, Path, Path]) -> None:
    f1, _f2, meta_path = tmp_meta_paths
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    by_r, by_s = build_metadata_indexes(meta)
    row, how = _match_metadata_row(str(f1), by_r, by_s)
    assert how == "exact_path"
    assert row is not None
    assert row["abfID"] == "cell001_001"


def test_stem_only_match(tmp_meta_paths: tuple[Path, Path, Path]) -> None:
    f1, _f2, meta_path = tmp_meta_paths
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    by_r, by_s = build_metadata_indexes(meta)
    # Hand export: filename only
    row, how = _match_metadata_row(f1.name, by_r, by_s)
    assert how == "stem_match"
    assert row is not None
    assert row["abfID"] == "cell001_001"


def test_unmatched(tmp_meta_paths: tuple[Path, Path, Path]) -> None:
    _f1, _f2, meta_path = tmp_meta_paths
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    by_r, by_s = build_metadata_indexes(meta)
    row, how = _match_metadata_row("nonexistent_file.abf", by_r, by_s)
    assert how == "unmatched"
    assert row is None


def test_join_pipeline_csv(tmp_path: Path, tmp_meta_paths: tuple[Path, Path, Path]) -> None:
    f1, _f2, meta_path = tmp_meta_paths
    labels_csv = tmp_path / "labels.csv"
    with open(labels_csv, "w", encoding="utf-8", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(["file", "sweep", "time_s", "label"])
        w.writerow([str(f1), 0, 0.1, "inward"])
        w.writerow(["missing.abf", 0, 0.2, "outward"])
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    raw = load_label_csv(labels_csv)
    mapping = {
        "abf_path_column": "file",
        "sweep_column": "sweep",
        "time_s_column": "time_s",
        "time_unit": "s",
        "label_column": "label",
    }
    mapped = apply_column_mapping(raw, mapping)
    out = join_labels_to_metadata(mapped, meta, source_file=str(labels_csv))
    assert len(out) == 2
    assert out[0]["metadata_match"] == "exact_path"
    assert out[0]["abfID"] == "cell001_001"
    assert out[0]["protocol"] == "VC_test"
    assert out[0]["label"] == "inward"
    assert out[1]["metadata_match"] == "unmatched"
    assert out[1]["abfFilePath"] == ""
