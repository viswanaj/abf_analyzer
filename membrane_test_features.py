"""
Extract membrane-test metrics per sweep from voltage-clamp ABFs.

For each sweep with a detectable square **Step** epoch in the command waveform:

* **I_hold_baseline_pA** — mean clamp current during ``baseline_ms`` immediately before
  the test step (excluding a short gap next to the step edge).
* **Rm_mohm** — input resistance from the steady-state current change:
  ``|dV_mV| / |I_steady - I_hold| * 1000`` (dV in mV, currents in pA → MΩ).
* **Rs_mohm** — series (access) resistance from the capacitive transient using pyabf’s
  membrane-test fit (same as ``Memtest.Ra`` / ``memtestMath.currentSweepStep``).
* **Cm_step_pf** — step-derived capacitance from the same routine (when available).

Requires a VC step protocol pyabf can parse via ``sweepEpochs`` (same as pyabf memtest).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pyabf
from pyabf.tools.memtestMath import _step_points_and_voltages, currentSweepStep

from current_clamp_viewer import load_metadata_rows

# Columns shown in the membrane-test viewer table (keys on each sweep dict).
VIEWER_METRIC_KEYS: Tuple[str, ...] = (
    "dV_mV",
    "I_hold_baseline_pA",
    "I_steady_pA",
    "Rm_mohm",
    "Rs_mohm",
    "Cm_step_pf",
)

VIEWER_COLUMN_LABELS: Tuple[Tuple[str, str], ...] = (
    ("sweep", "Sweep"),
    ("dV_mV", "ΔV (mV)"),
    ("I_hold_baseline_pA", "I_hold (pA)"),
    ("I_steady_pA", "I_ss (pA)"),
    ("Rm_mohm", "Rm (MΩ)"),
    ("Rs_mohm", "Rs (MΩ)"),
    ("Cm_step_pf", "Cm (pF)"),
)


def _finite_float(v: Any) -> Optional[float]:
    if v is None:
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    if math.isnan(x) or math.isinf(x):
        return None
    return x


def nanmean_metrics(feats: Sequence[Mapping[str, Any]], keys: Sequence[str] = VIEWER_METRIC_KEYS) -> Dict[str, float]:
    """Per-key mean across sweeps, ignoring non-finite values."""
    out: Dict[str, float] = {}
    for k in keys:
        nums = [_finite_float(f.get(k)) for f in feats]
        vals = [x for x in nums if x is not None]
        out[k] = float(np.mean(vals)) if vals else math.nan
    return out


def t_critical_975(df: int) -> float:
    """
    Two-sided 95% Student *t* multiplier (97.5th percentile, positive tail).
    ``df`` = degrees of freedom (typically *n* − 1 sweeps).
    """
    if df < 1:
        return float("nan")
    try:
        from scipy.stats import t as student_t  # type: ignore

        return float(student_t.ppf(0.975, df))
    except ImportError:  # pragma: no cover
        pass
    # scipy-free fallback (standard tables, linear interp between bracketing df)
    _pairs = [
        (1, 12.706),
        (2, 4.303),
        (3, 3.182),
        (4, 2.776),
        (5, 2.571),
        (6, 2.447),
        (7, 2.365),
        (8, 2.306),
        (9, 2.262),
        (10, 2.228),
        (12, 2.179),
        (15, 2.131),
        (20, 2.086),
        (25, 2.060),
        (30, 2.042),
        (40, 2.021),
        (60, 2.000),
        (120, 1.980),
    ]
    if df >= 120:
        return 1.96
    for i in range(len(_pairs) - 1):
        (d0, t0), (d1, t1) = _pairs[i], _pairs[i + 1]
        if d0 <= df <= d1:
            w = (df - d0) / (d1 - d0) if d1 != d0 else 0.0
            return t0 + w * (t1 - t0)
    return 1.96


def mean_sem_ci95(values: Sequence[Any]) -> Tuple[float, float, float, float]:
    """
    Across-sweep summary for one scalar metric: (mean, SEM, CI_low, CI_high).

    SEM uses *n* − 1 in the standard deviation; 95% CI is mean ± *t*₀.₉₇₅,df × SEM.
    If *n* < 2, SEM and CI bounds are NaN (mean is defined for *n* == 1).
    """
    vals = [_finite_float(v) for v in values]
    xs = [x for x in vals if x is not None]
    n = len(xs)
    if n == 0:
        return (math.nan, math.nan, math.nan, math.nan)
    m = float(np.mean(xs))
    if n < 2:
        return (m, math.nan, math.nan, math.nan)
    sd = float(np.std(xs, ddof=1))
    sem = sd / math.sqrt(n)
    tc = t_critical_975(n - 1)
    half = tc * sem
    return (m, sem, m - half, m + half)


def per_metric_mean_sem_ci(
    feats: Sequence[Mapping[str, Any]],
    keys: Sequence[str] = VIEWER_METRIC_KEYS,
) -> Dict[str, Tuple[float, float, float, float]]:
    """Map metric key → (mean, sem, ci_lo, ci_hi)."""
    out: Dict[str, Tuple[float, float, float, float]] = {}
    for k in keys:
        out[k] = mean_sem_ci95([f.get(k) for f in feats])
    return out


def _baseline_slice(
    pt_step: int,
    data_rate_hz: float,
    *,
    baseline_ms: float,
    pre_step_gap_ms: float,
) -> slice:
    """Indices for the baseline window ending just before the command step."""
    gap_pts = max(1, int(pre_step_gap_ms * data_rate_hz / 1000.0))
    end = max(0, pt_step - gap_pts)
    start = int(pt_step - baseline_ms * data_rate_hz / 1000.0)
    start = max(0, start)
    if start >= end:
        start = max(0, end - max(1, int(0.5 * data_rate_hz / 1000.0)))
    return slice(start, end)


def extract_sweep_features(
    abf: pyabf.ABF,
    sweep_number: int,
    *,
    channel: int = 0,
    baseline_ms: float = 100.0,
    pre_step_gap_ms: float = 2.0,
    steady_last_frac: float = 0.2,
) -> Dict[str, Any]:
    """
    Return one dict of features for ``sweep_number``, or NaN-filled fields if analysis fails.
    """
    nan_row: Dict[str, Any] = {
        "sweep": sweep_number,
        "dV_mV": math.nan,
        "I_hold_baseline_pA": math.nan,
        "I_steady_pA": math.nan,
        "Rm_mohm": math.nan,
        "Rs_mohm": math.nan,
        "Cm_step_pf": math.nan,
        "Ih_memtest_pA": math.nan,
        "Rm_memtest_mohm": math.nan,
    }

    if abf.sweepUnitsY != "pA":
        return nan_row

    abf.setSweep(sweep_number, channel=channel, absoluteTime=False)
    step_info = _step_points_and_voltages(abf)
    if not step_info:
        return nan_row

    step_points, step_voltages = step_info
    pt_start, pt_step, pt_end = step_points
    dV = float(step_voltages[1] - step_voltages[0])

    y = np.asarray(abf.sweepY, dtype=float)
    sl_base = _baseline_slice(
        pt_step,
        float(abf.dataRate),
        baseline_ms=baseline_ms,
        pre_step_gap_ms=pre_step_gap_ms,
    )
    if sl_base.stop <= sl_base.start:
        return nan_row

    i_hold = float(np.mean(y[sl_base]))

    trace2 = y[pt_step:pt_end]
    if len(trace2) < 8:
        return nan_row

    steady_start = int(len(trace2) - len(trace2) * steady_last_frac)
    steady_start = min(steady_start, len(trace2) - 2)
    i_steady = float(np.mean(trace2[steady_start:]))

    di_steady = abs(i_steady - i_hold)
    if di_steady < 1e-6:
        rm = math.nan
    else:
        rm = abs(dV) / di_steady * 1000.0

    ih_mt, rm_mt, ra_mt, cm_mt = currentSweepStep(abf)

    return {
        "sweep": sweep_number,
        "dV_mV": dV,
        "I_hold_baseline_pA": i_hold,
        "I_steady_pA": i_steady,
        "Rm_mohm": rm,
        "Rs_mohm": float(ra_mt) if ra_mt is not None and not math.isnan(ra_mt) else math.nan,
        "Cm_step_pf": float(cm_mt) if cm_mt is not None and not math.isnan(cm_mt) else math.nan,
        "Ih_memtest_pA": float(ih_mt) if ih_mt is not None and not math.isnan(ih_mt) else math.nan,
        "Rm_memtest_mohm": float(rm_mt) if rm_mt is not None and not math.isnan(rm_mt) else math.nan,
    }


def extract_abf_file(
    path: Union[str, Path],
    *,
    channel: int = 0,
    baseline_ms: float = 100.0,
    pre_step_gap_ms: float = 2.0,
    steady_last_frac: float = 0.2,
) -> List[Dict[str, Any]]:
    path = Path(path).expanduser().resolve()
    abf = pyabf.ABF(str(path), loadData=True, cacheStimulusFiles=False)
    rows: List[Dict[str, Any]] = []
    for sweep in abf.sweepList:
        feat = extract_sweep_features(
            abf,
            sweep,
            channel=channel,
            baseline_ms=baseline_ms,
            pre_step_gap_ms=pre_step_gap_ms,
            steady_last_frac=steady_last_frac,
        )
        feat["abfFilePath"] = str(path)
        feat["abfID"] = abf.abfID
        rows.append(feat)
    return rows


def extract_from_metadata(
    metadata_path: Path,
    *,
    channel: int = 0,
    baseline_ms: float = 100.0,
) -> List[Dict[str, Any]]:
    """Run extraction on every membrane-test recording listed in metadata (VC + hints)."""
    from membrane_test_viewer import membrane_test_recordings

    meta_rows = load_metadata_rows(metadata_path)
    mt_rows = membrane_test_recordings(meta_rows)
    all_out: List[Dict[str, Any]] = []
    for row in mt_rows:
        p = row.get("abfFilePath") or row.get("abffilepath")
        if not p:
            continue
        path = Path(str(p)).expanduser().resolve()
        if not path.is_file():
            continue
        for feat in extract_abf_file(
            path,
            channel=channel,
            baseline_ms=baseline_ms,
        ):
            feat["protocol"] = row.get("protocol", "")
            all_out.append(feat)
    return all_out


def _write_csv(rows: Sequence[Mapping[str, Any]], path: Path) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    for r in rows[1:]:
        for k in r:
            if k not in fieldnames:
                fieldnames.append(k)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: _csv_val(r.get(k)) for k in fieldnames})


def _csv_val(v: Any) -> str:
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return ""
    return str(v)


def _json_safe_rows(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    def _clean(v: Any) -> Any:
        if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
            return None
        if isinstance(v, dict):
            return {k: _clean(x) for k, x in v.items()}
        if isinstance(v, list):
            return [_clean(x) for x in v]
        return v

    return [_clean(dict(r)) for r in rows]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract Rm, Rs, and baseline holding current per sweep (VC membrane test)."
    )
    parser.add_argument(
        "input",
        type=Path,
        help="ABF file, or abf_metadata.json / .csv when using --from-metadata",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Write CSV here (default: <stem>_memtest_features.csv next to input).",
    )
    parser.add_argument(
        "--from-metadata",
        action="store_true",
        help="Treat input as metadata export; only rows matching membrane_test_viewer filters.",
    )
    parser.add_argument(
        "--baseline-ms",
        type=float,
        default=100.0,
        help="Baseline window length before the step (default: 100).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Write JSON array instead of CSV.",
    )
    args = parser.parse_args()

    inp = args.input.expanduser().resolve()
    default_csv = inp.parent / f"{inp.stem}_memtest_features.csv"

    if args.from_metadata:
        rows = extract_from_metadata(inp, baseline_ms=args.baseline_ms)
    else:
        rows = extract_abf_file(inp, baseline_ms=args.baseline_ms)

    out = (args.output.expanduser().resolve() if args.output else default_csv)

    if args.json:
        out_path = out.with_suffix(".json") if out.suffix.lower() != ".json" else out
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(_json_safe_rows(rows), f, indent=2)
        print(f"Wrote {out_path}", file=sys.stderr)
    else:
        _write_csv(rows, out)
        print(f"Wrote {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
