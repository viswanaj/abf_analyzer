"""
Extract core current-clamp excitability features from ABF files.

Included features:
- Resting membrane potential (RMP, mV)
- Input resistance from near -20 pA steps (Rin, MOhm)
- Rheobase (first current step that elicits spikes, pA)
- Spike width (half-width, ms; first spike in each sweep)
- Adaptation metrics during current injection (Hz and ISI ratios)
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

from current_clamp_viewer import _abf_path_from_row, current_clamp_recordings, load_metadata_rows


def _finite(x: Any) -> bool:
    return isinstance(x, (int, float)) and not (isinstance(x, float) and (math.isnan(x) or math.isinf(x)))


def _nanmean(vals: Sequence[Any]) -> float:
    xs = [float(v) for v in vals if _finite(v)]
    return float(np.mean(xs)) if xs else math.nan


def _step_window_from_command(cmd: np.ndarray, rate_hz: float) -> Optional[Tuple[int, int, float]]:
    """
    Infer the main injected current step from command waveform.
    Returns: (onset_idx, end_idx, deltaI_pA) or None.
    """
    if len(cmd) < 8:
        return None
    base = float(np.median(cmd))
    d = cmd - base
    absd = np.abs(d)
    # Robust non-zero threshold for command deflection.
    thr = max(2.0, float(np.percentile(absd, 85)) * 0.6)
    mask = absd >= thr
    if not np.any(mask):
        return None

    # Longest contiguous command segment above threshold.
    idx = np.flatnonzero(mask)
    runs: List[Tuple[int, int]] = []
    s = int(idx[0])
    p = s
    for i in idx[1:]:
        ii = int(i)
        if ii == p + 1:
            p = ii
            continue
        runs.append((s, p))
        s = ii
        p = ii
    runs.append((s, p))
    onset, end = max(runs, key=lambda t: t[1] - t[0])

    min_pts = max(3, int(0.01 * rate_hz))  # >=10 ms
    if (end - onset + 1) < min_pts:
        return None
    di = float(np.mean(cmd[onset : end + 1]) - base)
    return (onset, end, di)


def _detect_spikes(
    x: np.ndarray,
    v: np.ndarray,
    *,
    threshold_mV: float = 0.0,
    refractory_ms: float = 0.5,
) -> List[int]:
    """
    Detect spike peaks with threshold crossing + local max.
    Returns peak indices.
    """
    if len(v) < 5:
        return []
    dt = float(np.median(np.diff(x))) if len(x) > 1 else 0.0
    refractory_pts = max(1, int(round((refractory_ms / 1000.0) / dt))) if dt > 0 else 1

    above = v >= threshold_mV
    crossings = np.flatnonzero((~above[:-1]) & above[1:]) + 1
    peaks: List[int] = []
    for c in crossings:
        left = int(c)
        right = min(len(v) - 1, left + max(3, refractory_pts * 2))
        seg = v[left : right + 1]
        pk = left + int(np.argmax(seg))
        if peaks and (pk - peaks[-1]) < refractory_pts:
            if v[pk] > v[peaks[-1]]:
                peaks[-1] = pk
        else:
            peaks.append(pk)
    return peaks


def _spike_half_width_ms(x: np.ndarray, v: np.ndarray, peak_idx: int) -> float:
    """
    Spike half-width computed at half-amplitude relative to local pre-spike baseline.
    """
    if peak_idx <= 2 or peak_idx >= len(v) - 2:
        return math.nan
    pre0 = max(0, peak_idx - 200)
    pre1 = max(pre0 + 1, peak_idx - 20)
    vbase = float(np.median(v[pre0:pre1]))
    vpeak = float(v[peak_idx])
    if not _finite(vpeak) or vpeak <= vbase:
        return math.nan
    half = vbase + 0.5 * (vpeak - vbase)

    i = peak_idx
    while i > 0 and v[i] > half:
        i -= 1
    j = peak_idx
    while j < len(v) - 1 and v[j] > half:
        j += 1
    if j <= i:
        return math.nan
    return float((x[j] - x[i]) * 1000.0)


def extract_sweep_features(
    abf: pyabf.ABF,
    sweep: int,
    *,
    channel: int = 0,
    baseline_ms: float = 100.0,
    spike_threshold_mV: float = -20.0,
) -> Dict[str, Any]:
    abf.setSweep(sweep, channel=channel, absoluteTime=False)
    x = np.asarray(abf.sweepX, dtype=float)
    v = np.asarray(abf.sweepY, dtype=float)
    cmd = np.asarray(abf.sweepC, dtype=float)
    rate_hz = float(abf.dataRate)

    step = _step_window_from_command(cmd, rate_hz)
    # fallback: whole sweep (for gap-free files with no command epochs)
    if step is None:
        onset, end, dI = 0, len(v) - 1, 0.0
    else:
        onset, end, dI = step

    base_pts = max(1, int(round(baseline_ms / 1000.0 * rate_hz)))
    b0 = max(0, onset - base_pts)
    b1 = max(b0 + 1, onset)
    v_rest = float(np.mean(v[b0:b1]))
    v_step_ss = float(np.mean(v[max(onset, end - max(3, int(0.2 * (end - onset + 1)))) : end + 1]))
    dv = v_step_ss - v_rest

    rin = math.nan
    if abs(dI) > 1e-9:
        rin = (dv / dI) * 1000.0  # mV/pA -> MOhm

    # Spike detection during step window only.
    spikes = _detect_spikes(x[onset : end + 1], v[onset : end + 1], threshold_mV=spike_threshold_mV)
    spikes = [onset + i for i in spikes]
    n_spikes = len(spikes)
    first_spike_t = float(x[spikes[0]]) if spikes else math.nan
    first_width = _spike_half_width_ms(x, v, spikes[0]) if spikes else math.nan
    spike_peak_times_s = [float(x[i]) for i in spikes]

    inj_dur_s = max(1e-9, float(x[end] - x[onset])) if end > onset else 1e-9
    firing_rate_hz = float(n_spikes / inj_dur_s)

    adaptation_idx = math.nan
    early_rate_hz = math.nan
    late_rate_hz = math.nan
    isi_ms: List[float] = []
    mean_isi_ms = math.nan
    first_isi_ms = math.nan
    last_isi_ms = math.nan
    if n_spikes >= 2:
        st = np.array([x[i] for i in spikes], dtype=float)
        isi_ms = (np.diff(st) * 1000.0).tolist()
        if isi_ms:
            mean_isi_ms = float(np.mean(isi_ms))
            first_isi_ms = float(isi_ms[0])
            last_isi_ms = float(isi_ms[-1])
        # Early vs late halves of the step interval.
        mid = x[onset] + 0.5 * inj_dur_s
        early = st[st <= mid]
        late = st[st > mid]
        if len(early) >= 2:
            early_rate_hz = float((len(early) - 1) / max(1e-9, early[-1] - early[0]))
        if len(late) >= 2:
            late_rate_hz = float((len(late) - 1) / max(1e-9, late[-1] - late[0]))
        if _finite(early_rate_hz) and _finite(late_rate_hz) and early_rate_hz > 0:
            adaptation_idx = late_rate_hz / early_rate_hz

    return {
        "sweep": sweep,
        "step_onset_s": float(x[onset]),
        "step_end_s": float(x[end]),
        "step_current_pA": float(dI),
        "rmp_mV": v_rest,
        "steady_voltage_mV": v_step_ss,
        "deltaV_mV": dv,
        "rin_mohm": rin,
        "spike_count": n_spikes,
        "spike_peak_times_s": spike_peak_times_s,
        "first_spike_time_s": first_spike_t,
        "first_spike_width_ms": first_width,
        "mean_isi_ms": mean_isi_ms,
        "first_isi_ms": first_isi_ms,
        "last_isi_ms": last_isi_ms,
        "isi_ms": isi_ms,
        "firing_rate_hz": firing_rate_hz,
        "early_rate_hz": early_rate_hz,
        "late_rate_hz": late_rate_hz,
        "adaptation_index_late_over_early": adaptation_idx,
    }


def summarize_recording(sweeps: Sequence[Mapping[str, Any]], neg_step_target_pA: float = -20.0, tol_pA: float = 5.0) -> Dict[str, Any]:
    # RMP across sweeps
    rmp = _nanmean([s.get("rmp_mV") for s in sweeps])

    # Rin from near -20 pA injections.
    neg = [
        s.get("rin_mohm")
        for s in sweeps
        if _finite(s.get("step_current_pA")) and abs(float(s["step_current_pA"]) - neg_step_target_pA) <= tol_pA
    ]
    rin_m20 = _nanmean(neg)

    # Rheobase: smallest positive step current with at least 1 spike.
    rheobase = math.nan
    rows = sorted(
        [s for s in sweeps if _finite(s.get("step_current_pA"))],
        key=lambda z: float(z["step_current_pA"]),
    )
    for s in rows:
        cur = float(s["step_current_pA"])
        if cur <= 0:
            continue
        if int(s.get("spike_count", 0)) >= 1:
            rheobase = cur
            break

    return {
        "rmp_mV_mean": rmp,
        "rin_mohm_at_minus20pA_mean": rin_m20,
        "rheobase_pA": rheobase,
        "spike_width_ms_mean": _nanmean([s.get("first_spike_width_ms") for s in sweeps]),
        "mean_isi_ms_mean": _nanmean([s.get("mean_isi_ms") for s in sweeps]),
        "adaptation_index_mean": _nanmean([s.get("adaptation_index_late_over_early") for s in sweeps]),
        "firing_rate_hz_mean": _nanmean([s.get("firing_rate_hz") for s in sweeps]),
    }


def extract_abf_file(path: Union[str, Path], *, channel: int = 0) -> Dict[str, Any]:
    p = Path(path).expanduser().resolve()
    abf = pyabf.ABF(str(p), loadData=True, cacheStimulusFiles=False)
    sweep_rows: List[Dict[str, Any]] = []
    for sweep in abf.sweepList:
        feat = extract_sweep_features(abf, int(sweep), channel=channel)
        feat["abfFilePath"] = str(p)
        feat["abfID"] = abf.abfID
        sweep_rows.append(feat)
    summary = summarize_recording(sweep_rows)
    summary["abfFilePath"] = str(p)
    summary["abfID"] = abf.abfID
    return {"summary": summary, "sweeps": sweep_rows}


def extract_from_metadata(metadata_path: Path, *, channel: int = 0) -> List[Dict[str, Any]]:
    rows = load_metadata_rows(metadata_path.expanduser().resolve())
    cc_rows = current_clamp_recordings(rows)
    out: List[Dict[str, Any]] = []
    for row in cc_rows:
        p = _abf_path_from_row(row)
        if not p:
            continue
        path = Path(p).expanduser().resolve()
        if not path.is_file():
            continue
        rec = extract_abf_file(path, channel=channel)
        rec["summary"]["protocol"] = row.get("protocol", "")
        out.append(rec)
    return out


def _to_csv_rows(records: Sequence[Mapping[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    summaries: List[Dict[str, Any]] = []
    sweeps: List[Dict[str, Any]] = []
    for rec in records:
        s = dict(rec.get("summary", {}))
        summaries.append(s)
        for sw in rec.get("sweeps", []):
            sweeps.append(dict(sw))
    return summaries, sweeps


def _write_csv(rows: Sequence[Mapping[str, Any]], path: Path) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: List[str] = []
    seen = set()
    for r in rows:
        for k in r.keys():
            if k not in seen:
                seen.add(k)
                fields.append(k)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if (isinstance(r.get(k), float) and not _finite(r.get(k))) else r.get(k)) for k in fields})


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract core current-clamp spike/excitability features."
    )
    parser.add_argument("input", type=Path, help="ABF file or metadata json/csv when --from-metadata")
    parser.add_argument("--from-metadata", action="store_true", help="Treat input as metadata export.")
    parser.add_argument("--channel", type=int, default=0, help="ADC channel index (default: 0)")
    parser.add_argument("--json", action="store_true", help="Write JSON output.")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output prefix path. Defaults near input stem.",
    )
    args = parser.parse_args()

    inp = args.input.expanduser().resolve()
    if args.from_metadata:
        records = extract_from_metadata(inp, channel=args.channel)
        base = args.output.expanduser().resolve() if args.output else (inp.parent / f"{inp.stem}_current_clamp_features")
    else:
        rec = extract_abf_file(inp, channel=args.channel)
        records = [rec]
        base = args.output.expanduser().resolve() if args.output else (inp.parent / f"{inp.stem}_current_clamp_features")

    if args.json:
        out_json = base.with_suffix(".json")
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(records, f, indent=2)
        print(f"Wrote {out_json}", file=sys.stderr)
        return

    summaries, sweeps = _to_csv_rows(records)
    out_summary = base.parent / f"{base.stem}_summary.csv"
    out_sweeps = base.parent / f"{base.stem}_sweeps.csv"
    _write_csv(summaries, out_summary)
    _write_csv(sweeps, out_sweeps)
    print(f"Wrote {out_summary}", file=sys.stderr)
    print(f"Wrote {out_sweeps}", file=sys.stderr)


if __name__ == "__main__":
    main()

