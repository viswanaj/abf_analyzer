"""
Interactive explorer for non-membrane-test voltage-clamp ABFs.

This app is intended as a practical first pass for event hunting:
- Plot one sweep at a time for each VC recording.
- Detect inward/outward events using threshold crossings on baseline-subtracted current.
- Show per-event metrics so thresholds can be tuned iteratively.
"""

from __future__ import annotations

import argparse
import math
import sys
import threading
import time
import webbrowser
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import dash
import numpy as np
import plotly.graph_objects as go
import pyabf
from dash import Input, Output, dcc, html

from current_clamp_viewer import _apply_dark_theme, _recording_title_html, _recording_label, load_metadata_rows
from membrane_test_viewer import is_membrane_test_row


@dataclass
class Event:
    sweep: int
    polarity: str
    onset_idx: int
    peak_idx: int
    end_idx: int
    onset_s: float
    peak_s: float
    end_s: float
    duration_ms: float
    amplitude_pA: float
    prominence_pA: float
    baseline_pA: float
    area_pA_ms: float


def non_memtest_vc_recordings(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for row in rows:
        if row.get("_error"):
            continue
        if row.get("clamp_mode_inferred") != "voltage_clamp":
            continue
        if is_membrane_test_row(row):
            continue
        p = row.get("abfFilePath") or row.get("abffilepath") or row.get("abfilepath")
        if not p:
            continue
        if not Path(str(p)).expanduser().is_file():
            continue
        out.append(dict(row))
    return out


def _abf_path_from_row(row: Mapping[str, Any]) -> Path:
    p = row.get("abfFilePath") or row.get("abffilepath") or row.get("abfilepath")
    if not p:
        raise ValueError("Missing ABF path")
    return Path(str(p)).expanduser().resolve()


def _moving_average(y: np.ndarray, win_pts: int) -> np.ndarray:
    if win_pts <= 1:
        return y
    kernel = np.ones(win_pts, dtype=float) / float(win_pts)
    return np.convolve(y, kernel, mode="same")


def _mad_sigma(y: np.ndarray) -> float:
    med = float(np.median(y))
    mad = float(np.median(np.abs(y - med)))
    sigma = 1.4826 * mad
    if sigma <= 1e-12:
        sigma = float(np.std(y))
    return sigma


def detect_events(
    x: np.ndarray,
    y: np.ndarray,
    *,
    sweep: int,
    threshold_sigma: float = 5.0,
    prominence_sigma: float = 2.0,
    polarity: str = "both",
    min_duration_ms: float = 0.4,
    min_distance_ms: float = 1.0,
    smooth_ms: float = 0.2,
    baseline_window_ms: float = 30.0,
) -> List[Event]:
    """
    Detect threshold-crossing events on baseline-subtracted current trace.
    """
    dt = float(np.median(np.diff(x))) if len(x) > 1 else 0.0
    rate = (1.0 / dt) if dt > 0 else 0.0
    smooth_pts = max(1, int(round(smooth_ms / 1000.0 * rate))) if rate > 0 else 1
    min_pts = max(1, int(round(min_duration_ms / 1000.0 * rate))) if rate > 0 else 1
    min_dist_pts = max(1, int(round(min_distance_ms / 1000.0 * rate))) if rate > 0 else 1
    baseline_pts = max(3, int(round(baseline_window_ms / 1000.0 * rate))) if rate > 0 else 3

    # Robust detrend: remove local baseline first, then smooth residual.
    baseline_trace = _moving_average(y, baseline_pts)
    yc = _moving_average(y - baseline_trace, smooth_pts)
    sigma = _mad_sigma(yc)
    if sigma <= 0:
        return []
    thr = threshold_sigma * sigma
    prom_thr = prominence_sigma * sigma
    edge_level = max(1.0 * sigma, 0.5 * thr)

    def one_polarity(sign: float, label: str) -> List[Event]:
        s = sign * yc
        # Local extrema above threshold.
        cand = np.where((s[1:-1] > s[:-2]) & (s[1:-1] >= s[2:]))[0] + 1
        cand = [int(i) for i in cand if s[i] >= thr]
        if not cand:
            return []
        # Keep strongest peaks with refractory spacing.
        cand = sorted(cand, key=lambda i: s[i], reverse=True)
        selected: List[int] = []
        for i in cand:
            if all(abs(i - j) >= min_dist_pts for j in selected):
                selected.append(i)
        selected.sort()

        events: List[Event] = []
        n = len(s)
        for pk in selected:
            # Expand until near-baseline (edge_level) around peak.
            i = pk
            while i > 0 and s[i] > edge_level:
                i -= 1
            j = pk
            while j < n - 1 and s[j] > edge_level:
                j += 1
            if (j - i + 1) < min_pts:
                continue

            local = s[i : j + 1]
            baseline_local = float(np.min(local))
            prom = float(s[pk] - baseline_local)
            if prom < prom_thr:
                continue

            amp = float(y[pk] - baseline_trace[pk])
            area = float(np.trapz(y[i : j + 1] - baseline_trace[i : j + 1], x[i : j + 1]) * 1000.0)
            events.append(
                Event(
                    sweep=sweep,
                    polarity=label,
                    onset_idx=i,
                    peak_idx=pk,
                    end_idx=j,
                    onset_s=float(x[i]),
                    peak_s=float(x[pk]),
                    end_s=float(x[j]),
                    duration_ms=(float(x[j] - x[i]) * 1000.0),
                    amplitude_pA=amp,
                    prominence_pA=prom,
                    baseline_pA=float(baseline_trace[pk]),
                    area_pA_ms=area,
                )
            )
        return events

    out: List[Event] = []
    if polarity in ("inward", "both"):
        out.extend(one_polarity(-1.0, "inward"))
    if polarity in ("outward", "both"):
        out.extend(one_polarity(+1.0, "outward"))
    out.sort(key=lambda e: e.peak_s)
    return out


def _events_table(events: List[Event]) -> html.Div:
    cell = {"border": "1px solid #555", "padding": "6px 8px", "textAlign": "right"}
    left = {**cell, "textAlign": "left"}
    head = html.Tr(
        [
            html.Th("Event", style=left),
            html.Th("Polarity", style=left),
            html.Th("Onset (s)", style=cell),
            html.Th("Peak (s)", style=cell),
            html.Th("Duration (ms)", style=cell),
            html.Th("Amp (pA)", style=cell),
            html.Th("Prom (pA)", style=cell),
            html.Th("Area (pA·ms)", style=cell),
        ]
    )
    body = []
    for i, e in enumerate(events, start=1):
        body.append(
            html.Tr(
                [
                    html.Td(str(i), style=left),
                    html.Td(e.polarity, style=left),
                    html.Td(f"{e.onset_s:.4f}", style=cell),
                    html.Td(f"{e.peak_s:.4f}", style=cell),
                    html.Td(f"{e.duration_ms:.3f}", style=cell),
                    html.Td(f"{e.amplitude_pA:.3f}", style=cell),
                    html.Td(f"{e.prominence_pA:.3f}", style=cell),
                    html.Td(f"{e.area_pA_ms:.3f}", style=cell),
                ]
            )
        )

    inward = [e for e in events if e.polarity == "inward"]
    outward = [e for e in events if e.polarity == "outward"]
    summary = (
        f"Events: {len(events)} total "
        f"(inward={len(inward)}, outward={len(outward)})"
    )
    return html.Div(
        style={"marginBottom": "14px"},
        children=[
            html.Div(summary, style={"color": "#ddd", "marginBottom": "6px", "fontWeight": "600"}),
            html.Div(
                style={"maxHeight": "260px", "overflowY": "auto", "overflowX": "auto"},
                children=[
                    html.Table(
                        style={"borderCollapse": "collapse", "color": "#fff", "fontSize": "13px", "width": "100%"},
                        children=[html.Thead(head), html.Tbody(body)],
                    )
                ],
            ),
        ],
    )


def _figure_for_sweep(
    row: Mapping[str, Any],
    sweep: int,
    polarity: str,
    threshold_sigma: float,
    prominence_sigma: float,
    min_duration_ms: float,
    min_distance_ms: float,
    smooth_ms: float,
) -> Tuple[go.Figure, List[Event]]:
    abf = pyabf.ABF(str(_abf_path_from_row(row)), loadData=True, cacheStimulusFiles=False)
    abf.setSweep(sweep, channel=0, absoluteTime=False)
    x = np.asarray(abf.sweepX, dtype=float)
    y = np.asarray(abf.sweepY, dtype=float)
    events = detect_events(
        x,
        y,
        sweep=sweep,
        threshold_sigma=threshold_sigma,
        prominence_sigma=prominence_sigma,
        polarity=polarity,
        min_duration_ms=min_duration_ms,
        min_distance_ms=min_distance_ms,
        smooth_ms=smooth_ms,
    )

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x,
            y=y,
            mode="lines",
            name=f"sweep {sweep}",
            line=dict(color="#e0e0e0", width=1.3),
            hovertemplate="time: %{x:.4f} s<br>current: %{y:.3f} pA<extra></extra>",
        )
    )

    if events:
        for pol, color in (("inward", "#4fc3f7"), ("outward", "#ffb74d")):
            xs = [x[e.peak_idx] for e in events if e.polarity == pol]
            ys = [y[e.peak_idx] for e in events if e.polarity == pol]
            if xs:
                fig.add_trace(
                    go.Scatter(
                        x=xs,
                        y=ys,
                        mode="markers",
                        name=f"{pol} peaks",
                        marker=dict(color=color, size=8, symbol="x"),
                    )
                )

    title = _recording_title_html(row, abf) + (
        f"<br><span style='font-size:12px;font-weight:400;opacity:0.9'>"
        f"Sweep {sweep} | events={len(events)} | threshold={threshold_sigma:.2f}σ | "
        f"prom={prominence_sigma:.2f}σ"
        f"</span>"
    )
    ytitle = getattr(abf, "sweepLabelY", None) or "Clamp current (pA)"
    _apply_dark_theme(fig, title, ytitle, xaxis_title="Time (s, per sweep)")
    return fig, events


def run_dash(rows: List[Dict[str, Any]], host: str, port: int, open_browser: bool) -> None:
    if not rows:
        raise ValueError("No non-membrane-test voltage-clamp files found in metadata.")

    options = [{"label": _recording_label(r), "value": str(i)} for i, r in enumerate(rows)]
    first_abf = pyabf.ABF(str(_abf_path_from_row(rows[0])), loadData=False, cacheStimulusFiles=False)
    sweep_max = max(0, int(first_abf.sweepCount) - 1)
    fig0, ev0 = _figure_for_sweep(rows[0], 0, "both", 5.0, 2.0, 0.4, 1.0, 0.2)

    app = dash.Dash(__name__)
    app.title = "VC Event Explorer"
    app.layout = html.Div(
        style={"backgroundColor": "#000", "minHeight": "100vh", "padding": "12px", "fontFamily": "system-ui, sans-serif"},
        children=[
            html.Div(
                style={"display": "flex", "flexWrap": "wrap", "gap": "14px", "alignItems": "end", "marginBottom": "12px"},
                children=[
                    html.Div(
                        children=[
                            html.Label("Recording", style={"color": "#fff", "display": "block", "marginBottom": "4px"}),
                            dcc.Dropdown(id="recording", options=options, value="0", clearable=False, style={"minWidth": "320px"}),
                        ]
                    ),
                    html.Div(
                        children=[
                            html.Label("Sweep", style={"color": "#fff", "display": "block", "marginBottom": "4px"}),
                            dcc.Slider(id="sweep", min=0, max=sweep_max, step=1, value=0, tooltip={"always_visible": True}),
                        ],
                        style={"minWidth": "280px", "flex": "1"},
                    ),
                    html.Div(
                        children=[
                            html.Label("Polarity", style={"color": "#fff", "display": "block", "marginBottom": "4px"}),
                            dcc.Dropdown(
                                id="polarity",
                                options=[
                                    {"label": "Both", "value": "both"},
                                    {"label": "Inward", "value": "inward"},
                                    {"label": "Outward", "value": "outward"},
                                ],
                                value="both",
                                clearable=False,
                                style={"minWidth": "140px"},
                            ),
                        ]
                    ),
                    html.Div(
                        children=[
                            html.Label("Threshold (sigma)", style={"color": "#fff", "display": "block", "marginBottom": "4px"}),
                            dcc.Input(id="sigma", type="number", value=5.0, min=1.0, step=0.2, style={"width": "110px"}),
                        ]
                    ),
                    html.Div(
                        children=[
                            html.Label("Min duration (ms)", style={"color": "#fff", "display": "block", "marginBottom": "4px"}),
                            dcc.Input(id="mindur", type="number", value=0.4, min=0.05, step=0.05, style={"width": "110px"}),
                        ]
                    ),
                    html.Div(
                        children=[
                            html.Label("Min distance (ms)", style={"color": "#fff", "display": "block", "marginBottom": "4px"}),
                            dcc.Input(id="mindist", type="number", value=1.0, min=0.05, step=0.05, style={"width": "110px"}),
                        ]
                    ),
                    html.Div(
                        children=[
                            html.Label("Prominence (sigma)", style={"color": "#fff", "display": "block", "marginBottom": "4px"}),
                            dcc.Input(id="prom", type="number", value=2.0, min=0.5, step=0.1, style={"width": "110px"}),
                        ]
                    ),
                    html.Div(
                        children=[
                            html.Label("Smoothing (ms)", style={"color": "#fff", "display": "block", "marginBottom": "4px"}),
                            dcc.Input(id="smooth", type="number", value=0.2, min=0.0, step=0.05, style={"width": "110px"}),
                        ]
                    ),
                ],
            ),
            html.Div(id="event-table", children=_events_table(ev0)),
            dcc.Graph(id="graph", figure=fig0, style={"height": "78vh"}, config={"scrollZoom": True, "displayModeBar": True}),
        ],
    )

    @app.callback(
        Output("sweep", "max"),
        Output("sweep", "value"),
        Input("recording", "value"),
        Input("sweep", "value"),
    )
    def _update_sweep_bounds(rec_idx: str, current_sweep: int) -> Tuple[int, int]:
        abf = pyabf.ABF(str(_abf_path_from_row(rows[int(rec_idx)])), loadData=False, cacheStimulusFiles=False)
        max_sweep = max(0, int(abf.sweepCount) - 1)
        if current_sweep is None:
            return max_sweep, 0
        return max_sweep, min(int(current_sweep), max_sweep)

    @app.callback(
        Output("graph", "figure"),
        Output("event-table", "children"),
        Input("recording", "value"),
        Input("sweep", "value"),
        Input("polarity", "value"),
        Input("sigma", "value"),
        Input("mindur", "value"),
        Input("mindist", "value"),
        Input("prom", "value"),
        Input("smooth", "value"),
    )
    def _update(
        rec_idx: str,
        sweep: int,
        polarity: str,
        sigma: float,
        mindur: float,
        mindist: float,
        prom: float,
        smooth: float,
    ) -> Tuple[go.Figure, Any]:
        row = rows[int(rec_idx)]
        sig = 5.0 if sigma is None else float(sigma)
        md = 0.4 if mindur is None else float(mindur)
        mdis = 1.0 if mindist is None else float(mindist)
        pr = 2.0 if prom is None else float(prom)
        sm = 0.2 if smooth is None else float(smooth)
        sw = 0 if sweep is None else int(sweep)
        fig, events = _figure_for_sweep(row, sw, polarity or "both", sig, pr, md, mdis, sm)
        return fig, _events_table(events)

    url = f"http://{host}:{port}/"
    if open_browser:
        def _open() -> None:
            time.sleep(1.0)
            webbrowser.open(url)
        threading.Thread(target=_open, daemon=True).start()
    print(f"VC event explorer: open {url} (Ctrl+C to stop).", file=sys.stderr)
    app.run(host=host, port=port, debug=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Explore non-membrane-test VC recordings for inward/outward events.")
    parser.add_argument("metadata", type=Path, help="Path to abf_metadata.json or .csv")
    parser.add_argument("--host", default="127.0.0.1", help="Dash bind address.")
    parser.add_argument("--port", type=int, default=8052, help="Dash port (default: 8052).")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser.")
    args = parser.parse_args()

    rows = load_metadata_rows(args.metadata.expanduser().resolve())
    vc_rows = non_memtest_vc_recordings(rows)
    run_dash(vc_rows, args.host, args.port, open_browser=not args.no_browser)


if __name__ == "__main__":
    main()
