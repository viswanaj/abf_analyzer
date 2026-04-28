"""
Interactive Plotly browser for current-clamp ABF files listed in abf_metadata CSV/JSON.

Uses clamp_mode_inferred == \"current_clamp\" from the metadata export.

Default: Dash app loads one recording at a time (avoids running out of memory on large
collections). Use --export-html only for small datasets — it embeds every sweep of
every file in one HTML file.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import threading
import time
import webbrowser
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import plotly.graph_objects as go
import pyabf

# Traces for multiple sweeps on a black background
_SWEEP_COLORS: Tuple[str, ...] = (
    "#e0e0e0",
    "#4fc3f7",
    "#81c784",
    "#ffb74d",
    "#e57373",
    "#ba68c8",
    "#fff176",
    "#4dd0e1",
)


def load_metadata_rows(path: Path) -> List[Dict[str, Any]]:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Metadata file not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".json":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list):
            raise ValueError("JSON metadata must be a list of objects")
        return [dict(row) for row in data]

    if suffix == ".csv":
        with open(path, encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    raise ValueError(f"Unsupported metadata format: {suffix} (use .json or .csv)")


def _abf_path_from_row(row: Mapping[str, Any]) -> str:
    for key in ("abfFilePath", "abffilepath", "abfilepath"):
        v = row.get(key)
        if v:
            return str(v)
    return ""


def current_clamp_recordings(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for row in rows:
        if row.get("_error"):
            continue
        if row.get("clamp_mode_inferred") != "current_clamp":
            continue
        p = _abf_path_from_row(row)
        if not p:
            continue
        path = Path(str(p)).expanduser()
        if not path.is_file():
            continue
        out.append(dict(row))
    return out


def _recording_label(row: Mapping[str, Any]) -> str:
    return str(row.get("abfID") or Path(_abf_path_from_row(row)).stem)


def _first_nonempty(*vals: Any) -> str:
    for v in vals:
        if v is None:
            continue
        s = str(v).strip()
        if s:
            return s
    return ""


def _recording_title_html(row: Mapping[str, Any], abf: Any = None) -> str:
    label = _recording_label(row)
    protocol = _first_nonempty(
        row.get("protocol"),
        getattr(abf, "protocol", None),
    ) or "—"
    when = _first_nonempty(
        row.get("abfDateTimeString"),
        row.get("abfDateTime"),
        getattr(abf, "abfDateTimeString", None),
        getattr(abf, "abfDateTime", None),
    ) or "—"
    sub = (
        f"<span style='font-size:13px;font-weight:400;opacity:0.95'>"
        f"Protocol: {protocol}<br>"
        f"Recorded: {when}"
        f"</span>"
    )
    return f"<b>{label}</b><br>{sub}"


def _apply_dark_theme(
    fig: go.Figure,
    title_html: str,
    yaxis_title: str,
    *,
    xaxis_title: str = "Time (s)",
) -> None:
    fig.update_layout(
        title=dict(
            text=title_html,
            font=dict(color="white", size=16),
            x=0.02,
            xanchor="left",
            yanchor="top",
        ),
        paper_bgcolor="black",
        plot_bgcolor="black",
        font=dict(color="white", size=12),
        legend=dict(
            bgcolor="rgba(0,0,0,0.6)",
            bordercolor="white",
            borderwidth=1,
            font=dict(size=10),
        ),
        margin=dict(l=60, r=40, t=100, b=60),
        hovermode="x unified",
    )
    fig.update_xaxes(
        title=xaxis_title,
        showgrid=True,
        gridcolor="white",
        gridwidth=1,
        zeroline=True,
        zerolinecolor="white",
        zerolinewidth=1,
        linecolor="white",
        tickcolor="white",
        minor=dict(showgrid=False),
    )
    fig.update_yaxes(
        title=yaxis_title,
        showgrid=True,
        gridcolor="white",
        gridwidth=1,
        zeroline=True,
        zerolinecolor="white",
        zerolinewidth=1,
        linecolor="white",
        tickcolor="white",
        minor=dict(showgrid=False),
    )


def _append_sweep_traces(
    fig: go.Figure,
    abf: Any,
    label: str,
    *,
    continuous: bool,
) -> None:
    for sweep in abf.sweepList:
        abf.setSweep(sweep, channel=0, absoluteTime=continuous)
        x = np.asarray(abf.sweepX, dtype=float)
        y = np.asarray(abf.sweepY, dtype=float)
        color = _SWEEP_COLORS[sweep % len(_SWEEP_COLORS)]
        fig.add_trace(
            go.Scatter(
                x=x,
                y=y,
                mode="lines",
                name=f"sweep {sweep}",
                line=dict(color=color, width=1.2),
                hovertemplate=(
                    f"<b>{label}</b><br>sweep {sweep}<br>"
                    "time: %{x:.4f} s<br>"
                    f"{abf.sweepLabelY}: %{{y:.4f}}<extra></extra>"
                ),
            )
        )


def figure_from_row(row: Mapping[str, Any], *, continuous: bool = False) -> go.Figure:
    """Load one ABF and return a figure with all sweeps (memory: one file only)."""
    path = Path(_abf_path_from_row(row)).expanduser().resolve()
    label = _recording_label(row)

    abf = pyabf.ABF(
        str(path),
        loadData=True,
        cacheStimulusFiles=False,
    )

    fig = go.Figure()
    _append_sweep_traces(fig, abf, label, continuous=continuous)

    y_title = getattr(abf, "sweepLabelY", None) or "Membrane potential (mV)"
    title_html = _recording_title_html(row, abf)
    x_title = "Time (s, file timeline)" if continuous else "Time (s, per sweep)"
    _apply_dark_theme(fig, title_html, y_title, xaxis_title=x_title)
    return fig


def _add_traces_for_file(
    fig: go.Figure,
    row: Mapping[str, Any],
    visible: bool,
) -> None:
    path = Path(_abf_path_from_row(row)).expanduser().resolve()
    abf_id = str(row.get("abfID") or path.stem)

    abf = pyabf.ABF(
        str(path),
        loadData=True,
        cacheStimulusFiles=False,
    )

    for sweep in abf.sweepList:
        abf.setSweep(sweep, channel=0, absoluteTime=False)
        x = np.asarray(abf.sweepX, dtype=float)
        y = np.asarray(abf.sweepY, dtype=float)
        color = _SWEEP_COLORS[sweep % len(_SWEEP_COLORS)]
        fig.add_trace(
            go.Scatter(
                x=x,
                y=y,
                mode="lines",
                name=f"{abf_id} · sweep {sweep}",
                visible=visible,
                line=dict(color=color, width=1.2),
                hovertemplate=(
                    f"<b>{abf_id}</b><br>sweep {sweep}<br>"
                    "time: %{x:.4f} s<br>"
                    f"{abf.sweepLabelY}: %{{y:.4f}}<extra></extra>"
                ),
            )
        )
    # Note: static export uses per-sweep time only (Sweeps view).


def build_static_figure(
    rows: Sequence[Mapping[str, Any]],
    *,
    empty_message: str = "No recordings with valid abfFilePath found in metadata.",
    y_axis_fallback: str = "Membrane potential (mV)",
) -> go.Figure:
    """
    One HTML figure with every file embedded. High memory use; prefer the Dash app.
    """
    if not rows:
        raise ValueError(empty_message)

    fig = go.Figure()

    trace_file_index: List[int] = []
    n_files = len(rows)
    for file_idx, row in enumerate(rows):
        label = _recording_label(row)
        print(
            f"Loading traces ({file_idx + 1}/{n_files}): {label}",
            file=sys.stderr,
        )
        n_before = len(fig.data)
        _add_traces_for_file(fig, row, visible=(file_idx == 0))
        n_after = len(fig.data)
        trace_file_index.extend([file_idx] * (n_after - n_before))

    n_traces = len(fig.data)
    buttons: List[Dict[str, Any]] = []
    for file_idx, row in enumerate(rows):
        path = Path(_abf_path_from_row(row))
        label = str(row.get("abfID") or path.stem)
        vis = [trace_file_index[i] == file_idx for i in range(n_traces)]
        title_html = _recording_title_html(row, None)
        buttons.append(
            {
                "label": label[:48] + ("…" if len(label) > 48 else ""),
                "method": "update",
                "args": [
                    {"visible": vis},
                    {
                        "title": {
                            "text": title_html,
                            "font": {"color": "white", "size": 16},
                        }
                    },
                ],
            }
        )

    _apply_dark_theme(
        fig,
        _recording_title_html(rows[0], None),
        y_axis_fallback,
        xaxis_title="Time (s, per sweep)",
    )
    fig.update_layout(
        margin=dict(l=60, r=160, t=100, b=60),
        updatemenus=[
            dict(
                buttons=buttons,
                direction="down",
                showactive=True,
                x=1.02,
                xanchor="left",
                y=1.0,
                yanchor="top",
                bgcolor="rgba(30,30,30,0.95)",
                bordercolor="white",
                font=dict(color="white"),
            )
        ],
    )

    return fig


def _run_dash(ic_rows: List[Dict[str, Any]], *, host: str, port: int, open_browser: bool) -> None:
    import dash
    from dash import Input, Output, dcc, html
    from current_clamp_features import extract_abf_file

    if not ic_rows:
        raise ValueError(
            "No current-clamp recordings with valid abfFilePath found in metadata."
        )

    options = [
        {"label": _recording_label(row), "value": str(i)} for i, row in enumerate(ic_rows)
    ]

    _feat_cache: Dict[str, Dict[str, Any]] = {}

    def _cached_metrics(row: Mapping[str, Any]) -> Dict[str, Any]:
        p = Path(_abf_path_from_row(row)).expanduser().resolve()
        key = str(p)
        if key not in _feat_cache:
            _feat_cache[key] = extract_abf_file(p)
        return _feat_cache[key]

    _cell = {"border": "1px solid #555", "padding": "6px 10px", "textAlign": "right"}
    _cell_left = {**_cell, "textAlign": "left"}

    def _fmt(v: Any) -> str:
        if v is None:
            return "—"
        if isinstance(v, (int, np.integer)):
            return str(int(v))
        if isinstance(v, (float, np.floating)):
            if math.isnan(float(v)) or math.isinf(float(v)):
                return "—"
            return f"{float(v):.3f}"
        s = str(v)
        return s if s else "—"

    def _metrics_panel(row: Mapping[str, Any]) -> html.Div:
        rec = _cached_metrics(row)
        sweeps = rec.get("sweeps", [])
        summary = rec.get("summary", {})

        headers = [
            ("sweep", "Sweep"),
            ("step_current_pA", "I step (pA)"),
            ("rmp_mV", "RMP (mV)"),
            ("rin_mohm", "Rin (MΩ)"),
            ("spike_count", "Spikes"),
            ("first_spike_width_ms", "Width (ms)"),
            ("mean_isi_ms", "ISI (ms)"),
            ("firing_rate_hz", "Rate (Hz)"),
            ("adaptation_index_late_over_early", "Adapt idx"),
        ]

        head = html.Tr(
            [
                html.Th(label, style=_cell_left if key == "sweep" else _cell)
                for key, label in headers
            ]
        )
        body: List[Any] = []
        for s in sweeps:
            body.append(
                html.Tr(
                    [
                        html.Td(_fmt(s.get(key)), style=_cell_left if key == "sweep" else _cell)
                        for key, _label in headers
                    ]
                )
            )

        summary_row = {
            "sweep": "Summary",
            "step_current_pA": summary.get("rheobase_pA"),
            "rmp_mV": summary.get("rmp_mV_mean"),
            "rin_mohm": summary.get("rin_mohm_at_minus20pA_mean"),
            "spike_count": None,
            "first_spike_width_ms": summary.get("spike_width_ms_mean"),
            "mean_isi_ms": summary.get("mean_isi_ms_mean"),
            "firing_rate_hz": summary.get("firing_rate_hz_mean"),
            "adaptation_index_late_over_early": summary.get("adaptation_index_mean"),
        }
        body.append(
            html.Tr(
                [
                    html.Td(
                        _fmt(summary_row.get(key)),
                        style={
                            **(_cell_left if key == "sweep" else _cell),
                            "fontWeight": "600",
                            "backgroundColor": "#1a1a1a",
                        },
                    )
                    for key, _label in headers
                ]
            )
        )

        summary_text = (
            f"Rheobase={_fmt(summary.get('rheobase_pA'))} pA | "
            f"RMP={_fmt(summary.get('rmp_mV_mean'))} mV | "
            f"Rin@-20pA={_fmt(summary.get('rin_mohm_at_minus20pA_mean'))} MΩ"
        )
        return html.Div(
            style={"marginBottom": "16px"},
            children=[
                html.Div(
                    "Current-clamp metrics (per sweep + recording summary)",
                    style={"color": "#e0e0e0", "fontSize": "15px", "fontWeight": "600", "marginBottom": "6px"},
                ),
                html.Div(summary_text, style={"color": "#cfcfcf", "marginBottom": "8px"}),
                html.Div(
                    style={"maxHeight": "260px", "overflowY": "auto", "overflowX": "auto"},
                    children=[
                        html.Table(
                            style={
                                "borderCollapse": "collapse",
                                "color": "#fff",
                                "fontSize": "13px",
                                "width": "100%",
                                "maxWidth": "1200px",
                            },
                            children=[html.Thead(head), html.Tbody(body)],
                        )
                    ],
                ),
            ],
        )

    def _figure_with_annotations(row: Mapping[str, Any], *, continuous: bool) -> go.Figure:
        path = Path(_abf_path_from_row(row)).expanduser().resolve()
        label = _recording_label(row)
        abf = pyabf.ABF(str(path), loadData=True, cacheStimulusFiles=False)
        rec = _cached_metrics(row)
        sweep_map = {int(s.get("sweep", -1)): s for s in rec.get("sweeps", [])}

        fig = go.Figure()
        for sweep in abf.sweepList:
            sw = int(sweep)
            abf.setSweep(sw, channel=0, absoluteTime=continuous)
            x = np.asarray(abf.sweepX, dtype=float)
            y = np.asarray(abf.sweepY, dtype=float)
            color = _SWEEP_COLORS[sw % len(_SWEEP_COLORS)]
            fig.add_trace(
                go.Scatter(
                    x=x,
                    y=y,
                    mode="lines",
                    name=f"sweep {sw}",
                    line=dict(color=color, width=1.2),
                    hovertemplate=(
                        f"<b>{label}</b><br>sweep {sw}<br>"
                        "time: %{x:.4f} s<br>"
                        f"{abf.sweepLabelY}: %{{y:.4f}}<extra></extra>"
                    ),
                )
            )

            # Overlay detected spike peaks for each sweep.
            feat = sweep_map.get(sw, {})
            ts = feat.get("spike_peak_times_s") or []
            if ts:
                if continuous:
                    pts_x = np.array([float(t) + sw * float(abf.sweepIntervalSec) for t in ts], dtype=float)
                else:
                    pts_x = np.array([float(t) for t in ts], dtype=float)
                pts_y = np.interp(pts_x, x, y)
                fig.add_trace(
                    go.Scatter(
                        x=pts_x,
                        y=pts_y,
                        mode="markers",
                        name=f"sweep {sw} spikes",
                        marker=dict(color="#ff4d4d", size=7, symbol="x"),
                        showlegend=False,
                        hovertemplate=(
                            f"<b>{label}</b><br>sweep {sw} spike<br>"
                            "time: %{x:.4f} s<br>"
                            "Vm: %{y:.3f} mV<extra></extra>"
                        ),
                    )
                )

        # F/I inset (upper-right): injected current vs spike count.
        sweeps = rec.get("sweeps", [])
        fi_pts = [
            (float(s["step_current_pA"]), float(s.get("spike_count", 0)))
            for s in sweeps
            if isinstance(s.get("step_current_pA"), (int, float))
        ]
        if fi_pts:
            fi_pts.sort(key=lambda t: t[0])
            fi_x = [p[0] for p in fi_pts]
            fi_y = [p[1] for p in fi_pts]
            fig.add_trace(
                go.Scatter(
                    x=fi_x,
                    y=fi_y,
                    mode="lines+markers",
                    marker=dict(size=6, color="#ffd54f"),
                    line=dict(width=1.5, color="#ffd54f"),
                    name="F/I",
                    xaxis="x2",
                    yaxis="y2",
                    hovertemplate="I: %{x:.1f} pA<br>Spikes: %{y:.0f}<extra></extra>",
                )
            )
            fig.update_layout(
                xaxis2=dict(
                    domain=[0.70, 0.98],
                    anchor="y2",
                    title=dict(text="Current injected (pA)", font=dict(size=10)),
                    showgrid=True,
                    gridcolor="rgba(255,255,255,0.25)",
                    zeroline=False,
                    linecolor="white",
                    tickcolor="white",
                    color="white",
                    tickfont=dict(size=10),
                ),
                yaxis2=dict(
                    domain=[0.67, 0.98],
                    anchor="x2",
                    title=dict(text="# Spikes", font=dict(size=10)),
                    showgrid=True,
                    gridcolor="rgba(255,255,255,0.25)",
                    zeroline=False,
                    linecolor="white",
                    tickcolor="white",
                    color="white",
                    tickfont=dict(size=10),
                ),
            )

        y_title = getattr(abf, "sweepLabelY", None) or "Membrane potential (mV)"
        title_html = _recording_title_html(row, abf)
        x_title = "Time (s, file timeline)" if continuous else "Time (s, per sweep)"
        _apply_dark_theme(fig, title_html, y_title, xaxis_title=x_title)
        return fig

    app = dash.Dash(__name__)
    app.title = "Current-clamp ABF viewer"

    app.layout = html.Div(
        style={
            "backgroundColor": "#000",
            "minHeight": "100vh",
            "padding": "12px",
            "fontFamily": "system-ui, sans-serif",
        },
        children=[
            html.Div(
                style={"display": "flex", "flexWrap": "wrap", "gap": "16px", "alignItems": "center", "marginBottom": "12px"},
                children=[
                    html.Div(
                        children=[
                            html.Label("Recording", style={"color": "#fff", "display": "block", "marginBottom": "4px"}),
                            dcc.Dropdown(
                                id="recording-dropdown",
                                options=options,
                                value="0",
                                clearable=False,
                                style={"width": "100%", "minWidth": "280px", "maxWidth": "480px"},
                            ),
                        ]
                    ),
                    html.Div(
                        children=[
                            html.Label("Time base", style={"color": "#fff", "display": "block", "marginBottom": "4px"}),
                            dcc.RadioItems(
                                id="view-mode",
                                options=[
                                    {"label": "Sweeps", "value": "sweeps"},
                                    {"label": "Continuous", "value": "continuous"},
                                ],
                                value="sweeps",
                                inline=True,
                                style={"color": "#fff"},
                                inputStyle={"marginRight": "8px"},
                                labelStyle={"display": "inline-block", "marginRight": "18px"},
                            ),
                        ]
                    ),
                ],
            ),
            html.Div(id="metrics-panel", children=_metrics_panel(ic_rows[0])),
            dcc.Graph(
                id="abf-graph",
                figure=figure_from_row(ic_rows[0], continuous=False),
                style={"height": "85vh"},
                config={"scrollZoom": True, "displayModeBar": True},
            ),
        ],
    )

    @app.callback(
        Output("abf-graph", "figure"),
        Output("metrics-panel", "children"),
        Input("recording-dropdown", "value"),
        Input("view-mode", "value"),
    )
    def _update(idx: str, view_mode: str) -> Tuple[go.Figure, Any]:
        continuous = view_mode == "continuous"
        row = ic_rows[int(idx)]
        return _figure_with_annotations(row, continuous=continuous), _metrics_panel(row)

    url = f"http://{host}:{port}/"
    if open_browser:

        def _open() -> None:
            time.sleep(1.0)
            webbrowser.open(url)

        threading.Thread(target=_open, daemon=True).start()

    print(f"Current-clamp viewer: open {url} in your browser (Ctrl+C to stop).", file=sys.stderr)
    app.run(host=host, port=port, debug=False)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Interactive Plotly viewer for current-clamp ABFs from metadata export."
    )
    parser.add_argument(
        "metadata",
        type=Path,
        help="Path to abf_metadata.json or abf_metadata.csv",
    )
    parser.add_argument(
        "--export-html",
        type=Path,
        default=None,
        metavar="PATH",
        help=(
            "Write a single offline HTML with every file preloaded (uses a lot of RAM; "
            "the default Dash mode is safer for large datasets)."
        ),
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind address for Dash (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8050,
        help="Port for Dash (default: 8050).",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not open a browser tab when starting Dash.",
    )
    args = parser.parse_args()

    rows = load_metadata_rows(args.metadata)
    ic_rows = current_clamp_recordings(rows)

    if args.export_html is not None:
        print(
            "export-html: loading every recording into memory — use only for small sets.",
            file=sys.stderr,
        )
        fig = build_static_figure(ic_rows)
        fig.write_html(
            args.export_html.expanduser().resolve(),
            include_plotlyjs="cdn",
            config={"displayModeBar": True, "scrollZoom": True},
        )
        print(f"Wrote {args.export_html}", file=sys.stderr)
        return

    _run_dash(
        ic_rows,
        host=args.host,
        port=args.port,
        open_browser=not args.no_browser,
    )


if __name__ == "__main__":
    main()
