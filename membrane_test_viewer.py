"""
Dash viewer for voltage-clamp **Membrane Test** ABFs using abf_metadata CSV/JSON.

Selects rows where ``clamp_mode_inferred == \"voltage_clamp\"`` and the protocol or
file comment suggests a Membrane Test acquisition (substring match, case-insensitive).

Tracing and styling reuse :func:`current_clamp_viewer.figure_from_row` (sweep Y is
clamp current in pA for VC). Default HTTP port is 8051 so it can run alongside the
current-clamp viewer on 8050.
"""

from __future__ import annotations

import argparse
import math
import sys
import threading
import time
import webbrowser
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
import plotly.graph_objects as go
import pyabf

from current_clamp_viewer import (
    build_static_figure,
    figure_from_row,
    load_metadata_rows,
    _apply_dark_theme,
    _recording_label,
    _recording_title_html,
)

# Substrings matched case-insensitively against ``protocol`` and ``abfFileComment``.
_MEMBRANE_TEST_HINTS: tuple[str, ...] = (
    "membrane test",
    "membranetest",
    "mem test",
    "memtest",
    "membtest",
    "vc_membtest",
    "mt_membrane",
    "mt membrane",
)


def _metadata_text_blob(row: Mapping[str, Any]) -> str:
    parts = [
        row.get("protocol"),
        row.get("Protocol"),
        row.get("abfFileComment"),
        row.get("abffilecomment"),
    ]
    return " ".join(str(p) for p in parts if p).lower()


def is_membrane_test_row(row: Mapping[str, Any]) -> bool:
    blob = _metadata_text_blob(row)
    if not blob:
        return False
    return any(h.lower() in blob for h in _MEMBRANE_TEST_HINTS)


def membrane_test_recordings(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for row in rows:
        if row.get("_error"):
            continue
        if row.get("clamp_mode_inferred") != "voltage_clamp":
            continue
        if not is_membrane_test_row(row):
            continue
        p = row.get("abfFilePath") or row.get("abffilepath") or row.get("abfilepath")
        if not p:
            continue
        path = Path(str(p)).expanduser()
        if not path.is_file():
            continue
        out.append(dict(row))
    return out


def _abf_path_from_meta_row(row: Mapping[str, Any]) -> Path:
    p = row.get("abfFilePath") or row.get("abffilepath") or row.get("abfilepath")
    if not p:
        raise ValueError("Metadata row has no ABF path")
    return Path(str(p)).expanduser().resolve()


def figure_mean_sem_ci_waveform(row: Mapping[str, Any]) -> go.Figure:
    """
    Mean clamp-current waveform across sweeps (aligned per-sweep time), with
    shaded ±1 SEM (inner) and 95% CI (outer, *t*-based on sweep count).
    """
    from membrane_test_features import t_critical_975

    path = _abf_path_from_meta_row(row)
    label = _recording_label(row)
    abf = pyabf.ABF(str(path), loadData=True, cacheStimulusFiles=False)

    ys: List[np.ndarray] = []
    x0: Optional[np.ndarray] = None
    for sweep in abf.sweepList:
        abf.setSweep(sweep, channel=0, absoluteTime=False)
        y = np.asarray(abf.sweepY, dtype=float)
        x = np.asarray(abf.sweepX, dtype=float)
        if x0 is None:
            x0 = x
        L = min(len(x0), len(x), len(y))
        ys.append(y[:L])

    fig = go.Figure()
    y_title = "Clamp current (pA)"
    title_html = _recording_title_html(row, abf)

    if not ys:
        _apply_dark_theme(fig, title_html, y_title, xaxis_title="Time (s, per sweep)")
        return fig

    min_len = min(len(y) for y in ys)
    if min_len < 1:
        _apply_dark_theme(fig, title_html, y_title, xaxis_title="Time (s, per sweep)")
        return fig

    Y = np.stack([y[:min_len] for y in ys], axis=0)
    X = x0[:min_len]
    n = int(Y.shape[0])
    mean = np.mean(Y, axis=0)
    y_title = getattr(abf, "sweepLabelY", None) or "Clamp current (pA)"

    if n < 2:
        fig.add_trace(
            go.Scatter(
                x=X,
                y=mean,
                mode="lines",
                line=dict(width=2.2, color="#ffffff"),
                name="Mean (1 sweep)",
                hovertemplate=(
                    f"<b>{label}</b><br>mean: %{{y:.3f}}<br>time: %{{x:.4f}} s<extra></extra>"
                ),
            )
        )
        sub = (
            "<br><span style='font-size:12px;font-weight:400;opacity:0.9'>"
            "Mean waveform (single sweep; SEM / CI need ≥2 sweeps)</span>"
        )
        _apply_dark_theme(fig, title_html + sub, y_title, xaxis_title="Time (s, per sweep)")
        return fig

    sem = np.std(Y, axis=0, ddof=1) / math.sqrt(n)
    tc = t_critical_975(n - 1)
    ci_hi = mean + tc * sem
    ci_lo = mean - tc * sem
    sem_hi = mean + sem
    sem_lo = mean - sem

    fig.add_trace(
        go.Scatter(
            x=X,
            y=ci_hi,
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            legendgroup="ci",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=X,
            y=ci_lo,
            mode="lines",
            line=dict(width=0),
            fillcolor="rgba(130, 160, 255, 0.2)",
            fill="tonexty",
            legendgroup="ci",
            name="95% CI",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=X,
            y=sem_hi,
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            legendgroup="sem",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=X,
            y=sem_lo,
            mode="lines",
            line=dict(width=0),
            fillcolor="rgba(255, 255, 255, 0.3)",
            fill="tonexty",
            legendgroup="sem",
            name="±1 SEM",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=X,
            y=mean,
            mode="lines",
            line=dict(width=2.2, color="#ffffff"),
            name="Mean",
            hovertemplate=(
                f"<b>{label}</b><br>mean: %{{y:.3f}}<br>time: %{{x:.4f}} s<extra></extra>"
            ),
        )
    )

    sub = (
        f"<br><span style='font-size:12px;font-weight:400;opacity:0.9'>"
        f"Mean waveform (n={n} sweeps), inner band ±1 SEM, outer 95% CI</span>"
    )
    _apply_dark_theme(fig, title_html + sub, y_title, xaxis_title="Time (s, per sweep)")
    return fig


def _run_dash(rows: List[Dict[str, Any]], *, host: str, port: int, open_browser: bool) -> None:
    import dash
    from dash import Input, Output, dcc, html

    from membrane_test_features import (
        VIEWER_COLUMN_LABELS,
        extract_abf_file,
        nanmean_metrics,
        per_metric_mean_sem_ci,
    )

    if not rows:
        raise ValueError(
            "No voltage-clamp Membrane Test recordings with valid abfFilePath found. "
            "Check that metadata lists voltage_clamp files and that protocol or comment "
            f"contains one of: {', '.join(repr(h) for h in _MEMBRANE_TEST_HINTS)}."
        )

    options = [
        {"label": _recording_label(row), "value": str(i)} for i, row in enumerate(rows)
    ]

    _cell = {"border": "1px solid #555", "padding": "6px 10px", "textAlign": "right"}
    _cell_left = {**_cell, "textAlign": "left"}

    def _fmt_cell(key: str, val: Any) -> str:
        if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
            return "—"
        if key == "sweep":
            return str(int(val))
        return f"{float(val):.3f}"

    def _fmt_ci(lo: float, hi: float) -> str:
        if math.isnan(lo) or math.isnan(hi):
            return "—"
        return f"{lo:.3f} – {hi:.3f}"

    def _metrics_block(feats: List[Dict[str, Any]]) -> html.Div:
        means = nanmean_metrics(feats)
        msci = per_metric_mean_sem_ci(feats)
        head = html.Tr(
            [
                html.Th(label, style=_cell_left if key == "sweep" else _cell)
                for key, label in VIEWER_COLUMN_LABELS
            ]
        )
        body_rows: List[Any] = []
        for f in feats:
            body_rows.append(
                html.Tr(
                    [
                        html.Td(_fmt_cell(key, f.get(key)), style=_cell_left if key == "sweep" else _cell)
                        for key, _label in VIEWER_COLUMN_LABELS
                    ]
                )
            )
        mean_tr = html.Tr(
            [
                html.Td(
                    "Mean (all sweeps)" if key == "sweep" else _fmt_cell(key, means.get(key)),
                    style={
                        **_cell_left,
                        "fontWeight": "600",
                        "backgroundColor": "#1a1a1a",
                    }
                    if key == "sweep"
                    else {
                        **_cell,
                        "fontWeight": "600",
                        "backgroundColor": "#1a1a1a",
                    },
                )
                for key, _label in VIEWER_COLUMN_LABELS
            ]
        )
        sem_tr = html.Tr(
            [
                html.Td(
                    "SEM",
                    style={**_cell_left, "fontWeight": "600", "backgroundColor": "#141414"},
                )
            ]
            + [
                html.Td(
                    _fmt_cell(key, msci[key][1]),
                    style={
                        **_cell,
                        "fontWeight": "600",
                        "backgroundColor": "#141414",
                    },
                )
                for key, _label in VIEWER_COLUMN_LABELS[1:]
            ]
        )
        ci_tr = html.Tr(
            [
                html.Td(
                    "95% CI",
                    style={**_cell_left, "fontWeight": "600", "backgroundColor": "#141414"},
                )
            ]
            + [
                html.Td(
                    _fmt_ci(msci[key][2], msci[key][3]),
                    style={
                        **_cell,
                        "fontWeight": "600",
                        "backgroundColor": "#141414",
                    },
                )
                for key, _label in VIEWER_COLUMN_LABELS[1:]
            ]
        )
        return html.Div(
            style={"marginBottom": "16px"},
            children=[
                html.Div(
                    "Membrane test metrics (per sweep; mean, SEM, and 95% CI across sweeps for this recording)",
                    style={"color": "#e0e0e0", "fontSize": "15px", "fontWeight": "600", "marginBottom": "8px"},
                ),
                html.Div(
                    style={"maxHeight": "280px", "overflowY": "auto", "overflowX": "auto"},
                    children=[
                        html.Table(
                            style={
                                "borderCollapse": "collapse",
                                "color": "#fff",
                                "fontSize": "13px",
                                "width": "100%",
                                "maxWidth": "1200px",
                            },
                            children=[
                                html.Thead(head),
                                html.Tbody(body_rows + [mean_tr, sem_tr, ci_tr]),
                            ],
                        )
                    ],
                ),
            ],
        )

    _feat_cache: Dict[str, List[Dict[str, Any]]] = {}

    def _cached_feats(path: Path) -> List[Dict[str, Any]]:
        key = str(path)
        if key not in _feat_cache:
            _feat_cache[key] = extract_abf_file(path)
        return _feat_cache[key]

    first_path = _abf_path_from_meta_row(rows[0])
    first_feats = _cached_feats(first_path)

    app = dash.Dash(__name__)
    app.title = "Membrane Test (VC) viewer"

    app.layout = html.Div(
        style={
            "backgroundColor": "#000",
            "minHeight": "100vh",
            "padding": "12px",
            "fontFamily": "system-ui, sans-serif",
        },
        children=[
            html.Div(
                style={
                    "display": "flex",
                    "flexWrap": "wrap",
                    "gap": "16px",
                    "alignItems": "center",
                    "marginBottom": "12px",
                },
                children=[
                    html.Div(
                        children=[
                            html.Label(
                                "Recording",
                                style={"color": "#fff", "display": "block", "marginBottom": "4px"},
                            ),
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
                            html.Label(
                                "Time base",
                                style={"color": "#fff", "display": "block", "marginBottom": "4px"},
                            ),
                            dcc.RadioItems(
                                id="view-mode",
                                options=[
                                    {"label": "Sweeps", "value": "sweeps"},
                                    {"label": "Continuous", "value": "continuous"},
                                    {"label": "Mean ± SEM & 95% CI", "value": "mean_ci"},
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
            html.Div(id="metrics-panel", children=_metrics_block(first_feats)),
            dcc.Graph(
                id="abf-graph",
                figure=figure_from_row(rows[0], continuous=False),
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
    def _update(idx: str, view_mode: str) -> tuple[go.Figure, Any]:
        meta_row = rows[int(idx)]
        path = _abf_path_from_meta_row(meta_row)
        feats = _cached_feats(path)
        if view_mode == "mean_ci":
            fig = figure_mean_sem_ci_waveform(meta_row)
        else:
            fig = figure_from_row(meta_row, continuous=(view_mode == "continuous"))
        return fig, _metrics_block(feats)

    url = f"http://{host}:{port}/"
    if open_browser:

        def _open() -> None:
            time.sleep(1.0)
            webbrowser.open(url)

        threading.Thread(target=_open, daemon=True).start()

    print(
        f"Membrane Test (VC) viewer: open {url} in your browser (Ctrl+C to stop).",
        file=sys.stderr,
    )
    app.run(host=host, port=port, debug=False)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Interactive viewer for voltage-clamp Membrane Test ABFs from metadata export."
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
        help="Write one offline HTML (loads every file; high RAM). Default is Dash.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Dash bind address.")
    parser.add_argument(
        "--port",
        type=int,
        default=8051,
        help="Dash port (default: 8051).",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not open a browser tab when starting Dash.",
    )
    args = parser.parse_args()

    rows = load_metadata_rows(args.metadata)
    mt_rows = membrane_test_recordings(rows)

    if args.export_html is not None:
        print(
            "export-html: loading every recording into memory — use only for small sets.",
            file=sys.stderr,
        )
        fig = build_static_figure(
            mt_rows,
            empty_message=(
                "No voltage-clamp Membrane Test recordings with valid abfFilePath found."
            ),
            y_axis_fallback="Clamp current (pA)",
        )
        fig.write_html(
            args.export_html.expanduser().resolve(),
            include_plotlyjs="cdn",
            config={"displayModeBar": True, "scrollZoom": True},
        )
        print(f"Wrote {args.export_html}", file=sys.stderr)
        return

    _run_dash(
        mt_rows,
        host=args.host,
        port=args.port,
        open_browser=not args.no_browser,
    )


if __name__ == "__main__":
    main()
