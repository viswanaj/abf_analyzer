from __future__ import annotations

from typing import Dict

import numpy as np


def summarize_event_window(x: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    """
    Minimal feature extractor for an event window around a candidate peak.
    """
    if len(x) == 0 or len(y) == 0:
        return {
            "amp_abs": 0.0,
            "duration_ms": 0.0,
            "area_abs": 0.0,
            "peak_to_peak": 0.0,
        }

    baseline = float(np.median(y))
    yc = y - baseline
    amp_abs = float(np.max(np.abs(yc)))
    peak_to_peak = float(np.max(y) - np.min(y))
    duration_ms = float((x[-1] - x[0]) * 1000.0) if len(x) > 1 else 0.0
    area_abs = float(np.trapz(np.abs(yc), x) * 1000.0)
    return {
        "amp_abs": amp_abs,
        "duration_ms": duration_ms,
        "area_abs": area_abs,
        "peak_to_peak": peak_to_peak,
    }
