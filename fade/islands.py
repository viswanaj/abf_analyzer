"""Event island detection on sparse priors, ported from findIslands.m and amplitude helpers."""

from __future__ import annotations

import numpy as np

from .gaussian import gaussian_blur


def find_islands(s: np.ndarray, threshold: float) -> np.ndarray:
    """
    Return Nx2 array of [start, end] inclusive indices (0-based) for regions above threshold.
    Empty (0,2) array if none.
    """
    s = np.asarray(s, dtype=float).ravel()
    threshold = min(threshold, float(np.max(s)) / 2.0)
    mask = (s - threshold) > 0
    d = np.diff(mask.astype(int))
    boundaries = np.flatnonzero(np.abs(d) > 0)
    if boundaries.size == 0:
        return np.zeros((0, 2), dtype=int)
    if d[boundaries[0]] < 0:
        boundaries = boundaries[1:]
    if boundaries.size == 0:
        return np.zeros((0, 2), dtype=int)
    if d[boundaries[-1]] > 0:
        boundaries = boundaries[:-1]
    if boundaries.size == 0:
        return np.zeros((0, 2), dtype=int)
    pairs = boundaries.reshape(-1, 2)
    pairs[:, 0] = pairs[:, 0] + 1
    return pairs


def peak_s_amplitudes(s: np.ndarray, threshold: float, smooth: float = 0) -> np.ndarray:
    """Peak sample index (0-based) at start of each island."""
    smooths = np.asarray(s, dtype=float).ravel()
    if smooth > 0:
        smooths = gaussian_blur(smooths, smooth).ravel()
    ils = find_islands(smooths, threshold)
    if ils.size == 0:
        return np.array([], dtype=int)
    return ils[:, 0].astype(int)


def sum_s_amplitudes(s: np.ndarray, threshold: float, smooth: float = 0) -> np.ndarray:
    """Integrated amplitude per island (MATLAB sumSAmplitudes)."""
    smooths = np.asarray(s, dtype=float).ravel()
    if smooth > 0:
        smooths = gaussian_blur(smooths, smooth).ravel()
    slen = smooths.size
    ils = find_islands(smooths, threshold)
    if ils.size == 0:
        return np.array([], dtype=float)
    spans = ils.copy()
    for i in range(spans.shape[0]):
        x1, x2 = int(spans[i, 0]), int(spans[i, 1])
        while x1 > 0 and smooths[x1 - 1] < smooths[x1] and smooths[x1 - 1] > 0:
            x1 -= 1
        while x2 < slen - 1 and smooths[x2 + 1] < smooths[x2] and smooths[x2 + 1] > 0:
            x2 += 1
        spans[i, :] = [x1, x2]

    flat = spans.T.ravel(order="F")
    collision = np.diff(flat) == 0
    collision_idx = np.flatnonzero(collision[1::2])
    for j in collision_idx:
        row = int(j)
        smooths[spans[row, 1]] = 0.5 * smooths[spans[row, 1]]

    out = []
    for i in range(spans.shape[0]):
        x1, x2 = int(spans[i, 0]), int(spans[i, 1])
        out.append(float(np.sum(smooths[x1 : x2 + 1])))
    return np.array(out, dtype=float)
