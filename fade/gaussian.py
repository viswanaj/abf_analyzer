"""Gaussian blur and FFT detrend, ported from gaussianBlur.m / gaussianDetrend.m."""

from __future__ import annotations

import numpy as np


def gaussian_blur(s: np.ndarray, sigma: float) -> np.ndarray:
    s = np.asarray(s, dtype=float)
    res = s.copy()
    if sigma > 0:
        n = int(np.ceil(4 * sigma))
        sigma2 = sigma * sigma
        w = np.exp(-0.5 * (np.arange(-n, n + 1, dtype=float) ** 2) / sigma2) / np.sqrt(
            2 * np.pi * sigma2
        )
        w = w / np.sum(w)
        pad = np.concatenate([s.ravel(), np.zeros(2 * n)])
        filt = np.convolve(pad, w, mode="valid")
        res = filt[n : n + len(s.ravel())]
        assert len(res) == s.size
        res = res.reshape(s.shape)
    return res


def gaussian_detrend(
    data: np.ndarray,
    sampling: float,
    fcut,
    low_pass: bool = False,
) -> np.ndarray:
    """FFT Gaussian high-pass (default) or low-pass (``low_pass=True``), matching MATLAB."""
    data = np.asarray(data, dtype=float).ravel()
    n = data.size
    fftdata = np.fft.fft(data)
    T = n / sampling
    fcut = float(np.asarray(fcut).ravel()[0])
    edlen = int(np.floor(min(15 * T * fcut, n / 2)))
    if low_pass:
        edlen = int(n // 2)
    w = 1.0 - np.exp(-0.5 * ((np.arange(edlen + 1, dtype=float) / (T * fcut)) ** 2))
    if low_pass:
        w = 1.0 - w
    fftdata = fftdata.copy()
    fftdata[: edlen + 1] *= w
    if edlen > 0:
        fftdata[-edlen:] = np.conj(fftdata[edlen:0:-1])
    return np.reshape(np.fft.ifft(fftdata), data.shape).real
