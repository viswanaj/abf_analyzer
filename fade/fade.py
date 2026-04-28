"""
FADE — fast automated deconvolution of EPSCs (FADE.m).
"""

from __future__ import annotations

from typing import Any, List, Optional, Sequence, Union

import numpy as np

from .gaussian import gaussian_detrend
from .mem_deconvolution import MEMDeconvolution


def filter_func(
    srate: float,
    t: np.ndarray,
    tau: Optional[float] = None,
    tau1: Optional[float] = None,
) -> np.ndarray:
    """Default EPSC-shaped kernel (FADE.filterFunc)."""
    t = np.asarray(t, dtype=float).ravel()
    scale = srate / 20e3
    if tau is None:
        tau = scale * 9.8
    if tau1 is None:
        tau1 = scale * 6.9
    et1 = np.exp(-t / tau1)
    et = np.exp(-t / tau)
    tt = tau + tau1
    f = ((1.0 - et1) * et) * (tt / tau1) ** (tau1 / tau) * tt / tau
    return f.reshape(-1, 1)


class FADE(MEMDeconvolution):
    def __init__(
        self,
        srate: float,
        data: np.ndarray,
        f: Optional[Union[np.ndarray, Sequence[Any]]] = None,
        reg_method: Optional[np.ndarray] = None,
        threshold: Optional[float] = None,
        smoothing: Optional[float] = None,
        *,
        use_t_mle: bool = True,
        rng: Optional[Union[np.random.Generator, int]] = None,
    ) -> None:
        data = np.asarray(data, dtype=float).ravel()
        if f is None or (isinstance(f, np.ndarray) and f.size == 0):
            f_arr = filter_func(srate, np.arange(175, dtype=float)).ravel()
        elif isinstance(f, tuple) and len(f) >= 1 and isinstance(f[0], int):
            n = int(f[0])
            rest = list(f[1:])
            t = np.arange(n, dtype=float)
            if len(rest) >= 2:
                f_arr = filter_func(srate, t, float(rest[0]), float(rest[1])).ravel()
            elif len(rest) == 1:
                f_arr = filter_func(srate, t, float(rest[0])).ravel()
            else:
                f_arr = filter_func(srate, t).ravel()
        else:
            f_arr = np.asarray(f, dtype=float).ravel()

        x = data - float(np.median(data))
        if float(np.sum(x * np.sign(x))) > float(np.sum(x * np.sign(-x))):
            x = -x
        data_proc = x.copy()
        bline = -gaussian_detrend(x, srate, 1.0, low_pass=True)

        if use_t_mle:
            try:
                from scipy.stats import t as student_t

                _df, loc, _sc = student_t.fit(data_proc + bline)
                bline = bline - loc
            except Exception:
                pass

        super().__init__(x + bline, f_arr, reg_method, threshold, smoothing, rng=rng)
        self.sampling_rate = float(srate)
        self.data = data_proc
        self.baseline = bline
        self.do_plot = False
        self.alpha_paths: List[Any] = []
        self.x_means: List[float] = []
        self.baseline_stats: List[np.ndarray] = []
        self.filter_estimates: List[np.ndarray] = []
        self.residual_means: List[float] = []
        self._append_stats()

    def _append_stats(self) -> None:
        self.x_means.append(float(np.mean(self._x)))
        self.baseline_stats.append(
            np.array([float(np.mean(self.baseline)), float(np.std(self.baseline))])
        )
        self.filter_estimates.append(self._f.copy())
        self.residual_means.append(float(np.mean(self.residual)))

    def update(self) -> None:
        self.reset_s()
        self.alpha = 1e3
        self.maximize_evidence_alpha_only()

        from .gaussian import gaussian_detrend

        smooth_resid = gaussian_detrend(
            self.residual, self.sampling_rate, self.threshold, low_pass=True
        )
        self.baseline = self.baseline - smooth_resid

        fnew = self.filter_estimate(method="lp", refine_peak=False, peak_position=25)
        fnew = fnew * (fnew > 0).astype(float)
        self._f = fnew.ravel()
        self.fr = self._f.size
        self._init_caches()

        self._append_stats()
        self._x = self.data + self.baseline
        self._init_caches()
        self.reset_s()
