"""
Maximum-entropy deconvolution (MEMDeconvolution.m).
"""

from __future__ import annotations

from typing import Any, List, Optional, Tuple, Union

import numpy as np
from scipy import optimize
from scipy.interpolate import CubicSpline

from .approximate_inversion import invert as skilling_invert
from .islands import peak_s_amplitudes, sum_s_amplitudes


class MEMDeconvolution:
    def __init__(
        self,
        x: np.ndarray,
        f: np.ndarray,
        reg_method: Optional[np.ndarray] = None,
        threshold: Optional[float] = None,
        smoothing: Optional[float] = None,
        rng: Optional[Union[np.random.Generator, int]] = None,
    ) -> None:
        if isinstance(rng, int):
            self._rng = np.random.default_rng(rng)
        elif rng is not None:
            self._rng = rng
        else:
            self._rng = np.random.default_rng()
        self._x = np.asarray(x, dtype=float).ravel()
        self._f = np.asarray(f, dtype=float).ravel()
        self.xr = self._x.size
        self.xc = 1
        self.fr = self._f.size
        self.fc = 1

        if reg_method is None or (isinstance(reg_method, np.ndarray) and reg_method.size == 0):
            m0 = float(np.mean(self._x) / max(np.sum(self._f), 1e-30))
            m0 = max(m0, 1e-8)
            self.reg_method = np.array([1.0, m0], dtype=float)
        else:
            self.reg_method = np.asarray(reg_method, dtype=float).ravel()

        self.stop_method = 2
        self.threshold = 5.0 if threshold is None else float(threshold)
        self.smoothing = 0.0 if smoothing is None else float(smoothing)
        self.alpha = 100.0
        self.sigma2 = 1.0
        self.Gfactor = 2.0
        self.smaxiter = 100
        self.BStol = 0.01
        self.BSsteptol = 1e-5
        self.BSmaxrec = 6
        self.LMlastx = 0.01
        self.LMgtyp = 1.0
        self.LMmaxits = 125
        self.LMstep = 1.0
        self.LMpath: List[Any] = []

        self.FTx: Optional[np.ndarray] = None
        self.FTFx: Optional[np.ndarray] = None
        self.stored_dsd_u: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self.stored_g: Optional[float] = None

        self._init_caches()
        self.reset_s()

    @property
    def x(self) -> np.ndarray:
        return self._x

    @x.setter
    def x(self, v: np.ndarray) -> None:
        self._x = np.asarray(v, dtype=float).ravel()
        self.xr = self._x.size
        self._init_caches()

    @property
    def f(self) -> np.ndarray:
        return self._f

    @f.setter
    def f(self, v: np.ndarray) -> None:
        self._f = np.asarray(v, dtype=float).ravel()
        self.fr = self._f.size
        self._init_caches()

    @property
    def beta(self) -> float:
        return 1.0 / max(self.sigma2, 1e-30)

    @property
    def s(self) -> np.ndarray:
        return self._s

    @s.setter
    def s(self, v: np.ndarray) -> None:
        self._s = np.asarray(v, dtype=float).ravel()

    def _init_caches(self) -> None:
        if self._x.size == 0 or self._f.size == 0:
            return
        self.FTx = self.apply_ft(self._x)
        self.FTFx = self.apply_ftf(self._x)

    def reset_s(self) -> None:
        n = self._x.size
        self._s = np.ones(n, dtype=float) / n
        if self.reg_method.size > 1:
            self._s = np.ones(n, dtype=float) * float(self.reg_method[1])

    def apply_f(self, y: np.ndarray) -> np.ndarray:
        yv = np.asarray(y, dtype=float).ravel()
        fv = self._f.ravel()
        c = np.convolve(fv, yv, mode="full")
        return c[: self.xr].copy()

    def apply_ft(self, y: np.ndarray) -> np.ndarray:
        yv = np.asarray(y, dtype=float).ravel()
        fv = self._f.ravel()
        c = np.convolve(fv[::-1], yv, mode="full")
        start = len(fv) - 1
        return c[start : start + self.xr].copy()

    def apply_ftf(self, y: np.ndarray) -> np.ndarray:
        return self.apply_ft(self.apply_f(y))

    def h_entropy(self, ss: np.ndarray) -> float:
        if int(self.reg_method[0]) != 1:
            return 0.0
        M = max(float(self.reg_method[1]), 1e-12)
        ss = np.maximum(ss, 1e-300)
        return float(np.sum(ss * np.log(ss / M) - ss + M))

    def del_h(self, ss: np.ndarray) -> np.ndarray:
        if int(self.reg_method[0]) != 1:
            return np.zeros_like(ss)
        M = max(float(self.reg_method[1]), 1e-12)
        ss = np.maximum(ss, 1e-300)
        return np.log(ss / M)

    def apply_m(self, ss: np.ndarray, xx: np.ndarray) -> np.ndarray:
        return xx * ss

    def apply_sqrt_m(self, ss: np.ndarray, xx: np.ndarray) -> np.ndarray:
        return xx * np.sqrt(np.maximum(ss, 0.0))

    def apply_inv_m(self, ss: np.ndarray, xx: np.ndarray) -> np.ndarray:
        return xx / np.maximum(ss, 1e-300)

    def apply_a(self, s_: np.ndarray, x_: np.ndarray) -> np.ndarray:
        return self.apply_sqrt_m(
            s_, self.beta * self.apply_ftf(self.apply_sqrt_m(s_, x_))
        )

    def apply_inv_b(self, s_: np.ndarray, b_: np.ndarray) -> np.ndarray:
        def afun(x: np.ndarray) -> np.ndarray:
            return self.apply_a(s_, x.ravel())

        return self.alpha * skilling_invert(
            afun, b_.ravel(), self.alpha, 0.1, 250
        ).ravel()

    def apply_inv_k(self, s_: np.ndarray, b_: np.ndarray) -> np.ndarray:
        return self.apply_inv_b(
            s_, self.apply_sqrt_m(s_, self.apply_inv_b(s_, self.apply_sqrt_m(s_, b_)))
        ) / self.alpha

    def del_u(self, s_: np.ndarray) -> np.ndarray:
        assert self.FTx is not None
        return -self.beta * (self.FTx - self.apply_ftf(s_)) + self.alpha * self.del_h(s_)

    def get_dsd_u(
        self, s_: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        if self.stored_dsd_u is not None:
            return self.stored_dsd_u
        g = self.del_u(s_)
        ds = self.apply_inv_k(s_, -g)
        self.stored_dsd_u = (ds, g)
        return ds, g

    def approximate_g_alpha(self, s: np.ndarray, niter: int = 1) -> float:
        v = self._rng.standard_normal(s.shape)
        sm = 0.0
        for _ in range(niter):
            sm += float(v @ self.apply_inv_b(s, self.apply_a(s, v)))
        return sm / (niter * self.alpha)

    def cross_entropy(self, s_: np.ndarray) -> float:
        ds, g = self.get_dsd_u(s_)
        return -0.5 * float(g @ ds)

    def s_converge(self) -> None:
        iter_ = 1
        old_xg_ratio = 1.0
        alpha_damp = 1.0
        self.stored_dsd_u = None
        self.stored_g = None
        X = self.cross_entropy(self._s)
        G = self.approximate_g_alpha(self._s, 1)
        while (
            X >= G / (10 * self.Gfactor)
            and (old_xg_ratio / (X / max(G, 1e-30)) - 1.0) ** 2 >= 0.01
            and iter_ < self.smaxiter
        ):
            iter_ += 1
            old_xg_ratio = X / max(G, 1e-30)
            ds, g = self.get_dsd_u(self._s)
            self._s = self._s + alpha_damp * ds
            self.stored_dsd_u = None
            self.stored_g = None
            if int(self.reg_method[0]) == 1:
                self._s = np.maximum(self._s, np.sqrt(np.finfo(float).eps))
            X = self.cross_entropy(self._s)
            G = self.approximate_g_alpha(self._s, 1)

    def d_log_e_d_alpha(self) -> float:
        return -(self.h_entropy(self._s) - self.approximate_g_alpha(self._s, 1) / (2 * self.alpha))

    def grad_log_e1(self) -> np.ndarray:
        return np.array([self.alpha * self.d_log_e_d_alpha()])

    def lm_reset(self) -> None:
        self.BStol = 0.001
        self.BSsteptol = 1e-5
        self.BSmaxrec = 6
        self.LMlastx = 0.01
        self.LMgtyp = 1.0
        self.LMmaxits = 125
        self.LMstep = 1.0
        self.LMpath = []

    def line_minimize1(self, direction: np.ndarray, do_bisection: bool) -> np.ndarray:
        direction = np.asarray(direction, dtype=float).ravel()
        xlm = self.LMlastx / self.LMgtyp
        origparams = np.array([np.log(self.alpha)], dtype=float)

        def prod(scalar_x: float) -> Tuple[float, np.ndarray]:
            newp = origparams + scalar_x * direction
            self.alpha = float(np.clip(np.exp(newp[0]), 1e-12, 1e12))
            self.s_converge()
            ggx = -self.grad_log_e1()
            self.LMpath.append((scalar_x, float(direction @ ggx), self.alpha))
            dirggx = float(direction @ ggx)
            return dirggx, ggx

        def bisection(a: float, b: float, fa: float, fb: float, depth: int) -> float:
            c = (a + b) / 2.0
            nx = self._x.size
            denom = max(abs(fa), abs(fb))
            if abs(fa - fb) / max(denom, 1e-30) / max(nx, 1) < self.BStol or depth > self.BSmaxrec:
                ma, mb = abs(fa), abs(fb)
                s = ma + mb
                ma, mb = ma / max(s, 1e-30), mb / max(s, 1e-30)
                return mb * a + ma * b
            fc, _ = prod(c)
            if fc * fa < 0:
                return bisection(a, c, fa, fc, depth + 1)
            return bisection(c, b, fc, fb, depth + 1)

        scale_factor = np.sqrt(10.0)
        lm_max_alpha_scale = 1.0 / scale_factor
        xlm = min(-np.log(lm_max_alpha_scale) / max(abs(direction[0]), 1e-30), xlm)

        ms, _ = prod(xlm)
        its = 1
        x_a = xlm
        f_a = ms

        if ms < 0:
            x_b = x_a
            f_b = f_a
            while its <= self.LMmaxits:
                y = scale_factor * x_a
                y = x_a + min(
                    -np.log(lm_max_alpha_scale) / max(abs(direction[0]), 1e-30), y - x_a
                )
                mt, _ = prod(y)
                if mt >= 0:
                    x_b, f_b = y, mt
                    break
                x_a, f_a = y, mt
                its += 1
            else:
                x_b, f_b = y, mt
        elif ms > 0:
            x_b = x_a
            f_b = f_a
            while its <= self.LMmaxits:
                y = x_a / scale_factor
                mt, _ = prod(y)
                if mt <= 0:
                    x_b, f_b = y, mt
                    break
                x_a, f_a = y, mt
                its += 1
            else:
                x_b, f_b = y, mt
        else:
            x_b = x_a
            f_b = 0.0

        ams = abs(f_a)
        amt = abs(f_b)
        mm_denom = ams + amt
        mm = (ams * x_b + amt * x_a) / max(mm_denom, 1e-30)

        if do_bisection:
            if x_b > x_a:
                mm = bisection(x_a, x_b, f_a, f_b, 1)
            else:
                mm = bisection(x_b, x_a, f_b, f_a, 1)

        self.LMlastx = mm * self.LMgtyp
        newparams = origparams + mm * direction
        self.LMstep = float(np.linalg.norm(mm * direction)) / 3.0
        return newparams

    def maximize_evidence_alpha_only(self) -> None:
        self.s_converge()
        grad1 = -self.grad_log_e1()
        direction = -grad1.ravel()
        self.lm_reset()
        newparams = self.line_minimize1(direction, True)
        self.alpha = float(np.clip(np.exp(newparams[0]), 1e-12, 1e12))
        self.s_converge()

    @property
    def sparse_s(self) -> np.ndarray:
        a = self.amplitudes
        t = self.times
        out = np.zeros_like(self._x)
        for ti, ai in zip(t, a):
            out[int(ti)] = ai
        return out

    @property
    def reconstruction(self) -> np.ndarray:
        return self.apply_f(self.sparse_s)

    @property
    def residual(self) -> np.ndarray:
        return self._x - self.reconstruction

    @property
    def amplitudes(self) -> np.ndarray:
        return sum_s_amplitudes(self._s, self.threshold, self.smoothing)

    @property
    def times(self) -> np.ndarray:
        return peak_s_amplitudes(self._s, self.threshold, self.smoothing)

    def filter_estimate(
        self,
        *,
        method: str = "ls",
        filter_length: Optional[int] = None,
        peak_position: int = 25,
        refine_peak: bool = True,
    ) -> np.ndarray:
        flen = int(filter_length if filter_length is not None else len(self._f))
        sparse_s = self.sparse_s
        s_ss = np.fft.fft(sparse_s)
        xx = np.fft.fft(self._x)
        cax1 = np.fft.ifft(np.conj(s_ss) * xx)
        caa1 = np.fft.ifft(s_ss * np.conj(s_ss))
        nacf = len(caa1)
        flen = min(flen, nacf, len(cax1))
        lag_idx = np.abs(np.subtract.outer(np.arange(flen), np.arange(flen)))
        lag_idx = np.clip(lag_idx, 0, nacf - 1)
        m = np.real(caa1[lag_idx])
        b = np.real(cax1[:flen])

        if method.lower() == "ls":
            f = np.linalg.solve(m + 1e-12 * np.eye(flen), b)
        elif method.lower() == "lp":
            c = np.ones(flen)
            res = optimize.linprog(
                c,
                A_ub=-m,
                b_ub=-b,
                method="highs",
            )
            if not res.success:
                f = np.linalg.solve(m + 1e-12 * np.eye(flen), b)
            else:
                f = res.x
        else:
            raise ValueError(f"Unknown method {method!r}")

        peak_position = int(min(max(peak_position, 1), flen))
        I = int(np.argmax(f))
        f = f - float(np.min(f[0 : I + 1]))
        delta = int(peak_position - (I + 1))
        if delta > 0:
            f = np.concatenate([f[0] * np.ones(delta), f[:-delta]])
        elif delta < 0:
            f = np.concatenate([f[-delta - 1 :], f[-1] * np.ones(-delta)])
        pp = min(peak_position, len(f))
        f = f - max(0.0, float(np.min(f[0:pp])))
        f = f / max(np.max(f), 1e-30)

        if refine_peak:
            nx = 2 * flen
            iomegas = 2j * np.pi * np.concatenate(
                [np.arange(0, nx // 2), np.arange(-nx // 2, 0)]
            )
            fpadded = f[-1] * np.ones(nx)
            fpadded[:flen] = f
            ff = np.fft.fft(fpadded)
            df = np.real(np.fft.ifft(iomegas * ff))

            pts = np.arange(1, len(df) + 1, dtype=float)
            spl = CubicSpline(pts, df, extrapolate=True)

            def fzero(t: float) -> float:
                return float(spl(peak_position + t))

            try:
                shift = optimize.brentq(fzero, -2.0, 2.0, maxiter=50)
            except ValueError:
                shift = 0.0
            f = np.real(np.fft.ifft(ff * np.exp(-iomegas * shift / nx)))
            f = f[:flen]

        return f
