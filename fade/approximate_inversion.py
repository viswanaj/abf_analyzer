"""
Approximate matrix inversion (Skilling/Gibbs), ported from approximateInversion.m.
"""

from __future__ import annotations

from typing import List

import numpy as np
from scipy import sparse


def tri_solve(a: np.ndarray, b: np.ndarray, c: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Solve T x = u for symmetric tridiagonal T with sub=a, main=b, super=c."""
    b = np.asarray(b, dtype=float).ravel()
    u = np.asarray(u, dtype=float).ravel()
    assert len(b) == len(u)
    ulen = len(u)
    if ulen > 1:
        a = np.asarray(a, dtype=float).ravel()
        c = np.asarray(c, dtype=float).ravel()
        assert len(a) == len(c) == len(b) - 1
        B = np.zeros((ulen, 3))
        B[:-1, 0] = a
        B[:, 1] = b
        B[1:, 2] = c
        d = np.array([-1, 0, 1])
        mat = sparse.spdiags(B.T, d, ulen, ulen, format="csc")
        return sparse.linalg.spsolve(mat, u)
    return u / b[0]


def invert(
    afun,
    u: np.ndarray,
    theta: float,
    tol: float,
    kmax: int,
) -> np.ndarray:
    """
    Approximate (A + theta I)^{-1} u for symmetric positive A, with Afun(h)=A@h.
    """
    u = np.asarray(u, dtype=float)
    if u.ndim == 1:
        r, c = int(u.size), 1
    else:
        r, c = int(u.shape[0]), int(u.shape[1]) if u.ndim > 1 else 1
    u_flat = u.ravel()

    def a_op(h: np.ndarray) -> np.ndarray:
        return np.asarray(afun(h.reshape(r, c)), dtype=float).ravel()

    g = u_flat.copy()
    u2 = float(g @ g)
    gn = float(np.linalg.norm(g))
    if gn < 1e-30:
        return np.zeros_like(u_flat).reshape(r, c)

    K = 1
    alpha: dict[int, float] = {1: u2}
    es_hist: List[np.ndarray] = [g / gn]
    gh: dict[int, float] = {}
    h_ah: dict[int, float] = {}
    lam: dict[int, float] = {}
    gam: dict[int, float] = {}

    t_main: List[float] = []
    t_off: List[float] = []
    tbar_main: List[float] = []
    tbar_off: List[float] = []
    uhat_list: List[float] = []
    vhat_list: List[float] = []

    Q = 1.0
    delta_q = 2.0 * tol
    h = g.copy()

    while K < kmax and abs(delta_q / Q) > tol:
        if K == 1:
            h = g.copy()
        else:
            h = g + gam[K - 1] * h

        gh[K] = float(g @ h)
        ah = a_op(h)
        denom = float(h @ ah)
        lam[K] = alpha[K] / max(denom, 1e-30)
        h_ah[K] = alpha[K] / lam[K]
        g = g - ah * (gh[K] / max(h_ah[K], 1e-30))
        g2 = float(g @ g)
        alpha[K + 1] = max(g2, 1e-30)
        es_hist.append(g / np.sqrt(max(g2, 1e-30)))
        gam[K] = alpha[K + 1] / max(alpha[K], 1e-30)

        if K == 1:
            t_main.append(h_ah[1] / gh[1] + theta)
        else:
            t_main.append(
                h_ah[K] / gh[K] + gam[K - 1] * h_ah[K - 1] / gh[K] + theta
            )
            t_off.append(-np.sqrt(alpha[K] / alpha[K - 1]) * h_ah[K - 1] / gh[K])
            tbar_off.append(-h_ah[K - 1] * h_ah[K] / alpha[K - 1])

        tbar_main.append(((1.0 + gam[K]) * h_ah[K] / alpha[K] + theta) * h_ah[K])

        if K == 1:
            uhat_list = [float(np.linalg.norm(u_flat))]
            vhat_list = [alpha[1] / lam[1]]
        else:
            uhat_list.append(0.0)
            vhat_list.append(0.0)

        uhat_a = np.array(uhat_list, dtype=float)
        vhat_a = np.array(vhat_list, dtype=float)
        ta = np.array(t_off, dtype=float) if t_off else np.zeros(0)
        tb = np.array(t_main, dtype=float)
        q = 0.5 * (uhat_a @ tri_solve(ta, tb, ta, uhat_a))

        tbo = np.array(tbar_off, dtype=float) if tbar_off else np.zeros(0)
        tbm = np.array(tbar_main, dtype=float)
        qstar = 0.5 * (vhat_a @ tri_solve(tbo, tbm, tbo, vhat_a))

        delta_q = (0.5 * u2 - qstar) / theta - q
        Q = q

        K += 1

    if not t_main:
        return np.zeros_like(u_flat).reshape(r, c)

    uhat_a = np.array(uhat_list, dtype=float)
    ta = np.array(t_off, dtype=float) if t_off else np.zeros(0)
    tb = np.array(t_main, dtype=float)
    tmp = tri_solve(ta, tb, ta, uhat_a)

    # Align with MATLAB es(1:K-1) == first len(t_main) directions (one pre-loop + appends)
    es_use = es_hist[: len(t_main)]
    if not es_use:
        es_use = [es_hist[0]]
    mats = np.column_stack(es_use) if len(es_use) > 1 else es_use[0].reshape(-1, 1)
    res = mats @ tmp
    return res.reshape(r, c)
