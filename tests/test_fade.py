"""Tests for the FADE Python port."""

from __future__ import annotations

import numpy as np
from fade import FADE, filter_func
from fade.approximate_inversion import invert, tri_solve
from fade.gaussian import gaussian_blur
from fade.islands import find_islands, peak_s_amplitudes, sum_s_amplitudes
from fade.mem_deconvolution import MEMDeconvolution


def test_tri_solve_1x1() -> None:
    x = tri_solve(np.array([]), np.array([2.0]), np.array([]), np.array([4.0]))
    assert np.allclose(x, [2.0])


def test_skilling_invert_finite() -> None:
    dim = 16
    diag = np.linspace(0.5, 2.0, dim)
    theta = 0.1
    u = np.ones(dim)

    def afun(h: np.ndarray) -> np.ndarray:
        return diag * h.ravel()

    approx = invert(afun, u, theta, 0.1, 400).ravel()
    assert approx.shape == u.shape
    assert np.all(np.isfinite(approx))
    assert float(np.dot(approx, u)) > 0.0


def test_filter_func_defaults() -> None:
    f = filter_func(20_000.0, np.arange(10, dtype=float))
    assert f.shape == (10, 1)
    assert np.isfinite(f).all()
    assert float(np.max(f)) > float(np.min(f))


def test_gaussian_blur_identity() -> None:
    x = np.ones(20)
    assert np.allclose(gaussian_blur(x, 0.0), x)


def test_find_islands() -> None:
    s = np.array([0.0, 0.1, 2.0, 3.0, 0.1, 0.0])
    isl = find_islands(s, 1.0)
    assert isl.shape[0] >= 1


def test_mem_deconvolution_synthetic() -> None:
    rng = np.random.default_rng(0)
    xdim = 32
    fdim = 9
    sorig = np.zeros(xdim)
    p = rng.permutation(xdim)
    n_spikes = max(2, xdim // 10)
    sorig[p[:n_spikes]] = rng.random(n_spikes)
    f = np.zeros(2 * fdim)
    t = np.arange(fdim, dtype=float)
    f[:fdim] = np.exp(-0.5 * (6 * (t / (fdim - 1) - 0.5)) ** 2)
    f = f / (np.max(f) + 1e-9) * 0.5
    x = np.convolve(f, sorig, mode="full")[:xdim]
    sigma2 = 0.03**2
    x = x + np.sqrt(sigma2) * rng.standard_normal(xdim)

    m = MEMDeconvolution(x, f, threshold=3, smoothing=0, rng=0)
    m.sigma2 = sigma2
    m.alpha = 1e3
    m.maximize_evidence_alpha_only()
    assert np.isfinite(m.alpha)
    assert 1e-4 < m.alpha < 100.0
    assert len(m.times) >= 1


def test_fade_mem_golden_npz() -> None:
    """Load committed synthetic MEM snapshot (tests/fixtures/fade_mem_golden.npz)."""
    from pathlib import Path

    golden_path = Path(__file__).resolve().parent / "fixtures" / "fade_mem_golden.npz"
    data = np.load(golden_path)
    m = MEMDeconvolution(data["x"], data["f"], threshold=3, smoothing=0, rng=0)
    m.sigma2 = float(data["sigma2"])
    m.alpha = 1e3
    m.maximize_evidence_alpha_only()
    np.testing.assert_allclose(m.alpha, float(data["alpha_expected"]), rtol=0.05)
    np.testing.assert_array_equal(m.times, data["times_expected"])


def test_fade_runs_one_update() -> None:
    rng = np.random.default_rng(1)
    t = np.arange(120, dtype=float)
    k = np.exp(-t / 15) * (1 - np.exp(-t / 6))
    sig = np.roll(k / np.max(k) * 30, 40)
    x = sig + rng.standard_normal(len(sig)) * 1.5
    F = FADE(20_000.0, x, use_t_mle=False, rng=0)
    F.threshold = 2.0
    F.update()
    assert np.isfinite(F.alpha)
