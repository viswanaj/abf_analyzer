"""
Run FADE on a voltage-clamp ABF recording (current trace).

Usage:
    python -m fade path/to/recording.abf [--sweep 0] [--channel 0] [--updates 6] [--threshold 5]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description="Run FADE deconvolution on an ABF VC trace.")
    parser.add_argument("abf", type=Path, help="Path to .abf file")
    parser.add_argument("--sweep", type=int, default=0, help="Sweep index (default: 0)")
    parser.add_argument("--channel", type=int, default=0, help="ADC channel index (default: 0)")
    parser.add_argument("--updates", type=int, default=6, help="Number of FADE.update() iterations")
    parser.add_argument("--threshold", type=float, default=5.0, help="Event detection threshold (MEM)")
    parser.add_argument(
        "--no-t-mle",
        action="store_true",
        help="Skip Student-t baseline MLE (faster, matches many MATLAB installs without Stats TB)",
    )
    parser.add_argument("--seed", type=int, default=0, help="RNG seed for reproducibility")
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Use only the first N samples (faster on long sweeps)",
    )
    args = parser.parse_args()

    try:
        import pyabf
    except ImportError:
        print("Install pyabf: pip install pyabf", file=sys.stderr)
        raise SystemExit(1) from e

    from fade import FADE

    path = args.abf.expanduser().resolve()
    if not path.is_file():
        print(f"Not found: {path}", file=sys.stderr)
        raise SystemExit(2)

    abf = pyabf.ABF(str(path), loadData=True, cacheStimulusFiles=False)
    abf.setSweep(args.sweep, channel=args.channel, absoluteTime=False)
    y = np.asarray(abf.sweepY, dtype=float)
    if args.max_samples is not None and args.max_samples > 0:
        y = y[: int(args.max_samples)].copy()
    rate_hz = float(abf.dataRate)

    print(f"File: {path.name}")
    print(f"abfID: {abf.abfID}  protocol: {getattr(abf, 'protocol', '')!s}")
    print(f"Sweep {args.sweep}  channel {args.channel}  {abf.sweepLabelY}  rate={rate_hz:.1f} Hz  n={len(y)}")

    F = FADE(
        rate_hz,
        y,
        use_t_mle=not args.no_t_mle,
        rng=args.seed,
    )
    F.threshold = args.threshold

    for k in range(args.updates):
        F.update()
        print(f"  update {k + 1}/{args.updates}: alpha={F.alpha:.6g}  events={len(F.times)}")

    t_idx = F.times
    amps = F.amplitudes
    print(f"\nDetected {len(t_idx)} event(s) (0-based sample indices).")
    if len(t_idx):
        t_ms = t_idx / rate_hz * 1000.0
        for i, (ix, a, tm) in enumerate(zip(t_idx, amps, t_ms)):
            print(f"  #{i + 1}:  index={ix}  t={tm:.3f} ms  amp_sum={a:.4f}")


if __name__ == "__main__":
    main()
