# FADE — Python port

Python reimplementation of [FADE](https://github.com/andorardo/fade) (Fast automated blind deconvolution of multi-phasic EPSCs).

- **Original:** MATLAB, Daniel Andor-Ardó, BSD-3-Clause (`LICENSE`).
- **Paper:** [PLoS ONE 2012](https://doi.org/10.1371/journal.pone.0038198).

## Usage

```python
import numpy as np
from fade import FADE

sr = 20_000.0
data = np.loadtxt("your_trace.csv")  # example
F = FADE(sr, data, use_t_mle=False)
for _ in range(6):
    F.update()
amps = F.amplitudes
times = F.times  # sample indices (0-based)
```

Pass a custom initial filter as a 1D array for the third argument, or `None` for the default EPSC-shaped kernel.

## Dependencies

`numpy`, `scipy`

## ABF (voltage clamp)

Use the measured **current** trace (typical VC: ADC units `pA`). From the repo root:

```bash
python -m fade /path/to/recording.abf --sweep 0 --updates 6 --no-t-mle
```

`--no-t-mle` matches setups without MATLAB’s `mle` stats step and is a bit faster. Use `--max-samples 20000` to crop long sweeps for quicker runs. Tune `--threshold` (MEM island threshold on the sparse prior) if you get too few or too many events.

## Tests

```bash
pytest tests/test_fade.py -v
```
