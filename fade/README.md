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

## Tests

```bash
pytest tests/test_fade.py -v
```
