# sarChangeDetection
Contains various change detectors for SAR imagery

## Installation

### From source (development)

This project is [uv](https://docs.astral.sh/uv/)-managed.

```powershell
uv sync
```

This creates `.venv/`, installs the package (editable) plus its runtime dependencies (`numpy`, `numba`, `scipy`) and the dev dependency `matplotlib` (for plotting during development), and makes `sarChangeDetection` importable.

### As a dependency from git

```powershell
pip install git+https://github.com/yapitsmejs/sarChangeDetection.git
# or with uv:
uv add "sar-change-detection @ git+https://github.com/yapitsmejs/sarChangeDetection.git"
```

This installs `numpy`, `numba`, and `scipy` (the declared runtime dependencies). The package then runs on its **NumPy/SciPy fallback** by default.

## Optional: GPU acceleration with CuPy

CuPy is **not** a declared dependency, because the correct wheel depends on the host's NVIDIA GPU and CUDA Toolkit version and cannot be chosen statically. Install it manually for your platform.

**With a CUDA Toolkit installed** (uses system CUDA, no bundled libs):

| CUDA major | Wheel |
|---|---|
| 11 | `cupy-cuda11x` |
| 12 | `cupy-cuda12x` |
| 13 | `cupy-cuda13x` |

```powershell
pip install cupy-cuda12x   # match your CUDA Toolkit major version (11 / 12 / 13)
```

**With an NVIDIA GPU but no CUDA Toolkit** (bundles CUDA libraries via PyPI):

```powershell
pip install "cupy-cuda12x[ctk]"   # use the major your driver supports; default 12
```

Determine your CUDA major from `nvcc --version` (Toolkit) or the "CUDA Version" line of `nvidia-smi` (driver-supported runtime). Only one cupy distribution may be installed at a time — uninstall any existing `cupy` / `cupy-cuda*` first.

When developing from a clone, the bundled `scripts/install_cupy.py` automates this detection and installation:

```powershell
uv run python scripts/install_cupy.py
```

(That script is not shipped in the wheel and is therefore unavailable to git-installed consumers — use the manual `pip install` steps above.)

## Usage

### Novák multi-polarization GLRT — `getTestStatistics`

Per-pixel generalized likelihood ratio test statistic for equality of the two local (windowed) polarimetric covariance matrices of a co-registered image pair (Conradsen et al. 2003 / Novák formulation).

```python
import numpy as np
from sarChangeDetection.novakMultiChannelCD import getTestStatistics

# img1, img2: co-registered (H, W, C) channel-last SAR images, same shape.
# Real or complex; NumPy or CuPy arrays.
stat = getTestStatistics(img1, img2, kernel_size=(3, 3))
# stat: (H, W) float64. Q in [0, 1]: Q = 1 => no change, Q -> 0 => strong change.
# Border pixels whose window does not fully overlap the image are NaN.
```

- **Channel-last** `(H, W, C)`; both images must share the same shape.
- **Odd positive kernel** `(kh, kw)` (enforced); looks `n = kh*kw`, needs `kh*kw >= C` for a non-singular covariance.
- **GPU auto-acceleration**: when a CUDA device is present, NumPy inputs are moved to the GPU and returned as a NumPy array (numpy in → numpy out); CuPy inputs stay on the GPU. CPU-only hosts use the NumPy/SciPy path. Enable the GPU via the CuPy section above.
- **Numerics**: the statistic is the full Conradsen (2003) complex-Wishart likelihood ratio `Q = |C1|^n1·|C2|^n2 / |Cpooled|^(n1+n2)` (determinants raised to the per-population look counts), evaluated in log-space via `slogdet` (`Q = exp(n1·log|det C1| + n2·log|det C2| - (n1+n2)·log|det Cpooled|)`) so the per-pixel determinants are never materialized and cannot overflow even for large-amplitude, high-channel / high-look-count data. The materialized full-ratio form `|C1|^n1·|C2|^n2/|Cpooled|^(n1+n2)` has `O(amp**(2C·(n1+n2)))` intermediates (`det ~ amp**(2C)`, so `det^n ~ amp**(2C·n)` and `detP^(n1+n2) ~ amp**(2C·(n1+n2))`) that overflow float64 (~1.8e308) once `2C·(n1+n2)·log10(amp) ~ 308` (e.g. C ≥ 4 at n1+n2 ~ 18 and linear-scale backscatter ~1e8), yielding `inf/inf = NaN` across the map; log-space with the exponents applied to the logs avoids this. Inputs are still promoted to float64 / complex128 for LU pivot-log accuracy and to coerce integer backscatter rasters; the output map is float64 regardless.

### Novák GLRT on two sample populations — `getSingleTestStatistic`

The same Conradsen/Novák statistic as above, but evaluated **once** over two explicit sample populations rather than per-window over an image. Given two `(n, C)` sample matrices, it forms each population's C×C sample covariance and returns the scalar Q.

```python
import numpy as np
from sarChangeDetection.novakMultiChannelCD import getSingleTestStatistic

# x1, x2: (n1, C) and (n2, C) multi-channel samples (looks × channels).
# n1 and n2 need not be equal. NumPy arrays; real or complex.
q = getSingleTestStatistic(x1, x2)
# q: numpy.float32 scalar. Q in [0, 1]: Q = 1 => no change, Q -> 0 => strong change.
```

- **Not the per-pixel map**: this is the population form of the statistic (no windowing, no NaN border). It is NumPy-only — no CuPy/GPU dispatch.
- **Unequal looks supported**: `n1 != n2` is fine; the pooled covariance is the looks-weighted average `(n1*C1 + n2*C2)/(n1+n2)`, and the determinant exponents are `n1`, `n2`, `n1+n2` respectively (the full Conradsen GLRT, not the `1/n`-root ratio).
- **Same numerics** as `getTestStatistics` (float64/complex128 promotion before determinants; only the final scalar is cast to float32) and the same Hermitian covariance (`conj` is a no-op for real inputs). Needs `n >= C` per population for a non-singular covariance.

## Verification

```powershell
uv run python -m sarChangeDetection.novakMultiChannelCD.getTestStatistics
```

Runs two self-checks: the CuPy-vs-NumPy `getTestStatistics` equivalence (skipped with `no GPU` on CPU-only hosts) and the NumPy `getSingleTestStatistic`-vs-`getTestStatistics` single-pixel equivalence (runs on every host). Run this after touching the GLRT code.