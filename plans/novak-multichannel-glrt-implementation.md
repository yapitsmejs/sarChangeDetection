# Implement Novák multi-polarization GLRT — `getTestStatistics`

## Context

The skeleton at `src/sarChangeDetection/novakMultiChannelCD/getTestStatistics.py`
(public `getTestStatistics` + private helpers, all `raise NotImplementedError`) needs real
bodies. The user provided a working reference at `temp/novakMultiChannelCD.py` that runs the
GLRT on a co-registered image pair with a given kernel. This plan implements the algorithm in the
project's intended structure (src-layout, NumPy/CuPy-agnostic, scipy as a declared dependency,
cupy NOT a declared dependency), reconciling three places where the reference conflicts with the
skeleton contract. The decisions below were confirmed with the user.

A **future, separate** plan will extend the GLRT to two arrays of unknown/differing sizes. The
structure chosen here keeps that extension cheap: the statistic core is decoupled from the
spatial windowing and is shape-agnostic over leading dims + takes per-image look counts.

### Confirmed design decisions (vs. the reference)
1. **Statistic form — raw ratio (match reference).** Return `Q = det(C1)·det(C2) / det(Cpooled)²`
   where `Cpooled = (n1·C1 + n2·C2)/(n1+n2)`. Q ∈ [0,1], Q=1 ⇒ no change, smaller ⇒ stronger change.
   - This **contradicts** the current skeleton docstring line "Larger values indicate stronger
     evidence of change." → must be flipped to "Smaller values indicate stronger evidence of
     change (Q=1 ⇒ no change; Q→0 ⇒ strong change)."
2. **Edge handling — valid region only, NaN border (not the reference's `same`/zero-fill).**
   Convolve in `mode='valid'` so every output pixel is backed by a fully-overlapping window
   (no zero-padded partial windows → no biased/singular border covariances). Embed the valid
   `(Hv, Wv)` result into a full `(H, W)` array initialized to NaN, offset by
   `((kh-1)//2, (kw-1)//2)` to center the window.
   **Kernel sizes MUST be odd** (positive odd integers for both `kh` and `kw`) — this guarantees a
   well-defined, symmetric window center and removes the even-kernel centering ambiguity entirely.
   Even kernel sizes are rejected with a `ValueError` (see validation in `getTestStatistics`).
3. **Covariance — Hermitian `x·xᴴ` (not the reference's no-conjugate matmul).** Form the per-pixel
   outer product as `x[..., :, None] * conj(x)[..., None, :]`. `conj` is a no-op for real arrays, so
   **real amplitude images work unchanged** while complex polarimetric data gets the correct
   positive-semidefinite Wishart covariance (real, non-negative determinant). Deviation from the
   reference is intentional and noted in the module docstring.

### Look-count / weighting
For a same-shape pair with one shared kernel, `n1 = n2 = n = kh*kw`, so
`Cpooled = (C1+C2)/2` exactly — i.e. the implementation is numerically identical to the reference
for the supported case. Keeping `n1, n2` parameters in `_glrt_statistic` (rather than hard-coding
the `/2`) is the cheap hook for the future variable-size plan, where looks may differ.

## File to modify

### `src/sarChangeDetection/novakMultiChannelCD/getTestStatistics.py`

Replace the four `raise NotImplementedError` bodies. No other files change (`__init__.py` already
exports `getTestStatistics`; pyproject already declares scipy; cupy stays out of deps).

**Module docstring** — drop "Skeleton only"; add a short note that the statistic is the raw
Conradsen-style ratio Q (smaller ⇒ more change), covariance is Hermitian, edges are valid-only
with NaN border, and that unequal-size support is a future extension.

**`_get_array_namespace(img1, img2)`** — backend detection mirroring the reference's
`_HAVE_CUPY_GPU` gate:
```python
def _get_array_namespace(img1, img2):
    import numpy as np
    def _is_cupy(a):
        try:
            import cupy as cp
            return isinstance(a, cp.ndarray)
        except ImportError:
            return False
    c1, c2 = _is_cupy(img1), _is_cupy(img2)
    if c1 != c2:
        raise ValueError("img1 and img2 must use the same array backend (both numpy or both cupy)")
    if c1:
        import cupy as cp
        if cp.cuda.runtime.getDeviceCount() == 0:
            raise RuntimeError("cupy arrays provided but no CUDA device is available")
        return cp
    return np
```

**`_local_sample_covariances(img1, img2, kernel_size, xp, convolve2d)`** — form Hermitian outer
products, convolve each `C×C` channel map with `ones(kernel)` in `mode='valid'`, divide by `n`:
```python
def _local_sample_covariances(img1, img2, kernel_size, xp, convolve2d):
    kh, kw = kernel_size
    n = kh * kw
    stack = xp.stack([img1, img2], axis=0)              # (2,H,W,C)
    x  = stack[..., :, None]                            # (2,H,W,C,1)
    xH = xp.conj(stack[..., None, :])                   # (2,H,W,1,C)  (no-op for real)
    outer = x * xH                                      # (2,H,W,C,C)
    kernel = xp.ones((kh, kw), dtype=outer.real.dtype)
    H, W, C = img1.shape
    Hv, Wv = H - kh + 1, W - kw + 1
    cov = xp.zeros((2, Hv, Wv, C, C), dtype=outer.dtype)
    for s in range(2):
        for i in range(C):
            for j in range(C):
                cov[s, :, :, i, j] = convolve2d(
                    outer[s, :, :, i, j], kernel, mode='valid')
    cov /= n
    return cov                                          # (2,Hv,Wv,C,C)
```
(`mode='valid'` needs no `boundary`/`fillvalue`; pass it only if the backend requires it.)
Triple loop is `2·C²` convolutions (18 for C=3) — faithful to the reference and simple; an
integral-image / separable-sum vectorization is noted as a future optimization, not done now.

**`_glrt_statistic(cov1, cov2, n1, n2, xp)`** — elementwise over leading dims, det on last two:
```python
def _glrt_statistic(cov1, cov2, n1, n2, xp):
    pooled = (n1 * cov1 + n2 * cov2) / (n1 + n2)        # == (cov1+cov2)/2 when n1==n2
    det1 = xp.linalg.det(cov1)                          # (...,) over leading dims
    det2 = xp.linalg.det(cov2)
    detP = xp.linalg.det(pooled)
    return (det1 * det2) / (detP ** 2)
```
`np.linalg.det` / `cp.linalg.det` both operate on the last two axes of a stacked array, returning
the leading shape. Hermitian ⇒ det is real up to rounding; the caller takes `xp.real(...)`.

**`getTestStatistics(img1, img2, kernel_size=(3, 3))`** — wire it together; pick the backend's
`convolve2d` (scipy for numpy, cupyx for cupy); validate shapes; embed valid result in a NaN-padded
full map:
```python
def getTestStatistics(img1, img2, kernel_size=(3, 3)):
    xp = _get_array_namespace(img1, img2)
    if xp.__name__ == "cupy":
        from cupyx.scipy.signal import convolve2d as conv2d
    else:
        from scipy.signal import convolve2d as conv2d
    if img1.shape != img2.shape:
        raise ValueError("img1 and img2 must have the same shape")
    if img1.ndim != 3:
        raise ValueError("expected (H, W, C) channel-last arrays")
    kh, kw = kernel_size
    H, W, C = img1.shape
    # kernel sizes MUST be odd and positive: symmetric, well-defined window center.
    if not (isinstance(kh, (int, np.integer)) and isinstance(kw, (int, np.integer))
            and kh > 0 and kw > 0 and kh % 2 == 1 and kw % 2 == 1):
        raise ValueError("kernel_size must be a pair of positive odd integers (kh, kw)")
    Hv, Wv = H - kh + 1, W - kw + 1
    if Hv <= 0 or Wv <= 0:
        raise ValueError("kernel_size larger than image extent")
    n = kh * kw
    # n < C => singular covariance => det 0 => NaN/inf stats; documented, not hard-failed
    cov = _local_sample_covariances(img1, img2, kernel_size, xp, conv2d)  # (2,Hv,Wv,C,C)
    ratio = _glrt_statistic(cov[0], cov[1], n, n, xp)                      # (Hv,Wv)
    out = xp.full((H, W), xp.nan, dtype=float)
    off_h, off_w = (kh - 1) // 2, (kw - 1) // 2
    out[off_h:off_h + Hv, off_w:off_w + Wv] = xp.real(ratio)
    return out                                            # (H,W) float, NaN at borders
```

### Docstring fix (mandatory, in the same file)
- Public `getTestStatistics`: change "Larger values indicate stronger evidence of change." →
  "Smaller values indicate stronger evidence of change (Q=1 ⇒ no change; Q→0 ⇒ strong change).
  Border pixels whose window does not fully overlap the image are NaN." Keep the rest.
- Public `getTestStatistics` `kernel_size` param docstring: note that `kh` and `kw` **must be
  positive odd integers** (enforced).
- `_glrt_statistic`: replace "The precise statistic form is left open." with the pinned form
  `Q = det(C1)·det(C2)/det(Cpooled)²`, `Cpooled = (n1·C1+n2·C2)/(n1+n2)`, noting it reduces to the
  reference's `(C1+C2)/2` when n1==n2.

## Notes / preconditions (document in docstrings, don't enforce hard)
- **Looks ≥ channels**: needs `kh*kw ≥ C` for a non-singular covariance; otherwise det=0 and stats
  degenerate to NaN/inf at those pixels.
- **Real vs complex**: `conj` makes the Hermitian path identical to the real-amplitude path — no
  branching needed. Real inputs yield real Q directly; complex inputs yield real Q after
  `xp.real` (tiny imaginary rounding discarded).
- **Numerics**: Q is nominally ∈[0,1] but may slightly exceed 1 due to floating error; not clamped,
  matching the reference. Border = NaN by construction.
- **Odd kernels required**: `kernel_size` must be positive odd integers for both axes — enforced at
  entry with a `ValueError`. This guarantees a symmetric window center (offset `floor((k-1)/2)`).

## Forward-looking (NOT implemented now)
The future variable-size plan will pass two arrays of differing spatial extent and possibly
differing look counts. `_glrt_statistic(cov1, cov2, n1, n2)` is already shape-agnostic over leading
dims and look-weighted, so it will be reusable as-is; only `_local_sample_covariances` (which
assumes co-registered equal shapes) and the public signature will need to change then. This plan
intentionally keeps the current `(img1, img2, kernel_size)` contract.

## Verification
Run under the NumPy fallback (no cupy required). On this machine, prefix uv commands with
`--native-tls` (or `UV_NATIVE_TLS=true`).
```powershell
uv run python -c "import numpy as np; from sarChangeDetection.novakMultiChannelCD import getTestStatistics; \
 rng=np.random.default_rng(0); H,W,C=12,12,3; \
 a=rng.standard_normal((H,W,C))+1j*rng.standard_normal((H,W,C)); \
 b=a.copy(); \
 s=getTestStatistics(a,b,kernel_size=(3,3)); \
 print(s.shape, s.dtype, np.isnan(s[0,0]), np.isfinite(s[6,6])); \
 print('equal-img ratio ~1:', float(s[6,6])); \
 b2=rng.standard_normal((H,W,C))+1j*rng.standard_normal((H,W,C)); \
 print('changed ratio <1:', float(getTestStatistics(a,b2,kernel_size=(3,3))[6,6]))"
```
Expect: `(12,12) float64 True True`; equal-image interior ratio ≈ 1.0 (within ~1e-6); changed-image
interior ratio < 1. Border pixels NaN.

Real-amplitude sanity (no complex, no conj effect):
```powershell
uv run python -c "import numpy as np; from sarChangeDetection.novakMultiChannelCD import getTestStatistics; \
 rng=np.random.default_rng(1); a=rng.standard_normal((10,10,3)); \
 print('real ok:', np.isfinite(getTestStatistics(a,a.copy(),(3,3))[5,5]))"
```
Expect a real, finite interior value (≈1.0 for identical inputs).

Odd-kernel enforcement:
```powershell
uv run python -c "import numpy as np; from sarChangeDetection.novakMultiChannelCD import getTestStatistics; \
 a=np.zeros((10,10,3)); \
 try: getTestStatistics(a,a.copy(),(2,2)); print('FAIL: even kernel accepted')
 except ValueError as e: print('OK rejects even:', e); \
 try: getTestStatistics(a,a.copy(),(0,3)); print('FAIL: non-positive accepted')
 except ValueError as e: print('OK rejects non-positive')"
```
Expect both `OK rejects even` and `OK rejects non-positive`.

## Out of scope
- Implementing unequal-size / variable-look support (explicit future plan).
- Vectorizing the convolution (integral-image) — future optimization.
- Adding pytest tests / a `tests/` file (pytest is not yet a dependency; the inline `uv run python
  -c` checks above are the verification gate).
- Committing — stop after the implementation verifies and report.