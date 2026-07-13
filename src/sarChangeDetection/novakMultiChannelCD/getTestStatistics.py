"""Multi-polarization GLRT change detector (Novák).

Per-pixel generalized likelihood ratio test statistic for equality of the two
local (windowed) polarimetric covariance matrices of a co-registered image pair,
under the complex Wishart / Gaussian model of Conradsen et al. (2003) and the
Novák multi-channel change-detection formulation.

Statistic form — full Conradsen (2003) complex-Wishart likelihood ratio
    Q = |C1|^n1 * |C2|^n2 / |Cpooled|^(n1+n2),   Cpooled = (n1*C1 + n2*C2)/(n1+n2)
This is the actual GLRT (determinants raised to the per-population look counts),
NOT the reduced 1/n-root ratio det(C1)*det(C2)/det(Cpooled)**2 (which is
Q^(1/n) in the equal-looks case and discards the true magnitude). Q is in
[0, 1]: Q = 1 => no change, Q -> 0 => strong change. Smaller values indicate
stronger evidence of change (NOT larger). For a same-shape pair with one shared
kernel, n1 = n2 = kh*kw so Cpooled = (C1+C2)/2 exactly, matching the reference's
pooled estimate (the full exponents are retained).

Covariance is Hermitian — the per-pixel outer product is x x^H
(x[..., :, None] * conj(x)[..., None, :]). conj is a no-op for real arrays, so
real-amplitude images work unchanged while complex polarimetric data gets the
correct positive-semidefinite Wishart covariance. This intentional deviation
from the reference (which uses a no-conjugate matmul) is noted here.

Edges are valid-only with a NaN border: convolution runs in mode='valid' so
every output pixel is backed by a fully-overlapping window (no zero-padded
partial windows => no biased/singular border covariances), and the valid
(H_valid, W_valid) result is embedded into a full (H, W) array initialized to
NaN, offset by ((kh-1)//2, (kw-1)//2) to center the window.

Unequal-size / variable-look support is a future extension; the statistic core
``_glrt_statistic`` is already shape-agnostic over leading dims and takes
per-image look counts (n1, n2), so it will be reusable as-is then.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.signal import convolve2d as scipyConv2d  # numpy-path convolve (scipy is a declared dep)

# cupy is intentionally NOT a declared dependency (see scripts/install_cupy.py
# and README.md). It is imported eagerly at module load via try/except; a usable
# GPU is not required: we detect at import whether a CUDA device is actually
# present (_HAVE_CUPY_GPU = cp.cuda.runtime.getDeviceCount() > 0, treating
# 0/exception as "no GPU") and fall back to the NumPy path if not. When a GPU is
# available, NumPy inputs are auto-moved to the GPU (cupy.asarray), the GLRT
# runs via cupyx/cuSOLVER, and the result is returned as a NumPy array (numpy
# in -> numpy out); cupy inputs stay on the GPU and return a cupy array. The
# module never hard-fails on a CPU-only host.
#
# `cp` and `cpConvolve2d` are typed `Any` because cupy mirrors numpy's API but is
# not stub-typed; the array-module dispatch (`xp` param) is likewise `Any`.
cp: Any = None
cpConvolve2d: Any = None
_HAVE_CUPY_GPU: bool = False
try:  # pragma: no cover  -- cupy not installed on CPU CI; try body is un-runnable there
    import cupy as _cp

    cp = _cp
    _HAVE_CUPY_GPU = _cp.cuda.runtime.getDeviceCount() > 0
    from cupyx.scipy.signal import convolve2d as _cpConvolve2d

    cpConvolve2d = _cpConvolve2d
except Exception:
    _HAVE_CUPY_GPU = False


__all__ = ["getSingleTestStatistic", "getTestStatistics"]


def _promote(arr: np.ndarray, xp: Any) -> np.ndarray:
    """Promote to float64 (real) / complex128 (complex) for numerically stable
    covariance determinants.

    The GLRT statistic is evaluated in log-space via ``slogdet`` (see
    ``_glrt_statistic``), so the per-pixel determinant is never materialized and
    cannot overflow regardless of amplitude or channel count. float64 is still
    required for the LU factorization that ``slogdet`` uses: float32 LU of a
    large-amplitude multi-channel covariance loses precision in the pivot logs,
    and float32 also coerces away the integer backscatter rasters (uint16/int16)
    into a meaningless covariance. The output map is float64 regardless (see
    xp.real embedding), so this changes only the working precision, not the
    return dtype.
    """
    if xp.iscomplexobj(arr):
        out: np.ndarray = xp.asarray(arr, dtype=xp.complex128)
        return out
    out = xp.asarray(arr, dtype=xp.float64)
    return out


def _local_sample_covariances(
    img1: np.ndarray,
    img2: np.ndarray,
    kernel_size: tuple[int, int],
    xp: Any,
    convolve2d: Any,
) -> np.ndarray:
    """Per-pixel local C×C sample covariance matrices for both images.

    For each spatial pixel (within the valid region), accumulate the Hermitian
    outer products x x^H over the kh×kw window for each image, producing sample
    covariance estimates of shape (2, H_valid, W_valid, C, C).

    Convolution runs in mode='valid' so every output pixel is backed by a
    fully-overlapping window (no zero-padded partial windows). Each C×C channel
    map is convolved with ones(kernel) and divided by n = kh*kw. conj is a no-op
    for real arrays, so real-amplitude images work unchanged.
    """
    kh, kw = kernel_size
    n = kh * kw
    stack = xp.stack([img1, img2], axis=0)  # (2, H, W, C)
    x = stack[..., :, None]  # (2, H, W, C, 1)
    xH = xp.conj(stack[..., None, :])  # (2, H, W, 1, C)  (no-op for real)
    outer = x * xH  # (2, H, W, C, C)
    kernel = xp.ones((kh, kw), dtype=outer.real.dtype)
    H, W, C = img1.shape
    Hv, Wv = H - kh + 1, W - kw + 1
    cov: np.ndarray = xp.zeros((2, Hv, Wv, C, C), dtype=outer.dtype)
    for s in range(2):
        for i in range(C):
            for j in range(C):
                cov[s, :, :, i, j] = convolve2d(outer[s, :, :, i, j], kernel, mode="valid")
    cov /= n
    return cov  # (2, Hv, Wv, C, C)


def _glrt_statistic(
    cov1: np.ndarray,
    cov2: np.ndarray,
    n1: int,
    n2: int,
    xp: Any,
) -> np.ndarray:
    """Full Conradsen (2003) complex-Wishart GLRT statistic for equality of two
    C×C covariance matrices given the per-image number of looks (n1, n2).

        Q = |C1|^n1 * |C2|^n2 / |Cpooled|^(n1+n2),
        Cpooled = (n1*C1 + n2*C2) / (n1 + n2)

    This is the actual generalized likelihood ratio (the determinants are raised
    to the per-population look counts), not the reduced 1/n-root ratio
    ``det(C1)*det(C2)/det(Cpooled)**2``. The two are related by
    ``Q_reduced = Q^(1/n)`` for the equal-looks case ``n1 == n2 == n``: the
    reduced form is the n-th root of the full statistic (constant included —
    see below), so it is decision-equivalent for thresholding but discards the
    true magnitude. The full form is what the complex-Wishart likelihood ratio
    actually is.

    No leading constant: Conradsen's constant ``n^((n1+n2)*p) / (n1^(n1*p) *
    n2^(n2*p))`` (``p = C``) belongs to the unnormalized scatter-matrix form
    ``S_i = n_i * C_i``. This code uses the *normalized* sample covariance
    ``C_i = (1/n_i) * S_i`` (see ``_local_sample_covariances`` and
    ``getSingleTestStatistic``), so the constant cancels to exactly 1 — the
    exponents on the determinants are the only look-count dependence.

    For ``n1 == n2`` the pooled covariance reduces to the reference's
    ``(C1+C2)/2``. Elementwise over leading dims, det taken on the last two
    axes. Hermitian => det is real up to rounding; the caller takes xp.real(...).

    Computed in log-space via ``slogdet`` so the per-pixel determinants are
    never materialized:

        log Q = n1*log|det C1| + n2*log|det C2| - (n1+n2)*log|det Cpooled|,
        Q = exp(log Q)

    The full-ratio form ``|C1|^n1*|C2|^n2/|Cpooled|^(n1+n2)`` has O(1) value
    (Q in [0,1]) but O(amp**(2C*(n1+n2))) intermediates if the powers were
    materialized: ``det ~ amp**(2C)``, so ``det^n ~ amp**(2C*n)`` and the
    pooled term ``detP^(n1+n2) ~ amp**(2C*(n1+n2))``, which overflows float64
    (~1.8e308) once ``2C*(n1+n2)*log10(amp) ~ 308`` (e.g. C >= 4 at
    n1+n2 ~ 18 and amp ~ 1e8; fewer channels / looks at larger amplitude) and
    then inf/inf = NaN across the map. The earlier **(1/n) form avoided this
    only by reducing the exponent before squashing magnitude, which also
    discarded the true magnitude. slogdet returns log|det| directly (the LU
    factorization works in log space), so the look-count exponents are applied
    to the *logs* — no intermediate is ever raised to a power; and since
    Q in [0,1] => log Q <= 0, exp can only underflow toward 0 (the correct
    strong-change limit) and never overflows. For Hermitian PSD covariances the
    determinant sign is +1, so dropping the sign and using log|det| is exact;
    the sign is 0 (logdet = -inf) for singular covariances (n < C), reproducing
    the documented det = 0 => NaN/inf degeneration.
    """
    pooled = (n1 * cov1 + n2 * cov2) / (n1 + n2)  # == (cov1+cov2)/2 when n1==n2
    _, ld1 = xp.linalg.slogdet(cov1)  # (...,) log|det| over leading dims
    _, ld2 = xp.linalg.slogdet(cov2)
    _, ldP = xp.linalg.slogdet(pooled)
    result: np.ndarray = xp.exp(n1 * ld1 + n2 * ld2 - (n1 + n2) * ldP)  # full GLRT, overflow-safe
    return result


def getTestStatistics(
    img1: np.ndarray,
    img2: np.ndarray,
    kernel_size: tuple[int, int] = (3, 3),
) -> np.ndarray:
    """Multi-polarization GLRT test-statistic map between two SAR images.

    Computes, for each pixel, the generalized likelihood ratio test statistic
    for equality of the two local (windowed) polarimetric covariance matrices,
    following the complex Wishart / Gaussian model used in Conradsen et al.
    (2003) and the Novák multi-channel change-detection formulation.

    Args:
        img1: array-like, shape (H, W, C). Two co-registered multi-channel
            (multi-polarization) SAR images, where H, W is the spatial extent
            and C the number of polarization channels (channel-last layout).
            Complex-valued (polarimetric scattering coefficients). May be a
            NumPy or CuPy array. When a CUDA device is available, NumPy inputs
            are automatically moved to the GPU (cupy.asarray) for the
            computation and the result is returned as a NumPy array (numpy in
            -> numpy out); CuPy inputs stay on the GPU and return a CuPy array.
            On a CPU-only host the NumPy path is used regardless. CuPy is an
            optional, on-demand dependency — see scripts/install_cupy.py and
            README.md. Both arrays must have the same shape.
        img2: array-like, shape (H, W, C). See ``img1``.
        kernel_size: (kh, kw) local-estimation window used to form each pixel's
            sample covariance matrix. The number of looks is n = kh * kw.
            ``kh`` and ``kw`` must be positive odd integers (enforced); this
            guarantees a symmetric, well-defined window center. Default
            (3, 3).

    Returns:
        stats: ndarray, shape (H, W), float. Per-pixel GLRT test statistic
        (full Conradsen complex-Wishart likelihood ratio
        Q = |C1|^n1*|C2|^n2/|Cpooled|^(n1+n2), with n1 = n2 = kh*kw here). A
        NumPy array on the NumPy path and for NumPy inputs on a GPU host (after
        a round-trip through CuPy); a CuPy array when CuPy inputs are given on
        a GPU host. Smaller values indicate stronger evidence of change (Q = 1
        => no change; Q -> 0 => strong change). Border pixels whose window
        does not fully overlap the image are NaN (valid-region-only output).

    Notes:
        Inputs are promoted to float64 (real) / complex128 (complex) before the
        covariance determinants are computed, regardless of the input dtype. The
        statistic is evaluated in log-space via ``slogdet``
        (``Q = exp(n1*log|det C1| + n2*log|det C2| - (n1+n2)*log|det Cpooled|)``),
        so the per-pixel determinants are never materialized and cannot overflow
        even for large-amplitude, high-channel-count data: the full-ratio form
        ``|C1|^n1*|C2|^n2/|Cpooled|^(n1+n2)`` has O(amp**(2C*(n1+n2)))
        intermediates (det ~ amp**(2C), so det^n ~ amp**(2C*n) and
        detP^(n1+n2) ~ amp**(2C*(n1+n2))) which overflow float64 (~1.8e308) once
        ``2C*(n1+n2)*log10(amp) ~ 308`` — e.g. C >= 4 at n1+n2 ~ 18 and
        linear-scale backscatter ~1e8 — yielding inf/inf = NaN across the map;
        log-space (with the look-count exponents applied to the logs) avoids
        this. The earlier ``**(1/n)`` form avoided this only by reducing the
        exponent before squashing magnitude (it computed the reduced root, not
        the full statistic). float64 is still kept for the LU factorization's
        pivot-log accuracy and to coerce integer backscatter rasters to a
        meaningful covariance. The output map is float64 either way; only the
        working precision changes. Needs ``kh*kw >= C`` for a non-singular
        covariance; otherwise det = 0 and stats degenerate to NaN/inf at those
        pixels (documented, not hard-failed). The Hermitian covariance path is
        identical to the real-amplitude path (conj is a no-op for real arrays),
        so no real/complex branching is needed. Q is nominally in [0, 1] but may
        slightly exceed 1 due to floating error; it is not clamped, matching the
        reference. Border pixels are NaN by construction.
    """
    if img1.shape != img2.shape:
        raise ValueError("img1 and img2 must have the same shape")
    if img1.ndim != 3:
        raise ValueError("expected (H, W, C) channel-last arrays")
    kh, kw = kernel_size
    H, W, C = img1.shape
    # kernel sizes MUST be odd and positive: symmetric, well-defined window center.
    if not (
        isinstance(kh, (int, np.integer))
        and isinstance(kw, (int, np.integer))
        and kh > 0
        and kw > 0
        and kh % 2 == 1
        and kw % 2 == 1
    ):
        raise ValueError("kernel_size must be a pair of positive odd integers (kh, kw)")
    Hv, Wv = H - kh + 1, W - kw + 1
    if Hv <= 0 or Wv <= 0:
        raise ValueError("kernel_size larger than image extent")
    n = kh * kw
    off_h, off_w = (kh - 1) // 2, (kw - 1) // 2

    # --- GPU path: auto-accelerate when a CUDA device is present ---
    # Excluded from coverage: the gate runs on CPU CI (no GPU); the NumPy
    # fallback below is the tested path. See CONVENTIONS.md "GPU coverage rule".
    if _HAVE_CUPY_GPU:  # pragma: no cover
        g1, g2 = _promote(img1, cp), _promote(img2, cp)
        # n < C => singular covariance => det 0 => NaN/inf stats; documented, not hard-failed
        cov = _local_sample_covariances(g1, g2, kernel_size, cp, cpConvolve2d)
        ratio = _glrt_statistic(cov[0], cov[1], n, n, cp)
        out: np.ndarray = cp.full((H, W), cp.nan, dtype=float)
        out[off_h : off_h + Hv, off_w : off_w + Wv] = cp.real(ratio)
        # numpy in -> numpy out; cupy in -> cupy out
        if isinstance(img1, cp.ndarray) or isinstance(img2, cp.ndarray):
            return out
        result: np.ndarray = cp.asnumpy(out)
        return result

    # --- CPU / NumPy fallback ---
    a1, a2 = _promote(img1, np), _promote(img2, np)
    cov = _local_sample_covariances(a1, a2, kernel_size, np, scipyConv2d)
    ratio = _glrt_statistic(cov[0], cov[1], n, n, np)
    out = np.full((H, W), np.nan, dtype=float)
    out[off_h : off_h + Hv, off_w : off_w + Wv] = np.real(ratio)
    return out


def getSingleTestStatistic(x1: np.ndarray, x2: np.ndarray) -> np.floating[Any]:
    """Single GLRT test statistic between two sets of C-channel samples.

    Computes the same Conradsen/Novák generalized likelihood ratio statistic as
    ``getTestStatistics``, but once over two explicit sample populations
    (rather than per-window over an image): given the two (n, C) sample
    matrices it forms each population's C×C sample covariance and evaluates the
    full complex-Wishart likelihood ratio

        Q = |C1|^n1 * |C2|^n2 / |Cpooled|^(n1+n2),
        Cpooled = (n1*C1 + n2*C2) / (n1 + n2)

    (determinants raised to the per-population look counts; the reduced
    1/n-root ratio ``det(C1)*det(C2)/det(Cpooled)**2`` is ``Q^(1/n)`` in the
    equal-looks case and is NOT computed here). NumPy-only path (no CuPy/GPU
    dispatch).

    Args:
        x1: array-like, shape (n1, C). Two sets of multi-channel
            (multi-polarization) samples, where ``n`` is the number of samples
            (looks) and ``C`` the number of polarization channels (channel-last
            over the trailing axis). Complex-valued (polarimetric scattering
            coefficients) or real. Both arrays must have the same number of
            channels (``x1.shape[1] == x2.shape[1]``).
        x2: array-like, shape (n2, C). See ``x1``.

    Returns:
        stat: numpy.float32 scalar. The GLRT test statistic Q (full Conradsen
        complex-Wishart likelihood ratio). Smaller values indicate stronger
        evidence of change (Q = 1 => no change; Q -> 0 => strong change). Q is
        nominally in [0, 1] but may slightly exceed 1 due to floating error; it
        is not clamped, matching the reference. Because the full statistic
        raises determinants to the look counts, very strong change can drive Q
        below the float32 minimum (~1.4e-45) and underflow to 0.0 — the correct
        strong-change limit; only the final scalar is cast to float32 (the
        computation itself stays float64).

    Notes:
        Inputs are promoted to float64 (real) / complex128 (complex) before the
        covariance determinants are computed, regardless of the input dtype, for
        the same reason as ``getTestStatistics``: the statistic is evaluated in
        log-space via ``slogdet`` so the determinant is never materialized and
        cannot overflow (the full-ratio form has O(amp**(2C*(n1+n2)))
        intermediates that overflow float64 for large-amplitude, high-channel /
        high-look-count data; log-space with the exponents applied to the logs
        avoids this). float64 is still kept for the LU factorization's pivot-log
        accuracy and integer coercion. Only the final scalar is cast to float32
        (which may underflow to 0.0 for very strong change — the correct limit).
        The Hermitian sample covariance is (1/n) * X^H X; ``conj`` is a no-op for
        real arrays, so real-amplitude samples work unchanged. Needs ``n >= C``
        per population for a non-singular covariance; otherwise det = 0 and the
        statistic degenerates to NaN/inf (documented, not hard-failed).
    """
    if x1.ndim != 2 or x2.ndim != 2:
        raise ValueError("expected (n, C) 2-D arrays")
    if x1.shape[1] != x2.shape[1]:
        raise ValueError("x1 and x2 must have the same number of channels")
    n1, n2 = x1.shape[0], x2.shape[0]
    a1, a2 = _promote(x1, np), _promote(x2, np)
    # Hermitian sample covariance: C = (1/n) * X^H X. conj is a no-op for real
    # arrays => real-amplitude samples work unchanged (same as the image path).
    cov1 = (a1.conj().T @ a1) / n1  # (C, C)
    cov2 = (a2.conj().T @ a2) / n2
    q = _glrt_statistic(cov1, cov2, n1, n2, np)  # scalar; complex, imag ~ 0
    return np.float32(np.real(q))


def _getSingleTestStatistic_selfcheck() -> bool:
    """Equivalence check: getSingleTestStatistic vs a single pixel of
    getTestStatistics.

    With a kernel_size of (H, W) the kernel-based map has exactly one valid
    output pixel (at ((kh-1)//2, (kw-1)//2)); reshaping that image to (-1, C)
    yields the same window samples getSingleTestStatistic consumes, so the two
    must agree up to the float32 cast getSingleTestStatistic applies. NumPy
    only -> runs on every host (never skipped, unlike the cupy self-check).
    """
    rng = np.random.default_rng(0)
    H, W, C = 3, 3, 3
    a = rng.standard_normal((H, W, C)) + 1j * rng.standard_normal((H, W, C))
    b = rng.standard_normal((H, W, C)) + 1j * rng.standard_normal((H, W, C))
    kernel_size = (H, W)  # kh == H, kw == W => exactly one valid pixel
    kh, kw = kernel_size
    off_h, off_w = (kh - 1) // 2, (kw - 1) // 2

    # Reference: the kernel-based map (float64), single valid pixel.
    ref = getTestStatistics(a, b, kernel_size=kernel_size)
    ref_val = float(ref[off_h, off_w])

    # Got: the population statistic from the same window's samples (float32).
    x1 = a.reshape(-1, C)
    x2 = b.reshape(-1, C)
    got = getSingleTestStatistic(x1, x2)
    got_val = float(got)

    dtype_ok = got.dtype == np.float32
    ref_finite = np.isfinite(ref_val)
    match = bool(np.isclose(got_val, ref_val, rtol=1e-5, atol=1e-6))

    ok = bool(dtype_ok and ref_finite and match)
    print(
        f"getSingleTestStatistic self-check: {'PASS' if ok else 'FAIL'} "
        f"(dtype={dtype_ok}, ref_finite={ref_finite}, match={match}, "
        f"ref={ref_val:.6e}, got={got_val:.6e})"
    )
    if not ok:
        print("ref dtype", ref.dtype, "got dtype", got.dtype)
    return ok


def _getTestStatistics_cupy_selfcheck() -> bool:
    """Equivalence check: cupy getTestStatistics vs the NumPy reference.

    cupyx convolve2d / cuSOLVER det and scipy/NumPy use different backends, so
    results agree closely but not bit-for-bit; we check allclose on the finite
    valid region, not array_equal. Skipped (and reported as such) when no GPU.
    """
    if _HAVE_CUPY_GPU:  # pragma: no cover  -- GPU path, excluded from CPU CI coverage
        rng = np.random.default_rng(0)
        H, W, C = 12, 12, 3
        a = rng.standard_normal((H, W, C)) + 1j * rng.standard_normal((H, W, C))
        b = rng.standard_normal((H, W, C)) + 1j * rng.standard_normal((H, W, C))
        kernel_size = (3, 3)
        kh, kw = kernel_size
        n = kh * kw
        Hv, Wv = H - kh + 1, W - kw + 1
        off_h, off_w = (kh - 1) // 2, (kw - 1) // 2

        # NumPy reference via the helpers directly (bypasses the auto-accelerate dispatch)
        cov = _local_sample_covariances(a, b, kernel_size, np, scipyConv2d)
        ref_ratio = _glrt_statistic(cov[0], cov[1], n, n, np)
        ref = np.full((H, W), np.nan, dtype=float)
        ref[off_h : off_h + Hv, off_w : off_w + Wv] = np.real(ref_ratio)

        # GPU path via the public function (numpy in -> numpy out)
        got = getTestStatistics(a, b, kernel_size=kernel_size)

        shape_ok = ref.shape == got.shape == (H, W)
        dtype_ok = got.dtype == ref.dtype == np.float64
        finite = np.isfinite(ref) & np.isfinite(got)
        vals_close = bool(np.allclose(got[finite], ref[finite], rtol=1e-4, atol=1e-5))
        max_diff = float(np.nanmax(np.abs(got - ref)))

        ok = bool(shape_ok and dtype_ok and vals_close)
        print(
            f"getTestStatistics self-check: {'PASS' if ok else 'FAIL'} "
            f"(shape={shape_ok}, dtype={dtype_ok}, values_close={vals_close}, "
            f"max_abs_diff={max_diff:.3e})"
        )
        if not ok:
            print("ref shape", ref.shape, "got shape", got.shape)
        return ok

    print("getTestStatistics self-check: skipped (no GPU available — NumPy path only).")
    return True


if __name__ == "__main__":  # pragma: no cover
    _getTestStatistics_cupy_selfcheck()
    _getSingleTestStatistic_selfcheck()
