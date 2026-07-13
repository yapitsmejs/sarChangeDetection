# Conventions

This document is the single source of truth for naming, code style, and the
domain-specific patterns used to maintain this project. It is intentionally
tool-agnostic — it does not assume any particular editor, linter UI, or AI
assistant. `CLAUDE.md` (when present) points here and holds only agent-memory
aid, not conventions.

## Naming conventions

This project uses **camelCase for the name and a snake_case underscore as a
separator for different aspects** of an identifier. The underscore-separated tail
carries a unit, coordinate frame, or other aspect; the camelCase part carries
the quantity's name.

- **Variables:** `camelCase` + `_aspect` suffix.
  - Units: `heightOfX_m`, `targetBeamAngle_rad`, `radarCenterFrequency_Hz`,
    `aperturePowerBound_dB`, `fastTimeAxis_s`, `wavePropogationSpeed_mPerSec`,
    `pulseRepFreq_Hz`.
  - Coordinate frames as a composite suffix: `apcStartPos_XYZ_m`,
    `apcVelVec_XYZ_mPerSec`, `sceneCenter_ENU_m`.
  - Unitless quantities are plain camelCase: `pixelWiseDelay`, `interpValues`,
    `phaseCorrection`.
- **Modules / files & the import package:** camelCase — `normalizeSignal.py`,
  `computeStats.py`, the package `sarChangeDetection/`. Private modules lead
  with an underscore: `_chunking.py`, `_phaseCorrelationCore.py`.
- **Functions:** camelCase public — `formImage`, `computeFbr`, `getTxPos`.
  Private helpers are `_camelCase` — `_robustMode`, `_selfcheck`. Backend-dispatch
  compute cores use the `_<func>_core(..., xp)` pattern (one code path for
  numpy/cupy, no mirrored `_<func>_cupy` duplicates): `_formImage_core`,
  `_computeFbr_core`.
- **Classes:** PascalCase — `Transaction`, `Statement`, `Level`.
- **Constants:** UPPER_SNAKE. Private constants keep a single leading underscore
  — `_HAVE_CUPY_GPU`, `_STMT_DATE_RE`, `_SKIP`.

## Code rigor

- Start every module with `from __future__ import annotations` (deferred
  evaluation, enables PEP 604 on older targets).
- **Type hints are required** on public functions. Use PEP 604/585 style:
  `x | None`, `list[int]`, `dict[str, float]`, `tuple[float, float] | None`. Do
  not use `typing.Optional` / `typing.List`. Enforced by **mypy**
  (`uv run mypy src/sarChangeDetection`, and via the gate) — the gate fails on
  an untyped public function.
- **Group imports** in order: future → stdlib → third-party → local, with a
  blank line between groups. Let `ruff` (rule `I`) own the ordering.
- **Google-style docstrings** on every public function:
  ```python
  def formImage(signal, rangeAxis_m):
      """Form a focused image.

      Args:
          signal: Range-compressed signal, shape (nRange, nPulse).
          rangeAxis_m: Output range axis, in meters.

      Returns:
          Focused image as a 2-D array.
      """
  ```
- Declare the public API with `__all__` in `__init__.py` and in tool modules
  that export helpers.
- **ruff** selects `E, F, W, I, UP, B` and ignores `E501`. `N` (pep8-naming) is
  deliberately excluded so camelCase identifiers are not flagged — do not add it.

## Testing / Test-driven development

This project is test-driven. Features land with tests, and a coverage gate
keeps it that way.

- **Test-first (red-green-refactor):** before writing or changing behavior,
  write or extend the relevant `tests/test_<module>.py` test and run it red
  (`uv run pytest tests/test_<module>.py`). Then write the minimal
  implementation to turn it green, then refactor.
- **Dev loop:** `uv run pytest` runs the full suite fast, with **no coverage
  enforcement** — use it during red/green work.
- **Gate:** `uv run python scripts/check.py` runs ruff check, ruff format
  `--check`, **mypy**, and pytest with branch coverage. Branch coverage on the
  package must stay **≥ 90%**. Run it (and it must pass) before pushing or opening
  a PR. CI (`.github/workflows/ci.yml`) runs the same gate on every push and PR,
  so a red PR cannot merge.
- **Test naming:** `test` + camelCase name, optionally a `_aspect` suffix —
  `testVersionIsSet`, `testClampValue_clampsBelowLow`. (Same camelCase rule as
  the rest of the codebase; `N`/pep8-naming stays excluded in ruff.)
- **Layout:** one `tests/test_<module>.py` per source module
  (`example.py` → `tests/test_example.py`). `test_smoke.py` is the lone
  cross-cutting smoke test.

## Commit convention

Use conventional commit types: `feat`, `fix`, `docs`, `style`, `refactor`,
`perf`, `test`, `build`, `ci`, `chore`, `revert`.

## CuPy / dual CPU-GPU backend convention

**This package is the canonical reference for the CuPy array-module convention
shared across the sister SAR repos** (sarFBR, imageProcToolkit, graphCd,
sar-ifp array-module tier). The rule: one code path parameterized by the array
module, with CuPy as an optional, on-demand dependency.

- `cupy` is **never** a declared runtime dependency — the correct wheel depends
  on the host GPU/CUDA and cannot be chosen statically (see
  `scripts/install_cupy.py`). It is imported eagerly at module load under
  `try/except`; `_HAVE_CUPY_GPU = cp.cuda.runtime.getDeviceCount() > 0` decides
  at import time (CPU-only hosts fall back to NumPy, never hard-fail). A
  *usable* CUDA device is required, not just an importable cupy.
- Compute helpers are `xp`-parameterized (`_<func>_core(..., xp)`, plus any
  backend-differing op as a callable arg, e.g. `convolve2d`): the same code runs
  on numpy or cupy — no `if gpu:`/`else:` mirror branches, no `_<func>_cupy`
  duplicate.
- The public function auto-dispatches on `if _HAVE_CUPY_GPU:` — **cupy in →
  cupy out** (kept resident, detected with `isinstance(x, cp.ndarray)`) and
  **numpy in → numpy out** (auto round-tripped via `cp.asnumpy`). The legacy
  `returnGpu=` opt-out param is gone: a caller that wants to keep arrays on
  device passes cupy arrays through.
- Memory cleanup, where used, is the public `cp.get_default_memory_pool()
  .free_all_blocks()` (never the private `cp._default_memory_pool`).
- **Gap rule:** when a NumPy op has no clean cupy vectorized equivalent, leave a
  documented host round-trip inside the `xp` core (`cp.asnumpy` → NumPy op →
  `cp.asarray` back) rather than mirroring a GPU branch.
- Each array-module file ships a `_<func>_cupy_selfcheck()` (cupy path vs a
  NumPy reference produced by calling `_core(..., np)` directly, bypassing
  auto-dispatch), run from `if __name__ == "__main__":` and gated on
  `_HAVE_CUPY_GPU` (`skipped (no GPU available …)` otherwise). Run them
  directly, e.g. `uv run python -m sarChangeDetection.novakMultiChannelCD
  .getTestStatistics`.

### GPU coverage rule

The gate (`scripts/check.py`) runs on CPU CI (no GPU), so the GPU dispatch
branch (`if _HAVE_CUPY_GPU:`), the cupy import try-body, the `_<func>_cupy
_selfcheck()` GPU body, and the `__main__` selfcheck entry are marked
`# pragma: no cover` to keep them out of the coverage denominator. **The ≥90%
gate therefore applies to the CPU-reachable (NumPy) path only.** This is the
documented accommodation for GPU-only code, not a way to skip real coverage —
the NumPy path must be fully tested. A future GPU CI job would lift the pragma.

## Numerics that are easy to break (Novák GLRT)

- **Inputs are promoted to float64 / complex128** in `_promote` before
  covariance determinants. Do not skip this: the full GLRT raises
  `det(C) ~ amp**(2C)` to the look counts (`det^n ~ amp**(2C*n)`), which
  overflows float32 for multi-channel SAR and yields `inf/inf = NaN` across the
  whole map. The statistic is evaluated in log-space via `slogdet` (the
  exponents are applied to the *logs*), so no determinant is ever materialized
  — but float64 is still required for the LU factorization's pivot-log accuracy
  and to coerce integer backscatter rasters. Single-channel happens to work on
  float32 (det == amp**2), which masked this bug historically.
- **Hermitian covariance**: the outer product is `x x^H` using `xp.conj`. `conj`
  is a no-op for real arrays, so real-amplitude images work unchanged — do not
  add a real/complex branch.
- **Valid-region-only with NaN border**: convolution uses `mode='valid'` (no
  zero-padded partial windows → no biased/singular border covariances), and the
  `(Hv, Wv)` result is embedded into a full `(H, W)` array of NaN offset by
  `((kh-1)//2, (kw-1)//2)`. Preserve this when changing kernel handling.
- Q is in `[0, 1]` nominally (1 = no change, →0 = strong change) but is **not
  clamped** — matching the reference; don't add clamping.

## Extensibility

- New detectors should be a subpackage under `src/sarChangeDetection/` mirroring
  `novakMultiChannelCD/` (subpkg `__init__` re-exports the public function,
  `__all__` listed). Keep public functions lowercase camelCase
  (`getTestStatistics`).
- Runtime deps stay limited to `numpy`, `numba`, `scipy>=1.15.3`; `matplotlib`
  is a dev-only dependency (plotting during development, not a runtime dep).
  CuPy must never be added to `[project.dependencies]`.