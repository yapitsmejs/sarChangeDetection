# CLAUDE.md

This file provides agent-memory aid for Claude Code (claude.ai/code) when
working in this repository. **Naming, code style, the CuPy/GPU convention,
testing, and the commit convention live in [`CONVENTIONS.md`](CONVENTIONS.md)**
— read that first and follow it. This file only holds project-specific context
that does not belong in the conventions doc.

## Project

SAR (synthetic-aperture radar) change-detection library. Currently one
detector subpackage: the Novák multi-polarization GLRT in `novakMultiChannelCD`,
exposing `getTestStatistics` (per-pixel map over a co-registered image pair)
and `getSingleTestStatistic` (the same statistic once, over two `(n, C)`
sample populations). The package is `sarChangeDetection` (import name),
distributed as `sar-change-detection`. Channel-last `(H, W, C)` arrays
throughout the image path.

This package is the **canonical reference for the cross-repo CuPy array-module
convention** — see `CONVENTIONS.md` "CuPy / dual CPU-GPU backend convention"
rather than re-deriving it in each sister repo.

## Commands

This project is [uv](https://docs.astral.sh/uv/)-managed.

```powershell
uv sync --extra dev                                                       # .venv + runtime deps + dev tooling (pytest, ruff, mypy, matplotlib)
uv run python scripts/check.py                                            # GATE: ruff + format + mypy + tests + >=90% branch coverage
uv run pytest                                                             # dev loop (no coverage gate)
uv run python -m sarChangeDetection.novakMultiChannelCD.getTestStatistics  # __main__ self-checks (cupy-vs-NumPy + single-pixel; skips GPU part on CPU hosts)
uv run python scripts/install_cupy.py                                     # detect GPU/CUDA and install the matching CuPy wheel (dev only; not shipped in the wheel)
```

## Notes for the agent

- The `__main__` self-checks and the `_<func>_cupy_selfcheck()` functions are
  intentionally kept runnable for GPU developers but are excluded from the
  coverage gate (`# pragma: no cover`) — see `CONVENTIONS.md` "GPU coverage
  rule". Do not remove them; do not try to push them under the ≥90% gate.
- `requires-python = ">=3.12"`. The package targets Python 3.12+.
- `getTestStatistics` and `getSingleTestStatistic` are a published public API
  (consumed by `graphCd` via a git-source pin). Do not rename them without
  coordinating a breaking version bump across consumers.