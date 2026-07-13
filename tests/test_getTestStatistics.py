"""Tests for the Novák multi-channel GLRT detector (NumPy/CPU path).

See ``src/sarChangeDetection/novakMultiChannelCD/getTestStatistics.py`` and the
"Testing" section of ``CONVENTIONS.md``. The CuPy/GPU dispatch branch is
excluded from coverage (``# pragma: no cover``) -- it cannot run on CPU CI.
"""

from __future__ import annotations

from importlib import import_module

import numpy as np
import pytest

# Import the *module* (not the re-exported function of the same name) so the
# private helpers and self-checks are reachable. The subpackage __init__ shadows
# the submodule attribute with the public function, so `from ... import
# getTestStatistics` would yield the function, not the module.
gts = import_module("sarChangeDetection.novakMultiChannelCD.getTestStatistics")
getTestStatistics = gts.getTestStatistics
getSingleTestStatistic = gts.getSingleTestStatistic


def _identicalPair(h: int = 5, w: int = 5, c: int = 2) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    img = rng.standard_normal((h, w, c))
    return img, img.copy()


# --- _promote ---------------------------------------------------------------


def testPromote_realArrayBecomesFloat64():
    out = gts._promote(np.array([1.0, 2.0, 3.0]), np)
    assert out.dtype == np.float64


def testPromote_complexArrayBecomesComplex128():
    out = gts._promote(np.array([1.0 + 2.0j, 3.0j]), np)
    assert out.dtype == np.complex128


def testPromote_integerArrayCoercedToFloat64():
    out = gts._promote(np.array([1, 2, 3], dtype=np.int16), np)
    assert out.dtype == np.float64


# --- getTestStatistics: success path ----------------------------------------


def testGetTestStatistics_identicalImagesGivesOneAtCenter():
    a, b = _identicalPair()
    out = getTestStatistics(a, b, kernel_size=(3, 3))
    assert out.shape == (5, 5)
    assert out.dtype == np.float64
    # No-change => Q == 1 at the single valid center pixel.
    assert np.isclose(out[2, 2], 1.0, atol=1e-9)


def testGetTestStatistics_borderPixelsAreNan():
    a, b = _identicalPair()
    out = getTestStatistics(a, b, kernel_size=(3, 3))
    # Corners are border pixels (window does not fully overlap) -> NaN.
    assert np.isnan(out[0, 0])
    assert np.isnan(out[4, 4])
    assert np.isnan(out[0, 4])
    assert np.isnan(out[4, 0])


def testGetTestStatistics_complexInputsRunOnCpuPath():
    rng = np.random.default_rng(1)
    a = rng.standard_normal((5, 5, 2)) + 1j * rng.standard_normal((5, 5, 2))
    b = rng.standard_normal((5, 5, 2)) + 1j * rng.standard_normal((5, 5, 2))
    out = getTestStatistics(a, b, kernel_size=(3, 3))
    assert out.shape == (5, 5)
    assert out.dtype == np.float64
    assert np.isfinite(out[2, 2])  # valid center is finite


def testGetTestStatistics_validRegionIsFiniteAndInUnitRange():
    rng = np.random.default_rng(2)
    a = rng.standard_normal((6, 6, 2))
    b = rng.standard_normal((6, 6, 2))
    out = getTestStatistics(a, b, kernel_size=(3, 3))
    valid = out[1:5, 1:5]
    assert np.all(np.isfinite(valid))
    # Q is nominally in [0, 1] (may slightly exceed 1 by FP error; not clamped).
    assert np.all(valid >= -1e-9) and np.all(valid <= 1.0 + 1e-6)


def testGetTestStatistics_defaultKernelIsThreeByThree():
    a, b = _identicalPair()
    outDefault = getTestStatistics(a, b)
    outExplicit = getTestStatistics(a, b, kernel_size=(3, 3))
    assert np.allclose(np.nan_to_num(outDefault), np.nan_to_num(outExplicit))


# --- getTestStatistics: validation branches ---------------------------------


def testGetTestStatistics_mismatchedShapesRaises():
    with pytest.raises(ValueError, match="same shape"):
        getTestStatistics(np.zeros((4, 4, 2)), np.zeros((4, 4, 3)))


def testGetTestStatistics_nonThreeDInputRaises():
    with pytest.raises(ValueError, match="channel-last"):
        getTestStatistics(np.zeros((4, 4)), np.zeros((4, 4)))


def testGetTestStatistics_evenKernelRaises():
    a, b = _identicalPair()
    with pytest.raises(ValueError, match="odd integers"):
        getTestStatistics(a, b, kernel_size=(2, 3))


def testGetTestStatistics_nonIntegerKernelRaises():
    a, b = _identicalPair()
    with pytest.raises(ValueError, match="odd integers"):
        getTestStatistics(a, b, kernel_size=(3.0, 3))


def testGetTestStatistics_nonPositiveKernelRaises():
    a, b = _identicalPair()
    with pytest.raises(ValueError, match="odd integers"):
        getTestStatistics(a, b, kernel_size=(0, 3))


def testGetTestStatistics_kernelLargerThanImageRaises():
    a, b = _identicalPair(h=3, w=3, c=2)
    with pytest.raises(ValueError, match="larger than image"):
        getTestStatistics(a, b, kernel_size=(5, 5))


# --- getSingleTestStatistic ------------------------------------------------


def testGetSingleTestStatistic_identicalPopulationsGiveOne():
    rng = np.random.default_rng(3)
    x = rng.standard_normal((9, 2))
    q = getSingleTestStatistic(x, x)
    assert q.dtype == np.float32
    assert np.isclose(float(q), 1.0, atol=1e-5)


def testGetSingleTestStatistic_unequalLooksSupported():
    rng = np.random.default_rng(4)
    x1 = rng.standard_normal((9, 2))
    x2 = rng.standard_normal((7, 2))
    q = getSingleTestStatistic(x1, x2)
    assert q.dtype == np.float32
    assert np.isfinite(float(q))


def testGetSingleTestStatistic_complexSamplesRun():
    rng = np.random.default_rng(5)
    x1 = rng.standard_normal((9, 3)) + 1j * rng.standard_normal((9, 3))
    x2 = rng.standard_normal((9, 3)) + 1j * rng.standard_normal((9, 3))
    q = getSingleTestStatistic(x1, x2)
    assert q.dtype == np.float32


def testGetSingleTestStatistic_nonTwoDInputRaises():
    with pytest.raises(ValueError, match="2-D arrays"):
        getSingleTestStatistic(np.zeros((2, 2, 2)), np.zeros((2, 2)))


def testGetSingleTestStatistic_nonTwoDSecondArgRaises():
    with pytest.raises(ValueError, match="2-D arrays"):
        getSingleTestStatistic(np.zeros((2, 2)), np.zeros((2, 2, 2)))


def testGetSingleTestStatistic_channelMismatchRaises():
    with pytest.raises(ValueError, match="same number of channels"):
        getSingleTestStatistic(np.zeros((5, 2)), np.zeros((5, 3)))


# --- self-checks (kept runnable from __main__ for GPU devs; covered here) ---


def testSingleTestStatisticSelfcheck_passes():
    assert gts._getSingleTestStatistic_selfcheck() is True


def testCupySelfcheck_runsOnCpuAndReportsSkip(capfd):
    assert gts._getTestStatistics_cupy_selfcheck() is True
    out = capfd.readouterr().out
    assert "skipped" in out  # CPU host: GPU path reported as skipped
