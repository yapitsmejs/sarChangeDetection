from __future__ import annotations

import sarChangeDetection


def testVersionIsSet():
    assert isinstance(sarChangeDetection.__version__, str)
    assert sarChangeDetection.__version__
