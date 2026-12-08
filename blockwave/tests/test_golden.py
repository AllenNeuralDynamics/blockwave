"""The coder's frozen bitstreams (validation/): the same bytes, reconstruction and decoders as when they were recorded."""
import os, sys

import pytest

pytest.importorskip("cupy")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "validation"))


def test_golden_bitstreams(gpu):
    import verify
    assert verify.check() == []
