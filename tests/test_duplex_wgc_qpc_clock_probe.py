"""Pure integer QPC conversion tests for the CPU-only timebase probe."""
import random
import pytest
from tools.duplex_wgc_qpc_clock_probe import native_qpc_100ns,TICKS


def test_exact_quotient_remainder_matches_mathematical_floor():
    r=random.Random(6301)
    for _ in range(1000):
        counter=r.randrange(0,2**63);frequency=r.randrange(1,50_000_001)
        assert native_qpc_100ns(counter,frequency)==counter*TICKS//frequency


def test_local_10mhz_qpc_conversion_is_identity():
    for value in (0,1,100000000,2**40):assert native_qpc_100ns(value,TICKS)==value
    with pytest.raises(ValueError):native_qpc_100ns(-1,TICKS)
    with pytest.raises(ValueError):native_qpc_100ns(1,0)
