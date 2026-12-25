"""CPU-only diagnostics equivalence for the existing fail-closed WGC QPC gate."""
import itertools
import pytest
from openskydive.duplex.wgc_owned_provider import _validate_frame_qpc,WgcBoundaryError,QPC_TICKS_PER_SECOND


@pytest.mark.parametrize('stamp,begin,end,received,reason',[
    (999999,1000000,1100000,.12,'frame_before_ready'),
    (1100001,1000000,1100000,.12,'frame_after_capture_end'),
    (1010000,999999,1100000,.12,'capture_begin_before_ready'),
    (1010000,1100001,1100000,.12,'capture_end_before_begin'),
    (1100000,1000000,1300001,.12,'capture_end_after_receive_tolerance'),
])
def test_exact_rejected_predicate_and_raw_timing_in_error(stamp,begin,end,received,reason):
    with pytest.raises(WgcBoundaryError) as e:_validate_frame_qpc(1000000,stamp,begin,end,received)
    text=str(e.value)
    assert reason in text and f'frame={stamp}' in text and f'begin={begin}' in text and f'end={end}' in text
    assert 'ready=1000000' in text and 'recv=1200000' in text and 'tol=100000' in text


def test_new_diagnostics_acceptance_exactly_matches_old_compound_predicate():
    ready=1000000;received=.12
    points=[ready-1,ready,ready+1,1100000,1299999,1300000,1300001]
    for stamp,begin,end in itertools.product(points,repeat=3):
        expected=ready<=stamp<=end and ready<=begin<=end<=int(received*QPC_TICKS_PER_SECOND)+100000
        if expected:_validate_frame_qpc(ready,stamp,begin,end,received)
        else:
            with pytest.raises(WgcBoundaryError):_validate_frame_qpc(ready,stamp,begin,end,received)


def test_helper_10ms_future_stamp_tolerance_is_not_imported_into_python_gate():
    # C++ currently permits up to end+100000, but Python has always required
    # stamp<=end. Preserve the stricter boundary, and now name the mismatch.
    with pytest.raises(WgcBoundaryError,match='frame_after_capture_end'):
        _validate_frame_qpc(1000000,1100001,1000000,1100000,.12)
