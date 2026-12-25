"""Offline strict candidate helper ERROR parsing, no native helper/device."""
import importlib.util
from pathlib import Path
import pytest
from openskydive.duplex.wgc_owned_provider import WgcBoundaryError,WgcHelperFutureTimeout,_check_strict_helper_error
from openskydive.duplex.passive_scene_wgc_tk import status_event


def test_valid_controlled_timeout_retains_exact_numeric_evidence_and_never_returns_frame():
    header='ERROR WGC strict_future_frame_timeout ready=1000000 frame=1100001 begin=1000000 end=1100000 discarded=2'
    with pytest.raises(WgcHelperFutureTimeout) as e:_check_strict_helper_error(header,1000000,.12,.11)
    d=e.value.diagnostic_record();assert d=={'schema_version':1,'reason_code':'helper_future_frame_discard_timeout',
        'ready_qpc_100ns':1000000,'last_frame_qpc_100ns':1100001,'capture_begin_qpc_100ns':1000000,
        'capture_end_qpc_100ns':1100000,'discarded_count':2,'parent_receive_qpc_100ns':1200000,'received_after_ready_deadline':True}
    assert status_event('provider_helper_future_rejection',2,d,.12)['helper_future_rejection']==d
    with pytest.raises(ValueError):status_event('provider_helper_future_rejection',2,{**d,'raw_rgb':'not allowed'},.12)


@pytest.mark.parametrize('header',[
    'ERROR WGC strict_future_frame_timeout ready=1000001 frame=1100001 begin=1000001 end=1100000 discarded=2',
    'ERROR WGC strict_future_frame_timeout ready=1000000 frame=1100000 begin=1000000 end=1100000 discarded=2',
    'ERROR WGC strict_future_frame_timeout ready=1000000 frame=1100001 begin=1000000 end=1100000 discarded=0',
    'ERROR WGC strict_future_frame_timeout ready=1000000 frame=1100001 begin=1000000 end=1100000 discarded=2 extra=bad',
    'ERROR WGC strict_future_frame_timeout ready=1000000 frame=18446744073709551616 begin=1000000 end=1100000 discarded=2',
])
def test_malformed_or_inconsistent_helper_error_fails_closed(header):
    with pytest.raises(WgcBoundaryError) as e:_check_strict_helper_error(header,1000000,.12,.13)
    assert not isinstance(e.value,WgcHelperFutureTimeout)


def test_other_helper_error_is_not_misrepresented_as_numeric_timeout():
    assert _check_strict_helper_error('ERROR WGC API failed',1000000,.12,.13) is None


def test_provider_controlled_timeout_closes_exact_transport_no_retry():
    p=Path(__file__).with_name('test_duplex_wgc_owned_provider.py');spec=importlib.util.spec_from_file_location('strict_qpc_fake_transport',p);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    provider,transport,guard,ready=mod.setup();provider.arm()
    def tx(line,timeout):
        transport.commands.append(line);tick=int(line.split()[2]);return f'ERROR WGC strict_future_frame_timeout ready={tick} frame={tick+901} begin={tick+300} end={tick+900} discarded=2',b''
    transport.transaction=tx
    with pytest.raises(WgcHelperFutureTimeout) as e:provider.capture_ready(ready)
    assert e.value.diagnostic_record()['discarded_count']==2 and transport.closed
    with pytest.raises(WgcBoundaryError):provider.capture_ready(ready)
    assert len(transport.commands)==2
