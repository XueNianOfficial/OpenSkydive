"""CPU-only exact historical diagnostic plan and durable numeric sideband checks."""
from dataclasses import asdict,replace
from pathlib import Path
import json,queue,threading,time
import pytest
from openskydive.duplex.passive_scene_runner import CollectionResult,ReadyScene,SceneOracle,TargetBox,scene_digest,witness_hex,manifest_scenes,CaptureFailure
from openskydive.duplex.passive_scene_wgc_manifest import (DIAGNOSTIC_SOURCE_PLAN_SHA256,choose_wgc_qpc_diagnostic,select_wgc_capture_plan)
from openskydive.duplex.passive_scene_wgc import AckJournal,prepare_output,write_result,WgcWriterSession,writer_worker
from openskydive.duplex.passive_scene_wgc_tk import status_event,validate_wgc_duration
from openskydive.duplex.wgc_owned_provider import WgcQpcRejection


def test_exact_frozen_four_scene_diagnostic_preserves_historical_specs():
    specs,meta=choose_wgc_qpc_diagnostic(DIAGNOSTIC_SOURCE_PLAN_SHA256)
    assert [s.seed for s in specs]==[82000,82001,128000,128001]
    assert [s.split for s in specs]==['train','train','val','val']
    assert (specs[1].app,specs[1].state,specs[1].layout_family,specs[1].font_family,specs[1].page)==('notepad','saved','left_narrow','Segoe UI',1)
    assert meta['source_scene_indices_1based']==[1,2,11,12] and meta['training_admissible'] is False
    prior=json.loads(Path('research/duplex_wgc_balanced_pilot_plan.json').read_text(encoding='utf-8'))['scenes']
    assert json.loads(json.dumps([asdict(s) for s in specs]))==[prior[i-1] for i in (1,2,11,12)]


def test_diagnostic_is_explicit_pinned_and_no_seed_override():
    assert select_wgc_capture_plan(2,2)==(manifest_scenes(2,2),None)
    for args in ({'qpc_diagnostic':True},{'qpc_diagnostic':True,'diagnostic_source_sha256':'a'*64},
                 {'qpc_diagnostic':False,'diagnostic_source_sha256':DIAGNOSTIC_SOURCE_PLAN_SHA256},
                 {'qpc_diagnostic':True,'diagnostic_source_sha256':DIAGNOSTIC_SOURCE_PLAN_SHA256,'balanced_pilot':True},
                 {'qpc_diagnostic':True,'diagnostic_source_sha256':DIAGNOSTIC_SOURCE_PLAN_SHA256,'train_seed_base':82000}):
        with pytest.raises(ValueError):select_wgc_capture_plan(2,2,**args)
    with pytest.raises(ValueError):select_wgc_capture_plan(3,2,qpc_diagnostic=True,diagnostic_source_sha256=DIAGNOSTIC_SOURCE_PLAN_SHA256)
    assert select_wgc_capture_plan(2,2,qpc_diagnostic=True,diagnostic_source_sha256=DIAGNOSTIC_SOURCE_PLAN_SHA256)==choose_wgc_qpc_diagnostic(DIAGNOSTIC_SOURCE_PLAN_SHA256)


def test_diagnostic_plan_final_binding_and_tamper_rejected(tmp_path):
    specs,meta=choose_wgc_qpc_diagnostic(DIAGNOSTIC_SOURCE_PLAN_SHA256);out=tmp_path/'diag'
    prepare_output(out,'run','a'*64,specs,meta)
    final=write_result(out,'run','a'*64,specs,CollectionResult(False,'offline fixture',(),()),AckJournal(out,'run','a'*64),diagnostic=meta)
    assert final['diagnostic']==meta and not final['training_admissible'] and not final['complete']
    assert json.loads((out/'planned_manifest.json').read_text(encoding='utf-8'))['diagnostic']==meta
    changed=(replace(specs[0],theme=(specs[0].theme+1)%3),)+specs[1:]
    with pytest.raises(ValueError):prepare_output(tmp_path/'bad','run','a'*64,changed,meta)


def test_structured_numeric_mapping_preserves_all_fields_even_long_reason():
    exc=WgcQpcRejection(('frame_before_ready','frame_after_capture_end','capture_begin_before_ready','capture_end_before_begin','capture_end_after_receive_tolerance'),
                        100000000000,99999999999,99999999998,12,3)
    record=exc.diagnostic_record();event=status_event('provider_qpc_rejection',2,record,123.4)
    assert event['qpc_rejection']==record and event['qpc_rejection']['capture_end_qpc_100ns']==12
    assert len(json.dumps(event['qpc_rejection']))>240 and len(json.dumps(event))>300
    assert set(record)=={'schema_version','reason_codes','ready_qpc_100ns','frame_qpc_100ns','capture_begin_qpc_100ns','capture_end_qpc_100ns','parent_receive_qpc_100ns','receive_tolerance_100ns','previous_frame_qpc_100ns'}
    with pytest.raises(ValueError):status_event('provider_qpc_rejection',2,{**record,'pixel':'private'},123.4)


def test_worker_rejection_sideband_before_generic_failure_no_candidate(tmp_path):
    specs,meta=choose_wgc_qpc_diagnostic(DIAGNOSTIC_SOURCE_PLAN_SHA256);out=tmp_path/'run';prepare_output(out,'run','a'*64,specs,meta)
    spec=specs[0];oracle=SceneOracle(spec.scene_id,spec.app,spec.state,spec.page,spec.layout_family,spec.font_family,(TargetBox('page_flip',(5.,10.,30.,40.)),));digest=scene_digest(spec,oracle);now=time.perf_counter();ready=ReadyScene(1,spec,oracle,digest,witness_hex(1,digest),now,now+3)
    exc=WgcQpcRejection(('frame_nonmonotonic',),1000000,1100000,1000000,1200000,1300000,1100000)
    class Provider:
        def __init__(self):self.closed=False;self.calls=0
        def arm(self):pass
        def capture_ready(self,_ready):self.calls+=1;raise exc
        def close(self):self.closed=True
    provider=Provider();events=[];stop=threading.Event();session=WgcWriterSession(provider,out,'run','a'*64,lambda:None,stop,lambda stage,g,detail:events.append(status_event(stage,g,detail,time.perf_counter())))
    rq=queue.Queue(maxsize=1);aq=queue.Queue(maxsize=1);rq.put_nowait(ready);writer_worker(session,rq,aq,threading.Event(),threading.Event())
    assert provider.closed and provider.calls==1 and isinstance(aq.get_nowait(),CaptureFailure) and not list((out/'frames').iterdir())
    stages=[e['stage'] for e in events];assert stages.index('provider_qpc_rejection')<stages.index('provider_failure')
    row=next(e for e in events if e['stage']=='provider_qpc_rejection');assert row['qpc_rejection']==exc.diagnostic_record()


def test_diagnostic_time_bound_is_stricter_than_general_prototype():
    validate_wgc_duration(14,True);validate_wgc_duration(30,False)
    with pytest.raises(ValueError):validate_wgc_duration(14.001,True)
    with pytest.raises(ValueError):validate_wgc_duration(31,False)
