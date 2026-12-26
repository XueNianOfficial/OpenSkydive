"""CPU-only preregistration checks for the exact P0 historical 16-scene diagnostic.

No window/provider/child process may be started by these tests.
"""
from dataclasses import asdict
from hashlib import sha256
import json
import subprocess
from pathlib import Path

import pytest

from openskydive.duplex import ROOT
from openskydive.duplex.passive_scene_runner import canonical_json
from openskydive.duplex.passive_scene_wgc_manifest import select_wgc_capture_plan
from openskydive.duplex.passive_scene_wgc_tk import stage_plan_context,validate_wgc_duration
from openskydive.duplex.wgc_owned_provider import MAX_NATIVE_FRAMES
from openskydive.duplex.wgc_owned_stage_provider import MAX_TRACE_RECORDS,MAX_GENERATION_RECORDS,RESERVE_TICKS

PLAN=ROOT/'research/duplex_wgc_p0_strict16_replay_plan.json'
PLAN_SHA='ca347466e5c522ca7ce64c67e47001a5e0e19bf30b45a7d1efaa8560e996c2b8'
SOURCE_SHA='0f5d4507b8d94baee28969e84ae861655c161de7e63cb5beec380e6633a066b4'
HELPER='75093dea61bd0bb98ec5b0a2471de065e7d8eebec42eb3c97a51585145982029'


def digest(path):return sha256(path.read_bytes()).hexdigest()


def plan():return json.loads(PLAN.read_text(encoding='utf-8'))


def specs():
    manifest,diagnostic=select_wgc_capture_plan(10,6,balanced_pilot=True,train_seed_base=83000,val_seed_base=129000)
    assert diagnostic is None  # old QPC-only 2/2 flag is not used; stage context is diagnostic-only
    return manifest


def test_exact_frozen_all_sixteen_and_historic_generation_eight():
    p=plan()
    src=ROOT/p['historical_source']['research_plan_path']
    assert digest(PLAN)==PLAN_SHA and digest(src)==p['historical_source']['research_plan_sha256']==SOURCE_SHA
    assert p['selected_specs']==json.loads(src.read_text(encoding='utf-8'))['scenes']
    s=specs()
    assert [x.seed for x in s]==list(range(83000,83010))+list(range(129000,129006))
    assert json.loads(json.dumps([asdict(x) for x in s]))==p['selected_specs']
    assert p['scene_list_sha256']==sha256(canonical_json(p['selected_specs'])).hexdigest()
    assert p['historical_source']['source_scene_indices_1based']==list(range(1,17))
    assert p['historical_source']['previous_accepted_prefix']==7
    assert p['historical_source']['previous_timeout_scene']==s[7].scene_id
    assert (s[7].seed,s[7].app,s[7].state,s[7].page)==(83007,'mail','unfocused',1)


def test_all_source_and_preserved_helper_pins():
    p=plan()
    short=json.loads((ROOT/'research/duplex_wgc_p0_stage_diagnostic_plan.json').read_text())
    assert len(p['source_sha256'])==16
    assert all(p['source_sha256'][path]==pin for path,pin in short['source_sha256'].items())
    # This plan is a completed historical diagnostic. The isolated opt-in P2
    # experiment intentionally changes three adapter/provider files afterward.
    # Check exact immutable original Git blobs, not a false current replay pin.
    # Current live P2 would need its own full independent source-pin preflight.
    for path,pin in p['source_sha256'].items():
        if path in ('openskydive/duplex/wgc_owned_stage_provider.py','openskydive/duplex/passive_scene_wgc.py','openskydive/duplex/passive_scene_wgc_tk.py'):
            assert sha256(subprocess.check_output(['git','show','75fe93a:'+path],cwd=ROOT)).hexdigest()==pin
        else:assert digest(ROOT/path)==pin
    assert p['helper_pins']['stage_p0']['sha256']==HELPER==short['stage_helper_sha256']
    assert p['helper_pins']['old']['sha256']=='b65b0de36fa539ff96d362d5314732a57ebb51d96c8e57ab9bad3ac82bcddf96'
    assert p['helper_pins']['strict']['sha256']=='f43c420741f2a8dc031e64455e295635540989e1cc6d0b9b03b5968e74e5fcd7'


def test_stage_context_is_diagnostic_only_and_pinned():
    p=plan()
    ctx=stage_plan_context(specs(),HELPER,PLAN,PLAN_SHA,True)
    assert ctx['source_plan_sha256']==PLAN_SHA and ctx['helper_sha256']==HELPER
    assert ctx['diagnostic_only'] is True and ctx['training_admissible'] is False
    assert p['training_admissible'] is False and p['executed'] is False
    assert p['selector']=={'balanced_pilot':True,'train_count':10,'val_count':6,'train_seed_base':83000,'val_seed_base':129000,'qpc_diagnostic':False,'stage_p0':True}


@pytest.mark.parametrize('mode',['reordered','partial','wrong-helper','wrong-plan-hash','missing-stage-opt-in'])
def test_wrong_replay_identity_cannot_arm_stage_route(mode):
    s=specs();h=HELPER;pin=PLAN_SHA;opt=True
    if mode=='reordered':s=(s[1],s[0],*s[2:])
    elif mode=='partial':s=s[:-1]
    elif mode=='wrong-helper':h='a'*64
    elif mode=='wrong-plan-hash':pin='b'*64
    elif mode=='missing-stage-opt-in':opt=False
    with pytest.raises(ValueError):stage_plan_context(s,h,PLAN,pin,opt)


def test_unchanged_original_budgets_and_trace_limits():
    p=plan()
    assert p['max_seconds']==14 and p['parent_ready_timeout_seconds']==3 and p['response_reserve_100ns']==RESERVE_TICKS==500000
    assert p['strict_parent_qpc_unchanged'] is True
    assert p['caps']=={'max_native_frames':MAX_NATIVE_FRAMES,'max_trace_records':MAX_TRACE_RECORDS,'max_generation_records':MAX_GENERATION_RECORDS,'normal_records_per_generation':25,'normal_total_records':400}
    assert len(specs())==MAX_NATIVE_FRAMES==16 and 25<MAX_GENERATION_RECORDS and 400<MAX_TRACE_RECORDS
    validate_wgc_duration(14,True)
    with pytest.raises(ValueError):validate_wgc_duration(14.001,True)
