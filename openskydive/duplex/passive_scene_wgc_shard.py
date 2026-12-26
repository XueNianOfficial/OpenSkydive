"""Pure external-pin validator for separate whole-run P2 passive acquisition.

Acquisition is not a diagnostic replay or a model-training admission. This
module does no window/capture/child creation; its paired CLI is separately
opt-in. Every run is one exact preregistered four-scene fold and never reused.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict,dataclass
from hashlib import sha256
import json
import stat
from pathlib import Path

from . import OUT,ROOT
from .passive_scene_runner import SceneSpec,canonical_json,is_hash
from .passive_scene_wgc_pulse import SOURCE_FILES,HELPER_SHA256,policy,validate_context
from .wgc_owned_provider import BACKEND,INPUT_BACKEND

DOMAIN='native_singlewindow_wgc_p2_whole_run_passive_v1'
SCHEMA_VERSION=3
REGISTRY_SCHEMA='duplex_wgc_p2_whole_run_fold_registry_v2'
ASSIGNMENT_SCHEMA='duplex_wgc_p2_whole_run_fold_assignment_v2'
SOURCE_SCHEMA='duplex_wgc_p2_whole_run_source_bundle_v1'
CAPTURE_PLAN_SCHEMA='duplex_wgc_p2_whole_run_capture_plan_v1'
PURPOSE='passive_localization_candidate_noncausal'
SHARD_ROOT_NAME='native_singlewindow_wgc_p2_whole_run_shards_v1'
FOLDS=('train','val')
SCENES_PER_RUN=4
RUNS_PER_FOLD=6
MAX_SECONDS=14
DRAFT_PATH='research/duplex_wgc_whole4_registry_draft.json'
DRAFT_RAW_SHA256='7a5e0f341010125a4ba32423f4810d7e87314b1c52fb469ccde84d40bbb1e0a3'
DRAFT_TEMPLATE_SHA256='d61a0af76c09b47b9ba8f3d0f492b7eb79cf4670da1b1eb94a211524004b7bf5'
HISTORICAL_SEED_RANGES=((0,0),(41000,41999),(61000,61023),(82000,82009),(83000,83009),
    (91000,91999),(97000,97011),(128000,128005),(129000,129005),(310000,310143),(470000,470047))
ACQUISITION_SOURCE_FILES=SOURCE_FILES+('openskydive/duplex/passive_scene_wgc_shard.py','openskydive/duplex/passive_scene_wgc_shard_tk.py')
MINIMUM={'min_runs_per_fold':2,'min_unique_frames_per_fold':24,'min_layout_families_per_fold':2,'min_font_families_per_fold':2,
         'min_app_examples_per_fold':2,'min_state_examples_per_fold':2,'min_target_positives_per_fold':3,'min_target_negatives_per_fold':3}


def need(ok:bool,message:str)->None:
    if not ok:raise ValueError(message)


def identity(value)->bool:
    return isinstance(value,str) and 1<=len(value)<=128 and all(c.isascii() and (c.isalnum() or c in '_-') for c in value)


def json_digest(value)->str:return sha256(canonical_json(value)).hexdigest()


def _pairs(items):
    out={}
    for key,value in items:
        need(key not in out,'Duplicate acquisition JSON key')
        out[key]=value
    return out


def read_research(path:Path)->tuple[dict,str]:
    path=path.resolve(strict=True)
    need(path.is_relative_to((ROOT/'research').resolve()) and path.is_file() and path.stat().st_size<=2_000_000,
         'Acquisition plan/registry/source must be bounded local research file')
    raw=path.read_bytes()
    result=json.loads(raw.decode('utf-8-sig'),object_pairs_hook=_pairs,parse_constant=lambda _:(_ for _ in ()).throw(ValueError('Nonfinite acquisition JSON')))
    need(isinstance(result,dict),'Acquisition file must contain one JSON object')
    return result,sha256(raw).hexdigest()


def spec_from(value)->SceneSpec:
    need(isinstance(value,dict) and set(value)==set(SceneSpec.__dataclass_fields__) and
         all(type(value[k]) is int for k in ('seed','page','theme','slider_value')) and
         isinstance(value['toggles'],list) and len(value['toggles'])==3 and all(type(x) is bool for x in value['toggles']),
         'Invalid acquisition SceneSpec fields/types')
    return SceneSpec(**{**value,'toggles':tuple(value['toggles'])})


def scene_values(specs:tuple[SceneSpec,...])->list[dict]:
    return json.loads(canonical_json([asdict(s) for s in specs]))


@dataclass(frozen=True)
class ShardAssignment:
    schema:str
    registry_id:str
    registry_sha256:str
    shard_id:str
    run_id:str
    whole_run_fold:str
    purpose:str
    diagnostic_only:bool
    helper_sha256:str
    source_bundle_sha256:str
    planned_scenes_sha256:str

    def json(self)->dict:return asdict(self)


def check_assignment(assignment:ShardAssignment,run_id:str,helper_sha256:str,specs:tuple[SceneSpec,...]|None=None):
    need(isinstance(assignment,ShardAssignment) and assignment.schema==ASSIGNMENT_SCHEMA and assignment.purpose==PURPOSE
         and assignment.diagnostic_only is False and all(identity(x) for x in (assignment.registry_id,assignment.shard_id,assignment.run_id))
         and assignment.whole_run_fold in FOLDS and assignment.run_id==run_id
         and helper_sha256==HELPER_SHA256==assignment.helper_sha256
         and all(is_hash(x) for x in (assignment.registry_sha256,assignment.source_bundle_sha256,assignment.planned_scenes_sha256)),
         'Invalid whole-run acquisition assignment identity')
    if specs is not None:
        need(type(specs) is tuple and len(specs)==SCENES_PER_RUN and all(isinstance(s,SceneSpec) and s.split==assignment.whole_run_fold for s in specs)
             and len({s.seed for s in specs})==len({s.scene_id for s in specs})==SCENES_PER_RUN
             and json_digest(scene_values(specs))==assignment.planned_scenes_sha256,'Acquisition exact four-scene fold differs from assignment')


def validate_registry(registry:dict,expected_registry_sha256:str,helper_sha256:str,source_bundle_sha256:str)->list[dict]:
    keys={'schema','registry_id','domain','capture_backend','input_backend','purpose','helper_sha256','source_bundle_sha256','coverage_policy','shards'}
    need(isinstance(registry,dict) and set(registry)==keys and registry['schema']==REGISTRY_SCHEMA
         and identity(registry['registry_id']) and all(is_hash(x) for x in (expected_registry_sha256,helper_sha256,source_bundle_sha256))
         and json_digest(registry)==expected_registry_sha256,'Unreviewed acquisition registry identity')
    need((registry['domain'],registry['capture_backend'],registry['input_backend'],registry['purpose'])==(DOMAIN,BACKEND,INPUT_BACKEND,PURPOSE)
         and registry['helper_sha256']==helper_sha256==HELPER_SHA256 and registry['source_bundle_sha256']==source_bundle_sha256,'Acquisition helper/source/domain/purpose mismatch')
    # This version is only the independently reviewed prospective v1 draft
    # upgraded to the separate v2 registry identity; no swaps/reseeding/spares.
    draft,raw=read_research(ROOT/DRAFT_PATH);template=draft.get('registry_template')
    need(raw==DRAFT_RAW_SHA256 and isinstance(template,dict) and json_digest(template)==DRAFT_TEMPLATE_SHA256 and
         template.get('helper_sha256') is None and template.get('source_bundle_sha256') is None and
         registry['registry_id']==template.get('registry_id') and registry['shards']==template.get('shards') and
         registry['coverage_policy']==template.get('coverage_policy'),'Acquisition differs from immutable reviewed draft')
    need(tuple(tuple(r) for r in draft['history']['seed_ranges'])==HISTORICAL_SEED_RANGES,'Acquisition historical seed exclusion changed')
    coverage=registry['coverage_policy']
    need(isinstance(coverage,dict) and set(coverage)==set(MINIMUM)
         and all(type(coverage[k]) is int and coverage[k]>=v for k,v in MINIMUM.items()),'Acquisition registry coverage policy below floor')
    shards=registry['shards'];need(isinstance(shards,list) and len(shards)==2*RUNS_PER_FOLD,'Acquisition registry requires exact twelve whole runs')
    shard_ids=set();run_ids=set();scene_ids=set();seeds=set();counts=Counter()
    groups={f:{'layout_family':set(),'font_family':set()} for f in FOLDS}
    for shard in shards:
        need(isinstance(shard,dict) and set(shard)=={'shard_id','run_id','fold','scenes'},'Invalid acquisition run definition')
        sid,rid,fold=shard['shard_id'],shard['run_id'],shard['fold']
        need(identity(sid) and identity(rid) and fold in FOLDS and sid.casefold() not in shard_ids and rid.casefold() not in run_ids,'Duplicate/invalid acquisition run identity')
        shard_ids.add(sid.casefold());run_ids.add(rid.casefold());counts[fold]+=1
        need(isinstance(shard['scenes'],list) and len(shard['scenes'])==SCENES_PER_RUN,'Acquisition requires exactly four scenes per run')
        for value in shard['scenes']:
            s=spec_from(value)
            need(s.split==fold and identity(s.scene_id) and s.scene_id.casefold() not in scene_ids and s.seed not in seeds
                 and 1<=s.seed<=2**31-1 and not any(lo<=s.seed<=hi for lo,hi in HISTORICAL_SEED_RANGES) and s.layout_family in ('left_narrow','left_wide','right_narrow','right_wide')
                 and s.font_family in ('Segoe UI','Tahoma','Arial','Calibri'),'Acquisition mixed/reused/invalid scene or layout/font')
            scene_ids.add(s.scene_id.casefold());seeds.add(s.seed)
            groups[fold]['layout_family'].add(s.layout_family.casefold());groups[fold]['font_family'].add(s.font_family.casefold())
    need(all(counts[f]==RUNS_PER_FOLD for f in FOLDS)
         and all(not groups['train'][k]&groups['val'][k] for k in ('layout_family','font_family')),'Acquisition fold group overlap/count mismatch')
    return shards


def assignment_for(registry:dict,shard:dict,registry_sha256:str)->ShardAssignment:
    return ShardAssignment(ASSIGNMENT_SCHEMA,registry['registry_id'],registry_sha256,shard['shard_id'],shard['run_id'],
        shard['fold'],PURPOSE,False,registry['helper_sha256'],registry['source_bundle_sha256'],json_digest(shard['scenes']))


def verify_source_bundle(bundle:dict,expected_sha256:str):
    need(isinstance(bundle,dict) and set(bundle)=={'schema','source_sha256'} and bundle['schema']==SOURCE_SCHEMA
         and is_hash(expected_sha256) and json_digest(bundle)==expected_sha256,'Unreviewed acquisition source bundle')
    pins=bundle['source_sha256']
    need(isinstance(pins,dict) and set(pins)==set(ACQUISITION_SOURCE_FILES) and len(pins)==24,'Acquisition exact source allowlist mismatch')
    for ref,pin in pins.items():
        need(is_hash(pin),'Invalid acquisition source pin')
        path=(ROOT/ref).resolve(strict=True)
        need(path.is_relative_to(ROOT.resolve()) and path.is_file() and sha256(path.read_bytes()).hexdigest()==pin,'Acquisition source pin mismatch')


def capture_plan_value(shard:dict,assignment:ShardAssignment,bundle:dict)->dict:
    return {'schema':CAPTURE_PLAN_SCHEMA,'selected_specs':shard['scenes'],'stage_helper_sha256':assignment.helper_sha256,
            'header_pulse_policy':policy(),'training_admissible':False,'shard_assignment':assignment.json(),
            'source_sha256':bundle['source_sha256'],'max_seconds':MAX_SECONDS}


def stage_context_for(assignment:ShardAssignment,plan_sha256:str)->dict:
    return {'variant':'wgc_stage_p0_v1','source_plan_sha256':plan_sha256,'helper_sha256':assignment.helper_sha256,
            'trace_file':'native_stage_trace.jsonl','trace_manifest':'stage_trace_manifest.json','diagnostic_only':True,'training_admissible':False}


def pulse_context_for(stage:dict)->dict:
    return validate_context(stage,{'source_plan_sha256':stage['source_plan_sha256'],'helper_sha256':stage['helper_sha256'],**policy()})


def output_for(assignment:ShardAssignment)->Path:
    return OUT/SHARD_ROOT_NAME/assignment.registry_id/assignment.shard_id


@dataclass(frozen=True)
class AcquisitionContract:
    assignment:ShardAssignment
    specs:tuple[SceneSpec,...]
    registry_path:Path
    registry_sha256:str
    source_bundle_path:Path
    source_bundle_sha256:str
    capture_plan_path:Path
    capture_plan_sha256:str
    stage_context:dict
    pulse_context:dict
    output:Path


def load_contract(registry_path:Path,registry_sha256:str,bundle_path:Path,bundle_sha256:str,
                  capture_plan_path:Path,capture_plan_sha256:str,shard_id:str,helper_sha256:str)->AcquisitionContract:
    registry,_=read_research(registry_path);bundle,_=read_research(bundle_path)
    shards=validate_registry(registry,registry_sha256,helper_sha256,bundle_sha256)
    verify_source_bundle(bundle,bundle_sha256)
    selected=[s for s in shards if s['shard_id']==shard_id]
    need(len(selected)==1,'Acquisition shard not preregistered');shard=selected[0]
    assignment=assignment_for(registry,shard,registry_sha256);specs=tuple(spec_from(s) for s in shard['scenes'])
    check_assignment(assignment,assignment.run_id,helper_sha256,specs)
    plan,raw_sha=read_research(capture_plan_path)
    need(raw_sha==capture_plan_sha256 and is_hash(capture_plan_sha256) and plan==capture_plan_value(shard,assignment,bundle),
         'Acquisition capture plan mismatch')
    stage=stage_context_for(assignment,capture_plan_sha256);pulse=pulse_context_for(stage)
    target=output_for(assignment)
    need(target.resolve().is_relative_to(OUT.resolve()) and target.resolve()==target.absolute(),'Acquisition path link/escape')
    return AcquisitionContract(assignment,specs,registry_path.resolve(),registry_sha256,bundle_path.resolve(),bundle_sha256,
                               capture_plan_path.resolve(),capture_plan_sha256,stage,pulse,target)


def check_reserved_log(contract:AcquisitionContract)->None:
    logfile=contract.output.with_name(contract.output.name+'.supervisor.log')
    metadata=logfile.lstat()
    need(logfile.resolve()==logfile.absolute() and stat.S_ISREG(metadata.st_mode) and not logfile.is_symlink()
         and not (getattr(metadata,'st_file_attributes',0)&getattr(stat,'FILE_ATTRIBUTE_REPARSE_POINT',0)),
         'Acquisition requires exact ordinary reserved supervisor log')


def check_contract(contract:AcquisitionContract,output:Path,specs:tuple[SceneSpec,...],helper_sha256:str,
                   stage:dict|None,pulse:dict|None,max_seconds:float):
    need(isinstance(contract,AcquisitionContract) and output.resolve()==contract.output.resolve()==output_for(contract.assignment).resolve()
         and contract.output.resolve()==contract.output.absolute() and specs==contract.specs and max_seconds==MAX_SECONDS
         and is_hash(contract.capture_plan_sha256),'Acquisition run route differs from frozen contract')
    check_assignment(contract.assignment,contract.assignment.run_id,helper_sha256,specs)
    # The CLI validates independently in supervisor and worker. Re-read the
    # actual immutable external files again at the core before any native call
    # to prevent a caller forging an internally consistent dataclass.
    external=load_contract(contract.registry_path,contract.registry_sha256,contract.source_bundle_path,contract.source_bundle_sha256,
                           contract.capture_plan_path,contract.capture_plan_sha256,contract.assignment.shard_id,helper_sha256)
    need(external==contract,'Acquisition contract not bound to external pins')
    need(stage==contract.stage_context==stage_context_for(contract.assignment,contract.capture_plan_sha256)
         and pulse==contract.pulse_context==pulse_context_for(stage),'Acquisition instrumentation context mismatch')
