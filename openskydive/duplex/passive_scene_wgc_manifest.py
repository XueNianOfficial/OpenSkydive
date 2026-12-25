"""Predeclared distinct WGC reliability manifests (no GUI/native imports)."""
from __future__ import annotations
import random
import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from . import ROOT
from .passive_scene_runner import SceneSpec,manifest_scenes

# Historical PrintWindow/WGC smoke and incomplete native candidate seed ranges
# are excluded. This is a fresh explicitly selected experiment, not a relabel.
RESERVED=((61000,61023),(97000,97011),(41000,41999),(91000,91999),(310000,310143),(470000,470047))
TRAIN_APPS_STATES=(('none','unfocused'),('notepad','saved'),('notes','ready'),('calc','busy'),
                   ('settings','ready'),('files','modal'),('calendar','saved'),('mail','unfocused'),
                   ('terminal','busy'),('calc','ready'))
VAL_APPS_STATES=(('notepad','ready'),('notes','busy'),('calc','ready'),('settings','busy'),('mail','modal'),('none','unfocused'))


def choose_wgc_scenes(train_count: int,val_count: int,*,balanced_pilot: bool=False,
                      train_seed_base: int|None=None,val_seed_base: int|None=None) -> tuple[SceneSpec,...]:
    if not balanced_pilot:
        if train_seed_base is not None or val_seed_base is not None:raise ValueError('Fresh seed bases require explicit balanced pilot')
        return manifest_scenes(train_count,val_count)  # original smoke/default unchanged
    if (train_count,val_count)!=(10,6) or type(train_seed_base) is not int or type(val_seed_base) is not int:
        raise ValueError('Balanced WGC reliability pilot requires exactly 10/6 with explicit seed bases')
    assert train_seed_base is not None and val_seed_base is not None
    train_ids=set(range(train_seed_base,train_seed_base+10));val_ids=set(range(val_seed_base,val_seed_base+6))
    all_ids=train_ids|val_ids
    if (min(all_ids)<1 or max(all_ids)>2**31-1 or train_ids&val_ids or
        any(lo<=v<=hi for v in all_ids for lo,hi in RESERVED)):
        raise ValueError('Seed families overlap historical/each other or are invalid')
    result=[]
    for split,base,apps in (('train',train_seed_base,TRAIN_APPS_STATES),('val',val_seed_base,VAL_APPS_STATES)):
        for i,(app,state) in enumerate(apps):
            seed=base+i;rng=random.Random(seed)
            # Reserve left vs right layout and different fonts for held-out
            # within-run groups; page alternates to cover both launcher pages.
            layout=('left' if split=='train' else 'right')+('_wide' if rng.randrange(2) else '_narrow')
            font=(('Segoe UI','Tahoma') if split=='train' else ('Arial','Calibri'))[rng.randrange(2)]
            result.append(SceneSpec(f'wgc-balanced-{split}-{seed}',split,seed,layout,font,app,state,
                                    (i+(split=='val'))%2,rng.randrange(3),rng.randint(15,85),tuple(bool(rng.getrandbits(1)) for _ in range(3))))
    return tuple(result)


DIAGNOSTIC_SOURCE_PLAN_SHA256="6334568e3047c70a43b733bbd90ab6a684b226ffe98b11819dbba349d869a956"
DIAGNOSTIC_SOURCE_INDICES=(1,2,11,12)  # one-based; exact failed prefix + first two val


def choose_wgc_qpc_diagnostic(expected_sha256: str,*,source: Path=ROOT/"research"/"duplex_wgc_balanced_pilot_plan.json") -> tuple[tuple[SceneSpec,...],dict]:
    """Fixed non-training selection from the previously frozen failed run.

    No scene is regenerated/reseeded/reordered. The original full plan's bytes
    and all 16 SceneSpecs must still match the historical pinned manifest.
    """
    if expected_sha256!=DIAGNOSTIC_SOURCE_PLAN_SHA256 or sha256(source.read_bytes()).hexdigest()!=expected_sha256:
        raise ValueError('Frozen QPC diagnostic source plan hash mismatch')
    source_plan=json.loads(source.read_text(encoding='utf-8'))
    all_specs=choose_wgc_scenes(10,6,balanced_pilot=True,train_seed_base=82000,val_seed_base=128000)
    if json.loads(json.dumps([asdict(s) for s in all_specs]))!=source_plan.get('scenes'):
        raise ValueError('Frozen QPC diagnostic original scene definitions changed')
    selected=tuple(all_specs[i-1] for i in DIAGNOSTIC_SOURCE_INDICES)
    diagnostic={"purpose":"qpc_rejection_diagnostic_only","source_plan_sha256":expected_sha256,
                "source_scene_indices_1based":list(DIAGNOSTIC_SOURCE_INDICES),
                "source_scene_ids":[s.scene_id for s in selected],"source_seeds":[s.seed for s in selected],
                "training_admissible":False}
    return selected,diagnostic


def select_wgc_capture_plan(train_count:int,val_count:int,*,balanced_pilot:bool=False,train_seed_base:int|None=None,
                            val_seed_base:int|None=None,qpc_diagnostic:bool=False,diagnostic_source_sha256:str|None=None):
    if qpc_diagnostic:
        if ((train_count,val_count)!=(2,2) or balanced_pilot or train_seed_base is not None or val_seed_base is not None
                or diagnostic_source_sha256 is None):
            raise ValueError('Explicit QPC diagnostic requires fixed 2/2, pinned source hash and no seed/plan override')
        return choose_wgc_qpc_diagnostic(diagnostic_source_sha256)
    if diagnostic_source_sha256 is not None:raise ValueError('Diagnostic source hash requires explicit QPC diagnostic mode')
    return choose_wgc_scenes(train_count,val_count,balanced_pilot=balanced_pilot,train_seed_base=train_seed_base,val_seed_base=val_seed_base),None
