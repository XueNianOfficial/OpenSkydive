import importlib.util
from pathlib import Path
import pytest
from openskydive.duplex import TARGETS,FOREGROUND_APPS
from openskydive.duplex.passive_scene_runner import manifest_scenes
from openskydive.duplex.passive_scene_wgc_manifest import choose_wgc_scenes
from openskydive.duplex.passive_scene_tk import TkSceneRenderer


def _fake_renderer():
    p=Path(__file__).with_name('test_duplex_passive_tk_geometry.py')
    spec=importlib.util.spec_from_file_location('wgc_balanced_fake_geometry',p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return TkSceneRenderer(m.FakeRoot(),m.FakeTk,m.FakeFonts)


def test_default_smoke_unchanged_and_fresh_balanced_split_class_coverage():
    assert choose_wgc_scenes(2,2)==manifest_scenes(2,2)
    specs=choose_wgc_scenes(10,6,balanced_pilot=True,train_seed_base=82000,val_seed_base=128000)
    assert specs==choose_wgc_scenes(10,6,balanced_pilot=True,train_seed_base=82000,val_seed_base=128000)
    train,val=specs[:10],specs[10:]
    assert [s.seed for s in train]==list(range(82000,82010))
    assert [s.seed for s in val]==list(range(128000,128006))
    assert not {s.seed for s in specs}&{s.seed for s in manifest_scenes(2,2)}
    assert not {s.layout_family for s in train}&{s.layout_family for s in val}
    assert not {s.font_family for s in train}&{s.font_family for s in val}
    assert {s.app for s in train}==set(FOREGROUND_APPS) and len({s.app for s in val})==6
    renderer=_fake_renderer();coverage={'train':set(),'val':set()}
    for scene in specs:
        renderer.apply(scene);coverage[scene.split].update(t.name for t in renderer.oracle(scene).targets)
    assert coverage['train']==coverage['val']==set(TARGETS)


@pytest.mark.parametrize('args',[
    dict(balanced_pilot=False,train_seed_base=82000,val_seed_base=128000),
    dict(balanced_pilot=True,train_seed_base=61000,val_seed_base=128000),
    dict(balanced_pilot=True,train_seed_base=82000,val_seed_base=82005),
    dict(balanced_pilot=True,train_seed_base=82000,val_seed_base=None),
])
def test_reject_overlapping_or_unarmed_seed_configuration(args):
    with pytest.raises(ValueError):choose_wgc_scenes(10,6,**args)


def test_balanced_mode_fixed_frame_count():
    with pytest.raises(ValueError):choose_wgc_scenes(12,4,balanced_pilot=True,train_seed_base=82000,val_seed_base=128000)
