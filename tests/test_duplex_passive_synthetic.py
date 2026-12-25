import numpy as np
import pytest
from openskydive.duplex.passive_scene_synthetic import render_synthetic, synthetic_specs, TRAIN_BASE, VAL_BASE
from openskydive.duplex.passive_scene_runner import decode_visual_witness, oracle_arrays


def test_seeded_synthetic_is_deterministic_and_witness_free():
    spec=synthetic_specs('train',12)[4]
    a,oa,ma=render_synthetic(spec);b,ob,mb=render_synthetic(spec)
    assert a.shape==(600,960,3) and a.dtype==np.uint8
    assert np.array_equal(a,b) and oa==ob and ma==mb
    with pytest.raises(ValueError):decode_visual_witness(a[:24])


def test_synthetic_seed_and_font_families_disjoint():
    train=synthetic_specs('train',144);val=synthetic_specs('val',48)
    assert {s.seed for s in train}==set(range(TRAIN_BASE,TRAIN_BASE+144))
    assert {s.seed for s in val}==set(range(VAL_BASE,VAL_BASE+48))
    assert not {s.seed for s in train}&{s.seed for s in val}
    assert not {s.font_family for s in train}&{s.font_family for s in val}
    assert all(0<=s.slider_value<=100 for s in train+val)


def test_source_geometry_raster_target_patches_visible_and_aligned():
    for spec in synthetic_specs('val',12):
        rgb,oracle,meta=render_synthetic(spec);arrays=oracle_arrays(oracle)
        assert arrays['target_present'].sum()==len(oracle.targets)
        assert abs(meta['dx'])<=7 and abs(meta['dy'])<=7
        for t in oracle.targets:
            x0,y0,x1,y1=t.xyxy
            crop=rgb[max(0,int(y0)-3):min(600,int(y1)+4),max(0,int(x0)-3):min(960,int(x1)+4)]
            assert crop.size and crop.max()>crop.min()
