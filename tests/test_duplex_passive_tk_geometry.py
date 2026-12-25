"""Headless geometry contract for the isolated passive Tk renderer."""
import pytest
from openskydive.duplex import TARGETS
from openskydive.duplex.passive_scene_runner import (
    FULL_H, WITNESS_H, WITNESS_ZERO, WITNESS_ONE, LayoutPending, manifest_scenes,
    oracle_arrays, scene_digest, witness_bits, witness_hex,
)
from openskydive.duplex.passive_scene_tk import TkSceneRenderer


class FakeRoot:
    def winfo_width(self):return 960
    def winfo_height(self):return FULL_H


class FakeCanvas:
    def __init__(self,*args,**kwargs):self.items={};self.pos=(0,0,1,1);self.seq=0;self.mapped=False
    def place(self,x,y,width,height):self.pos=(x,y,width,height);self.mapped=True
    def delete(self,*args):self.items={}
    def configure(self,**kwargs):pass
    def _item(self,kind,*coords,**kwargs):
        self.seq+=1;self.items[self.seq]=(kind,coords,kwargs);return self.seq
    def create_text(self,*a,**kw):return self._item("text",*a,**kw)
    def create_rectangle(self,*a,**kw):return self._item("rectangle",*a,**kw)
    def create_oval(self,*a,**kw):return self._item("oval",*a,**kw)
    def create_line(self,*a,**kw):return self._item("line",*a,**kw)
    def winfo_x(self):return self.pos[0]
    def winfo_y(self):return self.pos[1]
    def winfo_width(self):return self.pos[2]
    def winfo_height(self):return self.pos[3]
    def winfo_ismapped(self):return self.mapped
    def coords(self,item):return self.items[item][1]


class FakeTk:
    Canvas=FakeCanvas


class FakeFont:
    def __init__(self,root,family,size):self.family=family
    def actual(self,key):return self.family


class FakeFonts:
    Font=FakeFont


def test_actual_renderer_geometry_and_target_coverage_over_100_declarative_scenes():
    renderer=TkSceneRenderer(FakeRoot(),FakeTk,FakeFonts)
    coverage={"train":set(),"val":set()}
    digests=set()
    for generation,spec in enumerate(manifest_scenes(50,50),1):
        renderer.apply(spec)
        first=renderer.oracle(spec)
        digest=scene_digest(spec,first);digests.add(digest)
        bits=witness_bits(witness_hex(generation,digest))
        renderer.witness(bits)
        assert renderer.oracle(spec)==first
        assert len(renderer.marker.items)==48
        for i,(kind,coords,style) in enumerate(renderer.marker.items.values()):
            assert kind=="rectangle" and coords==(i*20,0,(i+1)*20,WITNESS_H)
            assert style["fill"]=="#%02x%02x%02x"%(WITNESS_ONE if bits[i] else WITNESS_ZERO)
        arrays=oracle_arrays(first)
        coverage[spec.split].update(t.name for t in first.targets)
        assert int(arrays["target_present"].sum())==len(first.targets)
        for target in first.targets:
            x0,y0,x1,y1=target.xyxy
            assert 0<=x0<x1<=960 and 0<=y0<y1<=600
    assert len(digests)==100
    assert coverage["train"] == coverage["val"] == set(TARGETS)


def test_renderer_refuses_unstable_child_geometry():
    renderer=TkSceneRenderer(FakeRoot(),FakeTk,FakeFonts)
    spec=manifest_scenes(2,2)[0];renderer.apply(spec)
    renderer.dock.pos=(1,*renderer.dock.pos[1:])
    with pytest.raises(LayoutPending):renderer.oracle(spec)


def test_renderer_refuses_unavailable_font():
    class Fallback(FakeFont):
        def actual(self,key):return "Unrequested fallback"
    class Fonts:Font=Fallback
    renderer=TkSceneRenderer(FakeRoot(),FakeTk,Fonts)
    with pytest.raises(ValueError,match="font unavailable"):
        renderer.apply(manifest_scenes(2,2)[0])


def test_smoke_four_scenes_are_disjoint_and_cover_different_apps():
    specs=manifest_scenes(2,2)
    assert [s.app for s in specs]==["none","calc","settings","notes"]
    train,val=specs[:2],specs[2:]
    assert not {s.seed for s in train}&{s.seed for s in val}
    assert not {s.layout_family for s in train}&{s.layout_family for s in val}
    assert not {s.font_family for s in train}&{s.font_family for s in val}


def test_outer_supervisor_normal_exit_and_exact_process_timeout_only():
    import subprocess
    from openskydive.duplex.passive_scene_tk import wait_owned_child
    class Child:
        def __init__(self, outcomes):self.outcomes=iter(outcomes);self.calls=[]
        def wait(self,timeout):
            self.calls.append(("wait",timeout));x=next(self.outcomes)
            if x is None:raise subprocess.TimeoutExpired("owned fake child",timeout)
            return x
        def terminate(self):self.calls.append(("terminate",))
        def kill(self):self.calls.append(("kill",))
    normal=Child([0]);assert wait_owned_child(normal,18)==(0,False)
    assert normal.calls==[("wait",18)]
    late=Child([None,70]);assert wait_owned_child(late,18)==(70,True)
    assert late.calls==[("wait",18),("terminate",),("wait",1)]
    stuck=Child([None,None,70]);assert wait_owned_child(stuck,18)==(70,True)
    assert stuck.calls==[("wait",18),("terminate",),("wait",1),("kill",),("wait",1)]
