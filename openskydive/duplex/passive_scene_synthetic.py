"""Headless source-defined passive-scene synthetic rasterizer.

Uses the same declared Canvas geometry/oracle as the native fixture. Pillow
rasterization and randomized fonts/colors/translation are a distinct synthetic
domain; this is not a pixel-perfect reproduction of Tk/Windows and never reads
native captures or opens a window.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageColor

from . import ARENA_H, ARENA_W, FOREGROUND_APPS, STATES
from .passive_scene_runner import FULL_H, WITNESS_H, SceneSpec, SceneOracle, TargetBox, oracle_arrays
from .passive_scene_tk import TkSceneRenderer

DOMAIN = "synthetic_canvas_domain_randomized_v1"
FONT_FILES = {"Segoe UI":"segoeui.ttf","Tahoma":"tahoma.ttf","Arial":"arial.ttf",
              "Calibri":"calibri.ttf","Verdana":"verdana.ttf"}
TRAIN_FONTS=("Segoe UI","Tahoma","Arial")
VAL_FONTS=("Calibri","Verdana")
TRAIN_BASE=310000
VAL_BASE=470000


@lru_cache(maxsize=256)
def _load_font(family: str, pixels: int):
    import os
    file=Path(os.environ.get("WINDIR",r"C:\Windows"))/"Fonts"/FONT_FILES[family]
    if not file.is_file():raise FileNotFoundError(f"Synthetic renderer requires standard font: {family}")
    return ImageFont.truetype(str(file),pixels)


class _Font:
    def __init__(self,root,family,size):
        self.family=family
        self.pixel_size=max(8,round(size*root.font_scale))
        self.font=_load_font(family,self.pixel_size)
    def actual(self,key):
        if key!="family":raise ValueError(key)
        return self.family


class _Fonts:
    Font=_Font


class _Root:
    def __init__(self,font_scale):self.font_scale=font_scale
    def winfo_width(self):return ARENA_W
    def winfo_height(self):return FULL_H


class _Canvas:
    """Small record/replay adapter for the renderer's documented draw subset."""
    def __init__(self,root,**kwargs):
        self.root=root;self.items={};self.seq=0;self.pos=(0,0,1,1);self.mapped=False;self.bg="#000000"
    def place(self,x,y,width,height):self.pos=(x,y,width,height);self.mapped=True
    def delete(self,*args):self.items={}
    def configure(self,**kwargs):self.bg=kwargs.get("bg",self.bg)
    def _item(self,kind,*coords,**kwargs):
        self.seq+=1;self.items[self.seq]=(kind,coords,kwargs);return self.seq
    def create_rectangle(self,*a,**k):return self._item("rectangle",*a,**k)
    def create_oval(self,*a,**k):return self._item("ellipse",*a,**k)
    def create_line(self,*a,**k):return self._item("line",*a,**k)
    def create_text(self,*a,**k):return self._item("text",*a,**k)
    def winfo_x(self):return self.pos[0]
    def winfo_y(self):return self.pos[1]
    def winfo_width(self):return self.pos[2]
    def winfo_height(self):return self.pos[3]
    def winfo_ismapped(self):return self.mapped
    def coords(self,item):return self.items[item][1]
    def raster(self):
        img=Image.new("RGB",self.pos[2:],ImageColor.getrgb(self.bg));d=ImageDraw.Draw(img)
        for kind,coords,style in self.items.values():
            if kind in ("rectangle","ellipse"):
                kw={"fill":style.get("fill") or None,"outline":style.get("outline") or None,
                    "width":max(1,int(style.get("width",1)))}
                getattr(d,kind)(coords,**kw)
            elif kind=="line":d.line(coords,fill=style.get("fill"),width=int(style.get("width",1)))
            elif kind=="text":
                anchor={"center":"mm","w":"lm","e":"rm"}[style["anchor"]]
                d.text(coords,style["text"],font=style["font"].font,fill=style["fill"],anchor=anchor)
            else:raise ValueError(f"Unsupported primitive: {kind}")
        return img


class _Tk:
    Canvas=_Canvas


def synthetic_specs(split: str, count: int) -> tuple[SceneSpec,...]:
    if split not in ("train","val") or not 9<=count<=512:raise ValueError("Invalid synthetic split/count")
    base=TRAIN_BASE if split=="train" else VAL_BASE
    fonts=TRAIN_FONTS if split=="train" else VAL_FONTS
    rows=[]
    for i in range(count):
        seed=base+i;g=random.Random(seed)
        app=FOREGROUND_APPS[(i+(0 if split=="train" else 4))%len(FOREGROUND_APPS)]
        state=STATES[(i//len(FOREGROUND_APPS)+i%3+(split=="val"))%len(STATES)]
        rows.append(SceneSpec(f"synthetic-{split}-{seed}",split,seed,
            g.choice(("left_narrow","left_wide","right_narrow","right_wide")),g.choice(fonts),
            app,state,g.randrange(2),g.randrange(3),g.randint(12,88),tuple(bool(g.getrandbits(1)) for _ in range(3))))
    return tuple(rows)


def _translated(img: np.ndarray, dx: int, dy: int) -> np.ndarray:
    # Edge padding (not cyclic roll), preserving content alignment with labels.
    pad=max(abs(dx),abs(dy));p=np.pad(img,((pad,pad),(pad,pad),(0,0)),mode="edge")
    return np.ascontiguousarray(p[pad-dy:pad-dy+ARENA_H,pad-dx:pad-dx+ARENA_W])


def render_synthetic(spec: SceneSpec) -> tuple[np.ndarray,SceneOracle,dict]:
    """Return independent synthetic RGB, exact shifted oracle and nuisance metadata."""
    rng=np.random.default_rng(spec.seed)
    font_scale=float(rng.uniform(1.19,1.49))
    root=_Root(font_scale);renderer=TkSceneRenderer(root,_Tk,_Fonts)
    renderer.apply(spec);oracle=renderer.oracle(spec)
    # No witness canvas at all in model RGB, even during synthetic renders.
    full=Image.new("RGB",(ARENA_W,ARENA_H),"#000000")
    for c in (renderer.header,renderer.dock,renderer.workspace):
        x,y,_,_=c.pos;full.paste(c.raster(),(x,y-WITNESS_H))
    rgb=np.asarray(full,dtype=np.uint8)
    dx,dy=(int(v) for v in rng.integers(-7,8,size=2))
    targets=tuple(TargetBox(b.name,(b.xyxy[0]+dx,b.xyxy[1]+dy,b.xyxy[2]+dx,b.xyxy[3]+dy)) for b in oracle.targets)
    shifted=SceneOracle(oracle.scene_id,oracle.app,oracle.state,oracle.page,oracle.layout_family,oracle.font_family,targets)
    rgb=_translated(rgb,dx,dy)
    # Source-independent global photometric perturbations; no native frame fit.
    gain=float(rng.uniform(.92,1.08));bias=rng.uniform(-8,8,size=(1,1,3))
    rgb=np.clip(rgb.astype(np.float32)*gain+bias,0,255).astype(np.uint8)
    # Small blur/noise only in a prescribed minority; never move coordinates.
    if rng.random()<.2:
        from PIL import ImageFilter
        rgb=np.asarray(Image.fromarray(rgb).filter(ImageFilter.GaussianBlur(float(rng.uniform(.15,.55)))),dtype=np.uint8)
    return np.ascontiguousarray(rgb),shifted,{"seed":spec.seed,"font_scale":font_scale,"dx":dx,"dy":dy,
                                                   "gain":gain,"bias":[float(x) for x in bias.flatten()]}


def corpus(split: str,count: int):
    images=[];labels=[];metadata=[]
    from dataclasses import asdict
    for spec in synthetic_specs(split,count):
        rgb,oracle,nuisance=render_synthetic(spec)
        images.append(rgb);labels.append(oracle_arrays(oracle));metadata.append({"spec":asdict(spec),"nuisance":nuisance})
    result={"rgb":np.stack(images)}
    for key in labels[0]:result[key]=np.stack([a[key] for a in labels])
    return result,metadata
