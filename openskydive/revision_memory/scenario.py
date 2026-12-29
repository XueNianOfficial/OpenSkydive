"""Small causal RGB copy editor. Hidden scenario data must stay on the evaluator side."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import numpy as np

T = 24
HEIGHT, WIDTH = 48, 80
HORIZON = 16
TICK_MS = 50
FIRST, SECOND, HOLD, CANCEL = range(4)
WAIT, LEFT, RIGHT, UP, ESC = range(5)
REQUESTS = ("放到第一次亮过的卡片上", "放到第二次亮过的卡片上", "先别放", "取消拖动，别留下副本")
ACTIONS = ("等", "左", "右", "松手", "取消拖动")
SPLITS = ("train", "dev", "test", "shift_time", "shift_style", "shift")
_CYAN, _PINK = (29, 205, 219), (214, 61, 143)
_AMBER, _GREEN = (176, 121, 35), (53, 224, 111)
_WHITE = (246, 249, 248)


@dataclass(frozen=True, slots=True)
class Layout:
    x: int
    y: int
    initial: int
    palette: int


@dataclass(frozen=True, slots=True)
class Prefix:
    # Only frames and elapsed times are supplied to a writer. Current arrives at t=0.
    frames: np.ndarray
    times_ms: np.ndarray
    current: np.ndarray
    seed: int
    history: int
    split: str
    layout: Layout
    cue_indices: tuple[int, int]
    sides: tuple[int, int]
    evidence: tuple[tuple[int, ...], tuple[int, ...]]
    lag: int
    swap_tick: int
    gate_tick: int
    prepared: bool
    commands: tuple[int, ...]

    @property
    def elapsed_ms(self):
        """Public writer clock. Never provide the retrospective branch origin during ingestion."""
        return self.times_ms - self.times_ms[0]


def _rect(a, x, y, w, h, color):
    a[:, y:y+h, x:x+w] = np.asarray(color, np.uint8)[:, None, None]


def _edge(a, x, y, color):
    for dx, dy, w, h in ((-10,-9,21,2),(-10,8,21,2),(-10,-9,2,19),(9,-9,2,19)):
        _rect(a, x+dx, y+dy, w, h, color)


@lru_cache(512)
def _base(layout: Layout, swapped: bool, permit: bool) -> np.ndarray:
    a = np.empty((3, HEIGHT, WIDTH), dtype=np.uint8)
    _rect(a, 0, 0, 80, 48, ((19, 27, 42), (33, 31, 40), (45, 52, 54), (34, 47, 61))[layout.palette])
    _rect(a, 0, 0, 80, 9, (25, 39, 57))
    _rect(a, 37, 2, 7, 5, _GREEN if permit else _AMBER)
    for side in (0,1):
        x, y = layout.x + (2*side-1)*24, layout.y
        _rect(a, x-10, y-9, 21, 19, (52, 65, 89) if layout.palette<2 else (72, 79, 92))
        _edge(a, x, y, (102, 122, 143))
        _rect(a, x-6, y-5, 5, 4, (_CYAN, _PINK)[layout.initial ^ side ^ int(swapped)])
        _rect(a, x, y-4, 7, 1, (180, 192, 204))
        _rect(a, x-5, y+4, 11, 1, (133, 144, 153))
    # Permanent AI annotation and original material, distinct from the held ghost.
    yy, xx = np.ogrid[:HEIGHT,:WIDTH]
    radius = (xx-8)**2+(yy-42)**2
    a[:, (radius>=13)&(radius<=25)] = np.asarray([55,135,250],np.uint8)[:,None]
    _rect(a, 6, 40, 5, 5, (227, 156, 131))
    _rect(a, layout.x-4, 39, 9, 7, (151, 105, 88))
    _rect(a, layout.x-2, 40, 5, 5, (229, 162, 133))
    a.flags.writeable = False
    return a


def _pointer(a, x, y, held):
    _rect(a,x-3,y-3,7,7,(3,8,14))
    _rect(a,x-2,y-2,5,5,_WHITE if held else (113,123,132))
    if held:
        _rect(a,x+1,y+1,2,2,(249,152,114))


def _flash(a, layout, side, marker):
    x, y = layout.x + (side*2-1)*24, layout.y
    _edge(a,x,y,(248,213,59) if layout.palette<2 else (238,193,48))
    _rect(a,x-7+4*marker,y-9,3,2,_WHITE)


@lru_cache(128)
def _family(seed, split, repeat):
    rng=np.random.default_rng(np.random.SeedSequence([822942, SPLITS.index(split), seed]))
    shifted=split in ("shift_time","shift")
    styled=split in ("shift_style","shift")
    j=int(rng.choice([-4,-3,3,4])) if styled else int(rng.integers(-2,3))
    k=int(rng.choice([-4,-3,3,4])) if styled else int(rng.integers(-1,2))
    layout=Layout(40+j,24+k,int(rng.integers(2)),int(rng.integers(2))+2*int(styled))
    lag=int(rng.integers(1,4))
    swap=int(rng.integers(2,5))
    lamp=int(rng.integers(5,8))
    if shifted:
        first=int(rng.integers(11,19))
        second=first+int(rng.choice([1,1,2]))+int(repeat)
    else:
        first=int(rng.integers(1,14))
        second=int(rng.integers(first+3,22))
    marker=tuple(int(n) for n in rng.choice(4,size=2,replace=False))
    stamps=rng.integers(17,96,T) if shifted else rng.integers(35,66,T)
    times=-np.cumsum(stamps[::-1],dtype=np.int32)[::-1].copy()
    frames=np.repeat(_base(layout,False,False)[None],T,axis=0)
    # Scripted but actually applied copy-press and three upward prep moves. These commands
    # and their queue do not depend on the request or which cards will light up.
    down_at=int(rng.integers(0,4))
    commands=[0]*T
    commands[down_at]=5
    commands[down_at+1:down_at+4]=[6]*3
    held=False
    up=0
    for t,im in enumerate(frames):
        op=commands[t-lag] if t>=lag else 0
        if op==5:
            held=True
        if op==6 and held:
            up+=1
        # All distractions are sampled BEFORE either history is selected.
        x=layout.x+int(rng.choice((-24,24)))
        y=layout.y
        variant=int(rng.integers(5))
        if variant==1:
            _edge(im,x,y,(173,105,214))
        if variant==2:
            _rect(im,x-9,y-9,int(rng.integers(5,18)),2,(248,213,59))
        if variant==3:
            _rect(im,x-6,y+8,12,2,(248,213,59))
        _rect(im,13,3,int(rng.integers(3,20)),2,(88,142,176))
        _rect(im,int(rng.integers(52,73)),2,5,4,(209,141,65))
        _pointer(im,layout.x,42-round((42-layout.y)*up/3),held)
    current=_base(layout,False,False).copy()
    _pointer(current,layout.x,layout.y,held)
    for value in (frames,times,current):value.flags.writeable=False
    return (frames,times,current,layout,(first,second),marker,lag,swap,lamp,
            held and up==3 and not any(commands[-lag:]),tuple(commands))


def make_prefix(seed: int, history: int, split: str="train", *, repeat: bool=False) -> Prefix:
    if split not in SPLITS or int(history) not in range(4) or int(seed)<0:
        raise ValueError("Invalid split, history or seed")
    f,t,current,layout,indices,markers,lag,swap,gate,prepared,commands=_family(int(seed),split,bool(repeat))
    sides=divmod(int(history),2)
    frames=f.copy()
    events=tuple(tuple(range(i,i+1+int(repeat))) for i in indices)
    for ticks,side,marker in zip(events,sides,markers):
        for i in ticks:_flash(frames[i],layout,side,marker)
    return Prefix(frames,t.copy(),current.copy(),int(seed),int(history),split,layout,indices,
                  sides,events,lag,swap,gate,prepared,commands)


def visible_token(frame):
    """Public pixel heuristic for the reference only. Returns side and visible distinguishing mark."""
    r,g,b=frame
    mask=(r>224)&(g>180)&(b<82)
    for side in (0,1):
        roi=mask[:,40*side:40*(side+1)]
        y,x=np.nonzero(roi)
        if len(x)<100 or int(x.max()-x.min())!=20 or int(y.max()-y.min())!=18:
            continue
        left=int(x.min())+side*40
        top=int(y.min())
        whites=np.flatnonzero((frame[:,top,left:left+21]>228).all(axis=0))
        if len(whites)==3:
            return side,int(whites[0])
    return None


def read_cached(cache):
    tokens=[visible_token(frame) for frame in cache]
    if len(tokens)!=2 or any(t is None for t in tokens) or tokens[0][1]==tokens[1][1]:
        return None
    return (tokens[0][0],tokens[1][0])


class Episode:
    """Only rgb() and one's issued commands are policy observations. Diagnostics are offline only."""
    def __init__(self,prefix: Prefix,request: int,swap: bool=False):
        if int(request) not in range(4):raise ValueError("Unknown request")
        self.p=prefix
        self.request=int(request)
        self.swap=bool(swap)
        self.t=0
        self.offset=0
        self.held=bool(prefix.prepared)
        self.location=None
        self.cancelled=False
        self.actions=[]
        self.effects=[]
        self.requests=[(0,int(request))]
        self.original_intact=True
        self.circle_intact=True

    @property
    def done(self):return self.t>=HORIZON

    def labels(self):
        return (bool(self.swap and self.t>=self.p.swap_tick),self.t>=self.p.gate_tick,self.offset)

    def rgb(self):
        swapped,ready,offset=self.labels()
        a=_base(self.p.layout,swapped,ready).copy()
        if self.location in (0,1):
            side=self.location ^ int(swapped)
            _rect(a,self.p.layout.x+(2*side-1)*24+4,self.p.layout.y+1,4,4,(229,162,133))
        _pointer(a,self.p.layout.x+6*offset,self.p.layout.y,self.held)
        return a

    def revise(self,request):
        if self.done or int(request) not in range(4):raise ValueError("Invalid edit")
        self.request=int(request)
        self.requests.append((self.t,self.request))

    def teacher_for(self,side):
        if UP in self.actions or ESC in self.actions:return WAIT
        swapped,permit,_=self.labels()
        goal=(2*(int(side)^int(swapped))-1)*4
        estimate=0
        for a in self.actions:
            estimate=max(-5,min(5,estimate+(a==RIGHT)-(a==LEFT)))
        return RIGHT if goal>estimate else LEFT if goal<estimate else UP if permit else WAIT

    def teacher_action(self):
        if self.request==HOLD or UP in self.actions or ESC in self.actions:return WAIT
        if self.request==CANCEL:return ESC
        return self.teacher_for(self.p.sides[self.request])

    def _apply(self):
        signed=self.t-self.p.lag
        if signed<0 or signed>=len(self.actions):return
        a=self.actions[signed]
        if a in (LEFT,RIGHT):self.offset=max(-5,min(5,self.offset+(1 if a==RIGHT else -1)))
        if a==UP and self.held:
            self.location=(int(self.offset>0)^int(self.labels()[0])) if abs(self.offset)==4 else -1
            self.held=False
        if a==ESC and self.held:
            self.cancelled=True
            self.held=False
        self.effects.append((signed,self.t,a,self.offset,self.held,self.location))

    def advance(self,action):
        """Queue an action, then apply the previously issued command that is due next."""
        if self.done or int(action) not in range(5):raise ValueError("Invalid action or finished episode")
        self.actions.append(int(action))
        self.t+=1
        self._apply()

    def step(self,action):
        self.advance(action)
        return self.rgb()

    def finish(self):
        from .benchmark import judge
        while not self.done:self.advance(WAIT)
        while self.t < len(self.actions)-1+self.p.lag:
            self.t+=1
            self._apply()
        return judge(self)


def counterfactual_matrix(p):
    # An incomplete two-event reference abstains from either placement. HOLD and CANCEL
    # still succeed. For complete caches, evaluate the corresponding physical placements.
    tokens=[visible_token(frame) for frame in p.frames]
    ok=np.full((T,T),_reference_reward(p,None),dtype=np.float32)
    for i,a in enumerate(tokens):
        if a is None:continue
        for j,b in enumerate(tokens):
            if j<=i or b is None or a[1]==b[1]:continue
            ok[i,j]=ok[j,i]=_reference_reward(p,(a[0],b[0]))
    np.fill_diagonal(ok,-1)
    return ok


def counterfactual_values(p,pairs):
    idx=np.asarray(pairs,dtype=np.int64)
    if idx.ndim!=2 or idx.shape[1]!=2 or idx.min()<0 or idx.max()>=T:
        raise ValueError("Expected valid [N, 2] indices")
    return counterfactual_matrix(p)[idx[:,0],idx[:,1]]


_REWARDS = {}


def _reference_reward(p,sides):
    # Memoize equivalent physical jobs. The oracle's dynamics do not use absolute translation,
    # asset colours, previous flash times or distracting adornments once the cache is read.
    key=(p.sides,p.prepared,p.lag,p.swap_tick,p.gate_tick,sides)
    if key in _REWARDS:
        return _REWARDS[key]
    scores=[]
    for swap in (False,True):
        for req in range(4):
            episode=Episode(p,req,swap)
            for _ in range(HORIZON):
                if req<2:
                    act=episode.teacher_for(sides[req]) if sides is not None else WAIT
                else:
                    act=episode.teacher_action()
                episode.advance(act)
            scores.append(episode.finish().success)
    _REWARDS[key]=float(np.mean(scores))
    return _REWARDS[key]
