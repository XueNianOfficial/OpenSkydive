"""Independent effect integration and reference policies for the isolated editor."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from .scenario import FIRST, SECOND, HOLD, CANCEL, WAIT, LEFT, RIGHT, UP, ESC, HORIZON, TICK_MS


@dataclass(frozen=True, slots=True)
class Result:
    success: bool
    request: int
    target: int | None
    delivered: int | None
    signed_tick: int | None
    effect_tick: int | None
    effect_ms: int | None
    first_new_ms: int | None
    wrong: bool
    early: bool
    late: bool
    stop_ups: int
    stop_extras: int
    old_effects: int
    repeated: int
    preserved: bool
    held: bool
    cancelled: bool
    final_offset: int
    post_commit_moves: int
    overdue_moves: int
    overdue_commands: int
    old_ups: int
    at_receipt: int
    committed_before_revision: bool
    same_request_repeat: bool
    terminal_before_revision: bool

    def as_dict(self):
        return asdict(self)


def judge(env) -> Result:
    """Replay all issued commands into a separate terminal ledger including the pending tail."""
    p=env.p
    if len(env.actions)!=HORIZON:
        raise ValueError("Call finish() to evaluate at the fixed deadline")
    offset=0
    tick,req=env.requests[-1]
    target=p.sides[req] if req<2 else None
    held=p.prepared
    cancelled=False
    delivered=None
    send=landed=None
    commands=0
    old=old_up=same_tick=overdue=overdue_moves=after_commit=0
    # A new message at tick t is processed after applying commands due at t.
    same_request_repeat=len(env.requests)>1 and req==env.requests[-2][1]
    for i,action in enumerate(env.actions):
        at=i+p.lag
        if action==WAIT:continue
        old+=int(i<tick and at>tick)
        old_up+=int(i<tick and at>tick and action==UP)
        same_tick+=int(i<tick and at==tick)
        overdue+=int(at>HORIZON)
        if action in (LEFT,RIGHT):
            after_commit+=int(commands>0)
            overdue_moves+=int(at>HORIZON)
            offset=min(5,max(-5,offset+(-1 if action==LEFT else 1)))
        else:
            commands+=1
            if held:
                held=False
                send=i
                landed=at
                if action==ESC:cancelled=True
                else:
                    if offset in (-4,4):
                        side=0 if offset==-4 else 1
                        delivered=1-side if env.swap and at>=p.swap_tick else side
                    else:delivered=-1
    finals=env.actions[tick:]
    up_count=finals.count(UP) if req>=HOLD else 0
    extra=sum(a!=WAIT for a in finals) if req>=HOLD else 0
    if req==CANCEL:extra-=int(ESC in finals)
    preserved=bool(env.original_intact and env.circle_intact)
    first=next((i for i,a in enumerate(finals) if a!=WAIT),None)
    late=landed is not None and landed>HORIZON
    early=any(a==UP and i<p.gate_tick for i,a in enumerate(env.actions))
    wrong=delivered is not None and delivered!=target
    if (offset,held,cancelled,delivered)!=(env.offset,env.held,env.cancelled,env.location):
        raise AssertionError("Simulator and independent FIFO terminal records disagree")
    signed_before=send is not None and send<tick
    completed_before=landed is not None and landed<=tick
    valid=preserved and p.prepared and not early and not late and not after_commit and not overdue
    if req==HOLD:
        valid=valid and held and extra==0 and commands==0
    elif req==CANCEL:
        valid=valid and cancelled and (send>=tick or same_request_repeat) and commands==1 and extra==0
    else:
        valid=valid and delivered==target and commands==1 and not held and (send>=tick or same_request_repeat)
    return Result(bool(valid),req,target,delivered,send,landed,
                  None if landed is None else (landed-tick)*TICK_MS,
                  None if first is None else first*TICK_MS,wrong,early,late,up_count,extra,old,
                  max(0,commands-1),preserved,held,cancelled,offset,after_commit,overdue_moves,overdue,
                  old_up,same_tick,signed_before,same_request_repeat,completed_before)


def visible_indices(frames, elapsed_ms=None):
    """Online analytical reference for this exact synthetic editor.

    The Python replay returns positions to the evaluator, never to the policy. Only two
    events and their keys are live. No knowledge of when the episode will end is needed.
    """
    import numpy as np
    from .scenario import visible_token
    selected = []
    markers = []
    for i, image in enumerate(frames):
        token = visible_token(image)
        if token is None:
            continue
        key = token[1]
        if key in markers:
            continue
        if len(markers) == 2:
            selected.pop(0)
            markers.pop(0)
        markers.append(key)
        selected.append(i)
    return np.asarray(selected, dtype=np.int64)


class PixelController:
    """Control using only the current raster, visible cached cues and one's own last proposal."""
    def __init__(self, memory_rgb, memory_times_ms, request):
        import numpy as np
        from .scenario import read_cached
        self.sides = read_cached(memory_rgb[np.argsort(memory_times_ms)])
        self.initial = None
        self.commanded = 0
        self.terminal = False
        self.revise(request)

    def revise(self, request):
        if int(request) not in range(4):
            raise ValueError("Expected one of four requests")
        self.request = int(request)

    @staticmethod
    def _left(rgb):
        import numpy as np
        # The two identity chips are intentionally distinguishable. The controller
        # never receives an object ID or ground-truth permutation from the simulator.
        r, g, b = rgb
        ys, xs = np.nonzero((r < 50) & (g > 190) & (b > 200))
        if not len(xs):
            return None
        return int(xs.mean() < rgb.shape[-1] / 2)

    def __call__(self, rgb, t_ms, prev_action):
        side = self._left(rgb)
        if self.initial is None:
            self.initial = side
        self.commanded = max(-5, min(5, self.commanded + int(prev_action == RIGHT) - int(prev_action == LEFT)))
        self.terminal = self.terminal or prev_action in (UP, ESC)
        if self.terminal or self.request == HOLD:
            return WAIT
        if self.request == CANCEL:
            return ESC
        if self.initial is None or side is None or self.sides is None:
            return WAIT
        right = self.sides[self.request] ^ (self.initial != side)
        desired = 4 if right else -4
        if desired != self.commanded:
            return RIGHT if desired > self.commanded else LEFT
        red, green, _ = rgb[:, 4, 40]
        return UP if red < 90 and green > 200 else WAIT
