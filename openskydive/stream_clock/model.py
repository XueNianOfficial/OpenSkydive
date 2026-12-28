"""V2 learned clocks for pixel and incremental Unicode streams.

No simulator, hand-written action threshold or privileged labels in this module.
The input API and unchanged RGB and lexical blocks come from V1.
"""
from dataclasses import dataclass

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from openskydive.stream_policy.model import (
    Policy as V1Policy, State, WORD, WIDTH, encode_text,
)

VARIANTS = ("integral", "no_integral", "no_clock", "no_aux", "no_digits",
            "attention", "attention_integral")
TIME = 8
SCALE_MS = 128.0


@dataclass
class StreamState(State):
    request: Tensor
    clock: Tensor


def scan(log_keep, add, initial):
    """Batched affine recurrence, exactly causal including across input chunks."""
    n = log_keep.shape[1]
    if n == 1:
        return initial[:, None] * log_keep.exp() + add
    prefix = log_keep.cumsum(1)
    weight = (prefix.unsqueeze(2) - prefix.unsqueeze(1)).clamp_max(0).exp()
    causal = torch.ones(n, n, dtype=torch.bool, device=log_keep.device).tril()
    return ((weight * causal[None, :, :, None]) * add.unsqueeze(1)).sum(2) + (
        prefix.exp() * initial[:, None])


def decimal_features(ids):
    """Generic base-ten positional input, applied to every Arabic numeral.

    No word lists or units are consulted. Up to four place positions per digit
    are represented. All numbers contribute, so distractor numbers are a limit.
    """
    digits = ids - (ord("0") + 1)
    active = (digits >= 0) & (digits <= 9)
    run = active
    place = torch.ones_like(digits, dtype=torch.float32)
    for distance in (1, 2, 3):
        run = run & F.pad(active[..., distance:], (0, distance), value=False)
        place = place * (1. + 9. * run.float())
    amounts = torch.where(active, digits.float() * place, 0.)
    return torch.stack((amounts.sum(-1) / SCALE_MS, active.float().sum(-1) / 4.), -1)


class RequestMemory(nn.Module):
    """Numeric event memory. Updates use learned content and retention gates."""
    def __init__(self):
        super().__init__()
        self.update = nn.Sequential(nn.Linear(WORD + 2, 32), nn.SiLU(), nn.Linear(32, 2 * TIME))
        self.literal = nn.Linear(2, TIME, bias=False)
        self.read = nn.Linear(TIME, 1)

    def forward(self, ids, command, updated, initial, *, digits):
        number = decimal_features(ids)
        if not digits:
            number = torch.zeros_like(number)
        content, gate = self.update(torch.cat((command, number), -1)).float().chunk(2, -1)
        log_keep = F.logsigmoid(gate) * updated[..., None]
        candidate = content + self.literal(number).float()
        state = scan(log_keep, -log_keep.expm1() * candidate, initial)
        return state, self.read(state).float().squeeze(-1)


class ActionClock(nn.Module):
    """Eight learned leaky integrals, reset by embeddings of prior emitted actions.

    Every action has the same parameterization. There is no comparison against
    a button code. The previous response controls retention before adding dt.
    """
    def __init__(self):
        super().__init__()
        self.rate = nn.Parameter(torch.zeros(TIME))
        self.bias = nn.Parameter(torch.linspace(0., 5., TIME))
        self.gate = nn.Sequential(nn.Linear(16, 32), nn.SiLU(), nn.Linear(32, TIME))

    def forward(self, feedback, delta, initial, *, integrate):
        log_keep = F.logsigmoid(self.gate(feedback).float() + self.bias)
        increment = self.rate.exp() * (delta[..., None] / SCALE_MS)
        if not integrate:
            # Same parameters and dt, but no clock carry. Frame memory is untouched.
            return log_keep.exp() * increment
        return scan(log_keep, increment, initial)


class Policy(V1Policy):
    """Two temporal backbones and matched clock ablations under one online API."""
    def __init__(self, variant="integral"):
        if variant not in VARIANTS:
            raise ValueError(variant)
        super().__init__("transformer" if variant.startswith("attention") else "hybrid")
        self.variant = variant
        self.request_memory = RequestMemory()
        self.timer = ActionClock()
        self.frame = nn.Sequential(nn.Linear(WIDTH + WORD + 16 + 2 + 2*TIME, WIDTH),
                                   nn.LayerNorm(WIDTH))
        self.read_clock = nn.Linear(TIME, 1)
        self.read_frame = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 1))
        self.norm = nn.LayerNorm(WIDTH)
        self.action = nn.Sequential(nn.Linear(WIDTH + 2*TIME + 3, 64), nn.SiLU(), nn.Linear(64, 5))

    def forward(self, rgb, text_ids, dt_ms, prev_action, state=None):
        if rgb.dtype != torch.uint8 or tuple(rgb.shape[2:]) != (64, 96, 3):
            raise ValueError("expect uint8 [batch,time,64,96,3]")
        b, t = rgb.shape[:2]
        if text_ids.shape[:2] != (b, t) or dt_ms.shape != (b, t) or prev_action.shape != (b, t):
            raise ValueError("stream dimensions disagree")
        if state is None:
            def zeros(n):
                return torch.zeros(b, n, device=rgb.device)
            state = StreamState(zeros(WORD), None, zeros(2), (), zeros(TIME), zeros(TIME))
        # Replacing at the source also removes measured dt from attention ages.
        delta = torch.full_like(dt_ms, 32).float() if self.variant == "no_clock" else dt_ms.float()
        command, updated = self.language(text_ids, state.command)
        request, desired = self.request_memory(text_ids, command, updated, state.request,
                                               digits=self.variant != "no_digits")
        feedback = self.feedback(prev_action.long())
        clock = self.timer(feedback, delta, state.clock,
                           integrate=self.variant not in ("no_integral", "attention"))
        stamp = torch.stack((delta, updated.float()), -1).cumsum(1) + state.stamp[:, None]
        image, scores = self.vision(rgb, command)
        x = self.frame(torch.cat((image, command, feedback, clock, request,
                                  (delta / 32.)[..., None], updated[..., None]), -1))
        fast = None
        if self.fast is not None:
            z, fast = self.fast(x.float(), state.fast)
            x = x + z
        memory = []
        for i, block in enumerate(self.blocks):
            x, cache = block(x, stamp, state.cache[i] if state.cache else None)
            memory.append(cache)
        elapsed = (self.read_frame(x).float() + self.read_clock(clock).float()).squeeze(-1)
        remaining = desired - elapsed
        # The signed continuous estimate is another input to a learned five-way
        # classifier. It never overrides, masks or remaps a chosen action.
        values = torch.stack((desired, elapsed, remaining * 16.), -1)
        features = torch.cat((self.norm(x), clock, request, values), -1)
        route = F.log_softmax(self.route(x).float(), dim=-1)
        points = F.log_softmax(scores[..., :-1], -1)
        target = torch.logsumexp(points + route[..., None], dim=-2)
        out = dict(action=self.action(features).float(), target=target, maps=scores,
                   held=self.held(x).float(), goal=self.goal(command).float(),
                   request_ms=desired * SCALE_MS, elapsed_ms=elapsed * SCALE_MS,
                   remaining_ms=remaining * SCALE_MS)
        return out, StreamState(command[:, -1], fast, stamp[:, -1], tuple(memory),
                                request[:, -1], clock[:, -1])


def load_policy(path, device="cpu"):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["schema"] != 2 or payload.get("architecture") != "stream_clock":
        raise ValueError("expected a stream_clock V2 checkpoint")
    policy = Policy(payload["variant"])
    policy.load_state_dict(payload["model"], strict=True)
    return policy.eval().to(device)
