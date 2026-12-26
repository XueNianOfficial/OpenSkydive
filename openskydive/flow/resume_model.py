"""Event-driven GRU with optional explicit resumption of suspended slow states.

The event grammar, reset on each new binding and LIFO order are priors.
Only latent vectors are stacked. The fast GRU runs continuously in both arms.
"""

import numpy as np
import torch
from torch.nn import functional as F

from . import multirate as mr

IDLE, BIND, INTERRUPT, REVISE, RESUME = range(5)


def _kind(bits):
    if len(bits) != 4 or any(v not in (0, 1) for v in bits) or sum(bits) > 1:
        raise ValueError("expected at most one binary event per frame")
    return bits.index(1) + 1 if 1 in bits else IDLE


def _transition(kind, current, fresh, parents):
    """The online stack holds tensors. Training uses references into a tensor bank."""
    if kind == BIND:
        if parents is not None:
            parents.clear()
        return fresh
    if kind == INTERRUPT:
        if parents is not None and current is not None:
            parents.append(current)
        return fresh
    if kind == REVISE:
        return fresh
    if kind == RESUME and parents:
        return parents.pop()
    # Idle, an unmatched resume, or a resume with the stack disabled.
    return current


class ResumePolicy(mr.Policy):
    """Keep exactly the modules, initialization and parameter shapes of mr.Policy."""

    def __init__(self, stack: bool):
        super().__init__()
        if type(stack) is not bool:
            raise TypeError("stack must be a bool")
        self.stack = stack

    def forward(self, visible, slow_input, index):
        # Each bind, interrupt or revision is encoded by one independent GRU
        # step from zero. Batch those steps without connecting their histories.
        bits = slow_input[:, :, 4:]
        binding = bits[:, :, :3].any(-1)
        zero = slow_input.new_zeros((1, self.slow.hidden_size))
        bank = zero
        if binding.any():
            fresh, _ = self.slow(slow_input[binding].unsqueeze(1))
            bank = torch.cat((zero, fresh[:, 0]), dim=0)

        # Walk each packed sequence in order. The counter follows the exact
        # row-major order of boolean indexing above. A saved reference never
        # points to a future binding. Padding cannot modify the active state.
        cursor = 0
        addresses = []
        for sequence in bits.tolist():
            parents = [] if self.stack else None
            current = None
            row = []
            for pulse in sequence:
                kind = _kind(pulse)
                if kind in (BIND, INTERRUPT, REVISE):
                    cursor += 1
                current = _transition(kind, current, cursor, parents)
                row.append(0 if current is None else current)
            addresses.append(row)
        refs = torch.tensor(addresses, device=index.device, dtype=torch.long)
        frame_refs = refs.gather(1, index)
        active = self.project(bank)[frame_refs]
        h, _ = self.fast(torch.cat((visible, active), dim=-1))
        return self.head(h)


class ResumeStream:
    """One causal stream. Create a new instance for a new independent episode."""

    def __init__(self, net):
        self.net = net
        self.parents = [] if net.stack else None
        self.slow = self.fast = self.active = None

    def step(self, obs):
        kind = _kind(obs[8:].tolist())
        fresh = None
        if kind in (BIND, INTERRUPT, REVISE):
            # No previous state is passed. The new binding replaces the
            # current state, without changing the suspended parent on revise.
            fresh, _ = self.net.slow(obs[4:].reshape(1, 1, 8))
        updated = _transition(kind, self.slow, fresh, self.parents)
        if self.active is None or updated is not self.slow:
            self.slow = updated
            latent = (
                updated
                if updated is not None
                else obs.new_zeros((1, 1, self.net.slow.hidden_size))
            )
            self.active = self.net.project(latent)
        inputs = torch.cat((obs[:4].view(1, 1, 4), self.active), dim=-1)
        h, self.fast = self.net.fast(inputs, self.fast)
        return self.net.head(h).view(5)


def fit(seed, x, y, stack: bool):
    """Same optimizer, frame loss, initialization and minibatch order as mr.fit."""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    net = ResumePolicy(stack)
    optimizer = torch.optim.Adam(net.parameters(), lr=0.009)
    visible = torch.from_numpy(x[:, :, :4])
    target = torch.from_numpy(y)
    inputs, index = mr.schedule(x, "events")
    rng = np.random.default_rng(seed + 100)
    for _ in range(mr.UPDATES):
        b = rng.integers(len(x), size=mr.BATCH)
        logits = net(visible[b], inputs[b], index[b])
        loss = F.cross_entropy(logits.transpose(1, 2), target[b])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
        optimizer.step()
    return net.eval()
