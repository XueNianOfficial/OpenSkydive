"""Two readouts from one causal snapshot. No OS actions."""
import torch
from torch import nn
from torch.nn import functional as F

POINT, WAIT, CANCEL = range(3)


class DualPolicy(nn.Module):
    def __init__(self, vision_dim=2560, text_dim=2560, width=512):
        super().__init__()
        self.width = width
        self.text_dim = text_dim
        self.visual = nn.Sequential(nn.LayerNorm(vision_dim), nn.Linear(vision_dim, width),
                                    nn.LayerNorm(width), nn.GELU())
        self.language = nn.Sequential(nn.LayerNorm(text_dim), nn.Linear(text_dim, width),
                                      nn.LayerNorm(width), nn.GELU())
        self.feedback = nn.Embedding(5, width)
        self.memory = nn.GRUCell(width * 2, width)
        self.read = nn.LayerNorm(width)
        self.intent = nn.Linear(width, 6)
        self.operation = nn.Linear(width, 3)
        self.query = nn.Linear(width, 64)
        self.key = nn.Linear(width, 64)

    def initial(self, n):
        return self.intent.weight.new_zeros((n, self.width))

    def observe(self, frames, words, event, previous, pointer):
        # Each quadrant is a candidate target. No oracle locations or colors.
        grid = frames.float().permute(0, 3, 1, 2)
        quadrants = F.adaptive_avg_pool2d(grid, (2, 2)).flatten(2).transpose(1, 2)
        slots = self.visual(quadrants)
        language = self.language(words.float())
        current = torch.where(event[:, None], language, previous)
        feedback = self.feedback(pointer)
        return slots, current, feedback, event, previous

    def fast(self, obs):
        slots, current, feedback, _, _ = obs
        x = self.read(current + 0.03 * feedback)
        query = F.normalize(self.query(x), dim=-1)
        keys = F.normalize(self.key(slots), dim=-1)
        return self.operation(x), 12 * (keys * query[:, None]).sum(-1)

    def slow(self, obs):
        slots, current, feedback, event, previous = obs
        context = slots.mean(1) + 0.1 * feedback
        update = self.memory(torch.cat([current, context], -1), previous)
        # On correction retain progress via GRU, otherwise use a small residual
        # so the instruction survives repeated frames without a text event.
        alpha = torch.where(event[:, None], 0.3, 0.08)
        state = current.lerp(update, alpha)
        return state, self.intent(self.read(state))

    def forward(self, *inputs):
        obs = self.observe(*inputs)
        action, xy = self.fast(obs)
        state, intent = self.slow(obs)
        return action, xy, state, intent
