"""Learned macro-actions from frozen visual tokens and the causal action history."""

import torch
import torch.nn.functional as F
from torch import nn

from . import ACTIONS, OUT


class Controller(nn.Module):
    def __init__(self, bank, width=96):
        super().__init__()
        self.register_buffer("bank", F.normalize(bank.float(), dim=-1))
        # Bandwidth per region, fitted exclusively to the training images.
        sim = torch.einsum("brd,crd->rbc", self.bank, self.bank)
        self.register_buffer("scale", (1 - sim).mean((1, 2)).clamp_min(1e-4))
        self.input = nn.Sequential(
            nn.Linear(bank.size(0) * bank.size(1), width),
            nn.LayerNorm(width),
            nn.GELU(),
        )
        self.last = nn.Embedding(len(ACTIONS) + 1, width, padding_idx=len(ACTIONS))
        self.gru = nn.GRU(width * 2, width, batch_first=True)
        self.block = nn.TransformerEncoderLayer(
            width,
            4,
            2 * width,
            dropout=0.08,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.read = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, len(ACTIONS)))

    def project(self, frames):
        sim = torch.einsum(
            "...rd,nrd->...rn", F.normalize(frames.float(), dim=-1), self.bank
        )
        return ((sim - 1) / self.scale[:, None] * 3).exp().flatten(-2)

    def forward(self, features, previous):
        z = self.input(features)
        h, _ = self.gru(torch.cat([z, self.last(previous)], dim=-1))
        return self.attend(h + z)

    def step(self, feature, previous, state=None):
        z = self.input(feature)
        activations, hidden = self.gru(
            torch.cat([z, self.last(previous)], dim=-1),
            None if state is None else state[0],
        )
        history = z + activations
        if state is not None:
            history = torch.cat([state[1], history], 1)[:, -48:]
        return self.attend(history)[:, -1], (hidden, history)

    def attend(self, x):
        length = x.shape[1]
        future = torch.ones((length, length), dtype=torch.bool, device=x.device).triu(1)
        for _ in range(2):
            x = self.block(x, src_mask=future)
        return self.read(x)

    @classmethod
    def load(cls, device="cuda"):
        state = torch.load(OUT / "controller.pt", map_location="cpu", weights_only=True)
        model = cls(state["bank"])
        model.load_state_dict(state)
        return model.to(device).eval()


def train(episodes, steps=280):
    from torch.nn.utils.rnn import pad_sequence

    torch.manual_seed(28)
    model = Controller(torch.cat([x for _, x, _ in episodes])).cuda()
    actions = pad_sequence(
        [a for _, _, a in episodes], batch_first=True, padding_value=-100
    ).cuda()
    last = F.pad(actions[:, :-1], (1, 0), value=len(ACTIONS))
    last[last < 0] = len(ACTIONS)
    frames = pad_sequence([x for _, x, _ in episodes], batch_first=True).cuda()
    base = model.project(frames)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0025)
    for i in range(steps):
        opt.zero_grad(set_to_none=True)
        z = F.dropout(base, p=0.09) + 0.008 * torch.randn_like(base)
        pred = model(z, last)
        loss = F.cross_entropy(pred.transpose(1, 2), actions)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    model.eval()
    with torch.no_grad():
        guess = model(base, last).argmax(-1)
        print("fit", int((guess == actions).sum()), int((actions >= 0).sum()))
    return model


def main():
    torch.set_num_threads(2)
    episodes = torch.load(OUT / "features.pt", weights_only=True)
    held = [e for e in episodes if e[0].endswith("-60712")]
    temp = train([e for e in episodes if not e[0].endswith("-60712")])
    with torch.no_grad():
        for name, x, a in held:
            true = a.tolist()
            pred = (
                temp(
                    temp.project(x.cuda()[None]),
                    torch.tensor([[len(ACTIONS)] + true[:-1]], device="cuda"),
                )[0]
                .argmax(-1)
                .tolist()
            )
            print(
                name,
                [
                    (i, ACTIONS[u], ACTIONS[v])
                    for i, (u, v) in enumerate(zip(true, pred))
                    if u != v
                ],
            )
    model = train(episodes)
    torch.save(model.state_dict(), OUT / "controller.pt")


if __name__ == "__main__":
    main()
