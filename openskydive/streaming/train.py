"""Fit intermediate readouts on frozen Qwen features. Test split is never used."""

import json

import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F

from ..encode import Encoder
from .data import OUT, encode, samples, suffix
from .heads import DEPTHS, Probe, readout


@torch.no_grad()
def extract(encoder, split):
    lm = encoder.model.language_model
    tok = encoder.proc.tokenizer
    tail = suffix(tok)
    rows = sorted(
        [(encode(tok, s), label) for _, s, label in samples(split)],
        key=lambda r: len(r[0]),
    )
    print(
        "split",
        split,
        len(rows),
        len(rows[0][0]),
        len(rows[-1][0]),
        "tail",
        tail,
        flush=True,
    )
    out = []
    for i in range(0, len(rows), 16):
        batch = rows[i : i + 16]
        x = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(a) for a, _ in batch], batch_first=True
        ).cuda()
        last = torch.tensor([len(a) - 1 for a, _ in batch], device="cuda")
        states = lm(
            input_ids=x, use_cache=False, output_hidden_states=True
        ).hidden_states
        out.append(torch.stack([readout(states[k], last, tail) for k in DEPTHS]).cpu())
        del states
        if i % 160 == 0:
            print(i, flush=True)
    return torch.cat(out, 1), torch.tensor([label for _, label in rows])


def main():
    torch.set_num_threads(2)
    torch.manual_seed(5301)
    OUT.mkdir(exist_ok=True, parents=True)
    path = OUT / "features.safetensors"
    if not path.exists():
        encoder = Encoder()
        train, y = extract(encoder, 0)
        val, z = extract(encoder, 1)
        save_file({"x": train, "y": y, "val": val, "z": z}, path)
    data = load_file(path)
    models = nn.ModuleDict()
    report = {}
    for i, depth in enumerate(DEPTHS):
        x, y, val, z = data["x"][i], data["y"], data["val"][i], data["z"]
        head = Probe()
        features = head.norm(x)
        head.mean.copy_(features.mean(0))
        head.scale.copy_(features.std(0).clamp_min(1e-5))
        opt = torch.optim.AdamW(head.parameters(), lr=0.00025)
        for _ in range(120):
            loss = F.cross_entropy(head(x), y, label_smoothing=0.015)
            opt.zero_grad()
            loss.backward()
            opt.step()
        models[str(depth)] = head
        with torch.no_grad():
            p = head(val).softmax(-1)
            confidence, labels = p.max(-1)
            stats = []
            for min_conf in (0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999):
                accept = confidence >= min_conf
                stats.append(
                    [min_conf, int(accept.sum()), int((accept & (labels != z)).sum())]
                )
            # Demand zero validation errors for an early exit. Otherwise fall through.
            threshold = next(
                (t for t, n, bad in stats if t >= 0.95 and n >= 5 and bad == 0), 1.1
            )
            report[depth] = {
                "train": len(y),
                "val": len(z),
                "correct": int((labels == z).sum()),
                "threshold": threshold,
                "confidence_sweep": stats,
            }
            print(depth, report[depth], flush=True)
    save_file(models.state_dict(), OUT / "heads.safetensors")
    (OUT / "training.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
