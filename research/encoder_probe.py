"""Standalone local benchmark. Run python -m research.encoder_probe."""

import json
import statistics
from pathlib import Path
from time import perf_counter

import torch

from openskydive.encode import Encoder
from openskydive.pixels.agent import load_models
from openskydive.routes.features import PHRASES, PREFIX


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    encoder = Encoder()
    head = load_models()[1].input_head
    tok = encoder.proc.tokenizer
    commands = [s for row in PHRASES[6:] for s in row[3:]]

    def prepare(s):
        prompt = tok.apply_chat_template(
            [{"role": "user", "content": PREFIX + s}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        return tok([prompt], padding=True, return_tensors="pt")

    def forward(ids, mask=None):
        return encoder.model.language_model(
            input_ids=ids, attention_mask=mask, use_cache=False
        ).last_hidden_state

    lengths = [prepare(s).input_ids.size(1) for s in commands]
    print("Token lengths", lengths, flush=True)
    reference = [encoder.text([s], prefix=PREFIX)[0].cpu() for s in commands]
    rows = []
    for s in commands * 4:
        start = perf_counter()
        b = prepare(s).to("cuda")
        torch.cuda.synchronize()
        t1 = perf_counter()
        h = forward(b.input_ids, b.attention_mask)
        torch.cuda.synchronize()
        t2 = perf_counter()
        idx = (b.attention_mask * torch.arange(h.size(1), device="cuda")).amax(1)
        vec = h[torch.arange(h.size(0), device="cuda"), idx].float()[0].cpu()
        t3 = perf_counter()
        head(vec).softmax(-1).argmax().item()
        end = perf_counter()
        rows.append(
            [1000 * (b - a) for a, b in zip((start, t1, t2, t3), (t1, t2, t3, end))]
        )
    result = {
        "device": torch.cuda.get_device_name(),
        "tokens": lengths,
        "stage_medians_ms": dict(
            zip(
                ["prepare_upload", "forward", "readback", "head"],
                map(statistics.median, zip(*rows)),
            )
        ),
    }
    path = Path(__file__).with_name("encoder_results.json")
    print(result, flush=True)
    path.write_text(json.dumps(result, indent=2))
    # Right-fill only after the final valid token of a causal model. Never
    # reuse a previous embedding. Compare every output with the original call.
    buf = torch.zeros(1, max(lengths), device="cuda", dtype=torch.long)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            forward(buf)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    start = perf_counter()
    with torch.cuda.graph(graph, stream=stream):
        captured = forward(buf)
    graph.replay()
    torch.cuda.synchronize()
    result["capture_first_replay_ms"] = 1000 * (perf_counter() - start)
    timings = {name: [] for name in ("original", "fixed", "graph")}
    similarity = []
    exact = same = correct = 0
    for i in range(24):
        j = i % len(commands)
        names = list(timings)
        for name in names[i % 3 :] + names[: i % 3]:
            start = perf_counter()
            if name == "original":
                vec = encoder.text([commands[j]], prefix=PREFIX)[0].cpu()
            else:
                ids = prepare(commands[j]).input_ids
                buf.zero_()
                buf[:, : ids.size(1)].copy_(ids)
                if name == "graph":
                    graph.replay()
                    h = captured
                else:
                    h = forward(buf)
                vec = h[0, ids.size(1) - 1].float().cpu()
            timings[name].append(1000 * (perf_counter() - start))
            if name == "graph":
                y = int(head(vec).argmax())
                same += y == int(head(reference[j]).argmax())
                correct += y == j % 2 + 3
                exact += int(torch.equal(vec, reference[j]))
                similarity.append(
                    float(torch.cosine_similarity(vec, reference[j], dim=0))
                )
    result.update(
        samples_per_mode=24,
        same_class=same,
        correct=correct,
        exact_embeddings=exact,
        min_cosine=min(similarity),
    )
    for name, values in timings.items():
        result[name] = {
            "median_ms": statistics.median(values),
            "p95_ms": sorted(values)[-2],
        }
    print(result)
    path.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
