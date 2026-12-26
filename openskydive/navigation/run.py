"""One pass of the four frozen language routes. No answer or executor reaches Qwen."""

import argparse
from time import perf_counter as now

import torch

from ..atlas.semantic import Qwen
from ..paired import ROOT
from ..paired.evidence import digest, load, require, write
from ..paired.hardware import Board, DeviceSpans
from ..paired.run import prepare
from . import (
    ARMS,
    DOCS,
    FIXTURES,
    PROTOCOL,
    SCOPE,
    SEED,
    SUITE,
    WARM,
    check_code,
    check_manifest,
    inputs,
    plan,
)
from .routes import request, route


def ms(seconds):
    # Use DeviceSpans' units and resolution for cross-checking host order.
    return round(seconds * 1000, 3)


class Transport:
    def __init__(self, model):
        self.model = model
        self.tok = model.tok
        self.trace = None
        self.logits = []
        self.input = None

    def before(self, module, args, kwargs):
        if self.input is None:
            self.input = kwargs["input_ids"].detach()

    def head(self, module, args, output):
        self.logits.append(output.detach()[0, -1])

    def generate_stream_json(self, prompt, limit, stop, cancelled):
        if self.trace is not None or stop is not None:
            raise AssertionError("buffered generation required")
        marks = []
        self.trace = {
            "prompt": prompt,
            "limit": limit,
            "start": ms(now() - self.start),
            "checks": marks,
        }

        def check():
            # _decode checks once before tokenization, then once immediately
            # after every host argmax including EOS. No prefix callback.
            marks.append(ms(now() - self.start))
            return cancelled()

        try:
            raw, n = self.model.generate_stream_json(prompt, limit, None, check)
            self.trace.update(raw=raw, tokens=n)
            return raw, n
        except Exception as exc:
            self.trace["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            self.trace["end"] = ms(now() - self.start)


def trial(model, board, item, source):
    t = Transport(model)
    clock = DeviceSpans(model._lm, model._head)
    torch.cuda.reset_peak_memory_stats()
    try:
        with (
            model._lm.register_forward_pre_hook(t.before, with_kwargs=True),
            model._head.register_forward_hook(t.head),
        ):
            t.start = now()
            result = route(item["arm"], t, source)
            end = now()
    finally:
        clock.close()
    peak = round(torch.cuda.max_memory_allocated() / 2**20, 3)
    cuda = clock.take(t.start)
    if t.trace is None:
        require(
            not cuda and not t.logits and t.input is None, "forward on source rejection"
        )
    else:
        # Read retained tensors only after the measured interval ends. Neither
        # token strings nor reference IDs are fed back to the live generation.
        t.trace.update(
            cuda=cuda,
            input_ids=t.input[0].tolist() if t.input is not None else [],
            ids=[int(v.argmax()) for v in t.logits],
        )
    return {
        **item,
        "request": request(source),
        "decode": t.trace,
        "result": result,
        "wall_ms": ms(end - t.start),
        "peak_alloc_mib": peak,
        "board": board.during(t.start, end),
    }


def warmups():
    return [{"run": "warm-" + arm, "arm": arm} for arm in ARMS]


def collect(name):
    check_code()
    order = plan()
    prompts = inputs()
    folder = prepare(name, SUITE, order, scope=SCOPE, order_seed=SEED)
    check_manifest(load(folder / "manifest.json"))
    with Board() as board:
        start = now()
        model = Qwen()
        torch.cuda.synchronize()
        load_ms = ms(now() - start)
        require(
            not model.net.training
            and not any(p.requires_grad for p in model.net.parameters())
            and next(model._head.parameters()).dtype == torch.bfloat16
            and model.net.config.text_config._attn_implementation == "sdpa"
            and model._eos_ids == {248044, 248046},
            "unexpected inference configuration",
        )
        write(
            folder / "startup.json",
            {
                "protocol": PROTOCOL,
                "docs": DOCS,
                "inputs": dict(FIXTURES.values()),
                "collector": {
                    p.name: digest(p)
                    for p in (ROOT / "openskydive" / "navigation").glob("*.py")
                    if p.name in ("__init__.py", "routes.py", "run.py")
                },
                "load_ms": load_ms,
                "dtype": "bfloat16",
                "attention": "sdpa",
                "eos": sorted(model._eos_ids),
                "greedy": True,
                "prefix_callback": False,
            },
        )
        n = 0
        for item in warmups() + order:
            board.check()
            source = prompts[item["cohort"], item["id"]] if "id" in item else WARM
            try:
                row = trial(model, board, item, source)
            except Exception as exc:
                write(
                    folder / (item["run"] + ".error.json"),
                    {**item, "error": f"{type(exc).__name__}: {exc}"},
                )
                raise
            write(folder / (item["run"] + ".json"), row)
            if row["decode"] is not None:
                require(
                    "error" not in row["decode"],
                    "model exception; partial data preserved",
                )
                n += 1
            if "id" not in item or int(item["run"][1:]) % 32 == 0:
                print(item["run"], n, "decodes including warmups", flush=True)
        write(
            folder / "finish.json",
            {"trials": len(order), "warmups": len(ARMS), "calls": n},
        )
    print(folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("id")
    collect(parser.parse_args().id)
