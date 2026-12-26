"""Measure exact greedy IDs, cancellation and repeated cache resets without actions."""

import argparse
import random
from time import perf_counter as now

import numpy as np
import torch

from ..atlas import NAMES
from ..atlas.actions import FastInterrupt
from ..atlas.semantic import SYSTEM, Qwen, parse
from ..paired.cases import HELD_OUT
from ..paired.evidence import load, require, run_path, write
from ..paired.hardware import Board, DeviceSpans
from ..paired.protocol import verify_prompt
from ..paired.run import prepare
from ..relay.evaluate import CASES, percentiles
from ..relay.runtime import ms
from ..relay.streams import instruction
from .graph import EXECUTIONS, GraphDecoder
from .header import HEADER_ARMS, HeaderDecoder

WARM = "打开搜索，再看邮件"
INTERRUPTIONS = (0, 1, 2, 3, 1, None)
PROMPT_SEED = 942018
ORDER_SEED = 88171
SMOKE = (
    "打开邮件",
    "先看日历，然后打开云盘",
    HELD_OUT[4].prompt,
    HELD_OUT[5].prompt,
    "打开邮件",
)


def prompts(suite):
    if suite == "smoke":
        return list(SMOKE)
    if suite != "full":
        raise ValueError("unknown language suite")
    requests = [
        instruction(t)[0]
        for case in [*CASES, *HELD_OUT]
        for t in (case.prompt, case.revision)
        if t and not FastInterrupt.is_hard_stop(t)
    ]
    rng = random.Random(PROMPT_SEED)
    for index in range(32):
        a, b, c, d = rng.sample(NAMES, 4)
        requests.append(
            (
                f"请先去{a}再去{b}，然后再回{a}",
                f"不要去{d}，打开{c}两次，再打开{a}",
                f"先打开{d}、{a}、{b}，不对，改成只打开{c}",
                f"我先看看{a}和{b}，接着回{a}，最后打开{d}和{c}",
            )[index % 4]
        )
    return list(dict.fromkeys(requests))


def order(suite, arms=EXECUTIONS):
    """Each input appears under all four conditions; balance within each quartet."""
    tasks = list(enumerate(prompts(suite)))
    if suite != "smoke":
        random.Random(ORDER_SEED).shuffle(tasks)
    trials = []
    for i, (index, text) in enumerate(tasks):
        for position in (0, 1, 3, 2):
            arm = arms[(i + position) % 4]
            trials.append(
                {"run": f"t{index:03d}-{arm}", "case": index, "text": text, "mode": arm}
            )
    return trials


def prompt_for(tok, text):
    return tok.apply_chat_template(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def trial(model, decoder, board, item, cancel_at=None):
    """Reference hooks retain logits only until greedy IDs can be read outside timing."""
    arm = item["mode"]
    native = arm == "native"
    if not native:
        decoder.execution = arm
    prompt = prompt_for(model.tok, item["text"])
    reference = []
    taps = []
    if native:
        clocks = [DeviceSpans(model._lm, model._head)]
        taps.append(
            model._head.register_forward_hook(
                lambda _, inputs, out: reference.append(out.detach()[0, -1])
            )
        )
    else:
        clocks = [DeviceSpans(m, m) for m in (decoder.prefill, decoder.step)]
    prefixes = []
    torch.cuda.reset_peak_memory_stats()
    start = now()

    def observe(raw):
        prefixes.append([ms(now() - start), raw])
        return False

    def cancelled():
        return cancel_at is not None and len(prefixes) >= cancel_at

    try:
        backend = model if native else decoder
        raw, n = backend.generate_stream_json(prompt, 32, observe, cancelled)
        end = now()
    finally:
        for hook in taps:
            hook.remove()
        for clock in clocks:
            clock.close()
    peak = round(torch.cuda.max_memory_allocated() / 2**20, 3)
    spans = [event for clock in clocks for event in clock.take(start)]
    ids = (
        [int(logits.argmax()) for logits in reference] if native else decoder.ids.copy()
    )
    try:
        parsed = parse(raw) if n < 32 else None
    except ValueError:
        parsed = None
    require(len(ids) == len(spans), "forward count mismatch")
    return {
        **item,
        "prompt": prompt,
        "input_tokens": len(model.tok.encode(prompt, add_special_tokens=False)),
        "limit": 32,
        "cancel_at": cancel_at,
        "raw": raw,
        "tokens": n,
        "ids": ids,
        "parsed": parsed,
        "prefixes": prefixes,
        "wall_ms": ms(end - start),
        "cuda": spans,
        "peak_alloc_mib": peak,
        "board": board.during(start, end),
    }


def summarize(rows, arms=EXECUTIONS):
    refs = {r["case"]: r for r in rows if r["mode"] == "native"}
    by_arm = {}
    for arm in arms:
        group = [r for r in rows if r["mode"] == arm]

        def mismatches(field, items=group):
            return [r["case"] for r in items if r[field] != refs[r["case"]][field]]

        first = [r["prefixes"][0][0] for r in group if r["prefixes"]]
        elapsed = [r["wall_ms"] for r in group]
        steps = [s["cuda_ms"] for r in group for s in r["cuda"][1:]]
        ratios = [
            refs[r["case"]]["wall_ms"] / r["wall_ms"]
            for r in group
            if r["ids"] == refs[r["case"]]["ids"]
        ]
        by_arm[arm] = {
            "n": len(group),
            "different_ids": mismatches("ids"),
            "different_raw": mismatches("raw"),
            "different_plans": mismatches("parsed"),
            "invalid": sum(r["parsed"] is None for r in group),
            "first_token_ms": percentiles(first),
            "first_token_under_30_ms": sum(t < 30 for t in first),
            "prefill_cuda": percentiles([r["cuda"][0]["cuda_ms"] for r in group]),
            "step_cuda": percentiles(steps),
            "step_n": len(steps),
            "step_under_30_ms": sum(t < 30 for t in steps),
            "wall_ms": percentiles(elapsed),
            "whole_under_30_ms": sum(t < 30 for t in elapsed),
            "median_speedup_same_ids": round(float(np.median(ratios)), 3)
            if ratios
            else None,
            "peak_alloc_mib": max(r["peak_alloc_mib"] for r in group),
        }
    return by_arm


def interruption_checks(model, decoder, board, arm="graph"):
    rows = []
    for j, cancel_at in enumerate(INTERRUPTIONS):
        board.check()
        item = {
            "run": f"interrupt-{j}",
            "case": j,
            "mode": arm,
            "text": SMOKE[2] if cancel_at is not None else SMOKE[0],
        }
        result = trial(model, decoder, board, item, cancel_at)
        rows.append(result)
        if cancel_at is not None:
            require(
                len(result["ids"]) == result["tokens"] == cancel_at, "late cancellation"
            )
    return rows


def validate_record(row, eos, tok=None):
    ids, n, prefixes = row["ids"], row["tokens"], row["prefixes"]
    verify_prompt(
        {"prompt": row["prompt"], "max_new_tokens": row["limit"]},
        row["mode"],
        row["text"],
    )
    require(
        len(ids) == len(row["cuda"])
        and 0 <= n == len(prefixes) <= row["limit"] == 32
        and all(type(i) is int and 0 <= i < 248320 for i in ids)
        and 1 <= row["input_tokens"] <= 192,
        "missing step or invalid dimensions",
    )
    require(not set(ids[:n]).intersection(eos), "premature EOS")
    if row["cancel_at"] is not None:
        require(n == len(ids) == row["cancel_at"], "late cancellation")
    elif n < row["limit"]:
        require(len(ids) == n + 1 and ids[-1] in eos, "missing EOS")
    else:
        require(n == len(ids), "overlong transport")
    before = 0
    for i, event in enumerate(row["cuda"]):
        after = prefixes[i][0] if i < n else row["wall_ms"]
        require(
            before <= event["start"] <= event["submitted"] <= after <= row["wall_ms"]
            and event["cuda_ms"] >= 0,
            "forward chronology",
        )
        before = after
    require(row["raw"] == (prefixes[-1][1] if prefixes else ""), "final text")
    try:
        parsed = parse(row["raw"]) if n < row["limit"] else None
    except ValueError:
        parsed = None
    require(parsed == row["parsed"], "plan changed")
    if tok is not None:
        prompt = prompt_for(tok, row["text"])
        require(
            prompt == row["prompt"]
            and row["input_tokens"]
            == len(tok.encode(prompt, add_special_tokens=False)),
            "prompt mismatch",
        )
        for i, (_, raw) in enumerate(prefixes, 1):
            require(
                tok.decode(ids[:i], skip_special_tokens=True) == raw, "token mismatch"
            )


def experiment(manifest):
    name, suite = manifest["suite"].split("-", 1)
    require(name in ("decode", "header"), "unknown probe")
    arms = HEADER_ARMS if name == "header" else EXECUTIONS
    return arms, order(suite, arms)


def verify(manifest, startup, rows, checks, tok=None):
    arms, tasks = experiment(manifest)
    require(
        tasks == manifest["order"]
        and manifest["order_seed"] == ORDER_SEED
        and startup["prompt_seed"] == PROMPT_SEED,
        "wrong decoding experiment",
    )
    eos = set(startup["eos"])
    require(
        eos == {248044, 248046} and len(startup["trials"]) == 4, "incomplete startup"
    )
    for arm, row in zip(arms, startup["trials"], strict=True):
        require(row["mode"] == arm and row["text"] == WARM, "warmup identity")
        validate_record(row, eos, tok)
    if arms == HEADER_ARMS:
        config = startup["construction"]
        require(
            2 <= config["prefix_len"] <= config["header_tokens"] == 150,
            "header capture size",
        )
        sizes = sorted({r["input_tokens"] for r in [*rows, *startup["trials"]]})
        require(
            [(s["tokens"], s["route"]) for s in config["shapes"]]
            == [(n, k) for n in sizes for k in ("aligned", "header")],
            "unmatched prefill shape",
        )
    comparison = {}
    for item, row in zip(tasks, rows, strict=True):
        require(
            all(row[k] == v for k, v in item.items()) and row["cancel_at"] is None,
            "trial identity",
        )
        prompt = row["prompt"], row["input_tokens"]
        require(comparison.setdefault(row["case"], prompt) == prompt, "unpaired prompt")
        validate_record(row, eos, tok)
    for j, (at, row) in enumerate(zip(INTERRUPTIONS, checks, strict=True)):
        require(
            row["cancel_at"] == at
            and row["mode"] == arms[-1]
            and row["run"] == f"interrupt-{j}"
            and row["case"] == j
            and row["text"] == (SMOKE[2] if at is not None else SMOKE[0]),
            "interruption identity",
        )
        validate_record(row, eos, tok)
        expected = next(
            r for r in rows if r["mode"] == arms[-1] and r["text"] == row["text"]
        )
        require(row["ids"] == expected["ids"][:at], "cache after interruption")
    require(
        len(
            {
                tuple(r["ids"])
                for r in rows
                if r["mode"] == arms[-1] and r["text"] == SMOKE[0]
            }
        )
        == 1,
        "repeated request changed",
    )
    return summarize(rows, arms)


def read(folder):
    manifest = load(folder / "manifest.json")
    _, tasks = experiment(manifest)
    require(
        {p.stem for p in folder.glob("t*-*.json")} == {item["run"] for item in tasks},
        "partial or mixed run",
    )
    return (
        manifest,
        load(folder / "warmup.json"),
        [load(folder / (item["run"] + ".json")) for item in tasks],
        load(folder / "interrupts.json"),
    )


def run(name, suite, headers=False):
    arms = HEADER_ARMS if headers else EXECUTIONS
    tasks = order(suite, arms)
    folder = prepare(
        name,
        ("header-" if headers else "decode-") + suite,
        tasks,
        scope="live_frozen_qwen_cuda_language_only_no_browser_no_actions",
        order_seed=ORDER_SEED,
    )
    with Board() as board:
        try:
            start = now()
            model = Qwen()
            torch.cuda.synchronize()
            load_ms = ms(now() - start)
            warm_raw = model.generate([WARM])
            cold_ms = ms(now() - start) - load_ms
            board.check()
            if headers:
                sizes = {
                    len(
                        model.tok.encode(
                            prompt_for(model.tok, x), add_special_tokens=False
                        )
                    )
                    for x in (WARM, *prompts(suite))
                }
                decoder = HeaderDecoder(model, sizes, board)
            else:
                decoder = GraphDecoder(model)
            warmups = [
                trial(
                    model,
                    decoder,
                    board,
                    {"run": "warm-" + arm, "mode": arm, "case": -1, "text": WARM},
                )
                for arm in arms
            ]
            write(
                folder / "warmup.json",
                {
                    "load_ms": load_ms,
                    "cold_ms": round(cold_ms, 3),
                    "cold_raw": warm_raw,
                    "eos": sorted(model._eos_ids),
                    "prompt_seed": PROMPT_SEED,
                    "construction": decoder.startup,
                    "trials": warmups,
                },
            )
            print(
                "Warm",
                {k: v for k, v in decoder.startup.items() if k != "shapes"},
                [(r["mode"], r["ids"], r["wall_ms"]) for r in warmups],
                flush=True,
            )
            for index, item in enumerate(tasks, 1):
                board.check()
                row = trial(model, decoder, board, item)
                write(folder / (item["run"] + ".json"), row)
                if suite == "smoke" or index % 32 == 0:
                    print(
                        index,
                        len(tasks),
                        row["run"],
                        row["ids"],
                        row["wall_ms"],
                        flush=True,
                    )
            write(
                folder / "interrupts.json",
                interruption_checks(model, decoder, board, arms[-1]),
            )
            result = verify(*read(folder), tok=model.tok)
            write(folder / "summary.json", result)
            print(result, flush=True)
        except Exception as exc:
            write(
                folder / "failure.json",
                {"exception": type(exc).__name__, "detail": str(exc)},
            )
            raise


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("id")
    p.add_argument("--suite", choices=("smoke", "full"), default="smoke")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--headers", action="store_true")
    args = p.parse_args()
    if args.verify:
        folder = run_path(args.id)
        require(
            load(folder / "summary.json") == verify(*read(folder)), "summary changed"
        )
        print(args.id, "verified")
    else:
        run(args.id, args.suite, args.headers)
