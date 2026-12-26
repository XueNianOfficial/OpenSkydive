"""Language-only ablation on the true intersection of Relay and Duplex launchers."""

from collections import Counter
from dataclasses import asdict

from ..atlas.semantic import SYSTEM, parse
from ..duplex.plan_ir_v3 import build_slot_ledger, model_message
from ..duplex.v3_language_route import (
    SYSTEM_V3_COMPLETE,
    SYSTEM_V3_LEDGER,
    decode_complete_v3,
    decode_symbolic_v3,
)
from ..relay.evaluate import Case, percentiles
from .evidence import require

PROTOCOLS = ("prefix", "buffered", "symbolic", "complete")
TRANSPORT = {"symbolic": decode_symbolic_v3, "complete": decode_complete_v3}
SHARED = {"mail": "D", "calendar": "E", "files": "I"}
WARM_PLAN = Case("先进入日历，再打开邮件", "ED")

# No notes: Relay can save on any app, Duplex only on dedicated editors.
# Every reference and correction stays in the three shared navigation targets.
TASKS = (
    Case("打开邮件", "D"),
    Case("先打开邮件，再打开日历，最后打开云盘", "DEI"),
    Case("不要打开云盘，先打开日历再打开邮件", "ED"),
    Case("打开邮件，然后打开日历，再打开邮件", "DED"),
    Case("打开日历两次，然后打开邮件", "EED"),
    Case("先去云盘，算了，改成只打开邮件", "D"),
    Case("先打开邮件，再打开云盘，刚才的计划作废，打开日历", "E"),
    Case("先打开收件箱，再进入日程，最后去网盘", "DEI"),
    Case("先去云盘，之后去日历，最后看邮件", "IED"),
    Case("先打开日历，接着打开云盘", "EI", fault=(("open", "silent"),)),
    Case("请打开云盘，然后进入邮件，最后打开日历", "IDE", fault=(("open", "wrong"),)),
    Case("先进入日历，再打开云盘，最后打开邮件", "E", revision="停"),
    Case("打开云盘，再打开日历", "ID", revision="改为打开邮件"),
    Case(
        "先打开日历，然后打开邮件", "IE", revision="先打开云盘，再打开日历", early=True
    ),
    Case(
        "先打开邮件，再打开日历，最后打开云盘",
        "DEI",
        revision="改成先打开日历，再打开云盘",
    ),
    Case("先打开邮件，再去云盘，最后到日历", "E", revision="只打开日历", early=True),
)


def shared_steps(steps):
    """Validate every typed step before releasing any of the plan."""
    if not 1 <= len(steps) <= 8 or any(
        len(step) != 5
        or step[0] != "open"
        or step[1] not in SHARED
        or tuple(step[2:]) != ("", None, None)
        for step in steps
    ):
        raise ValueError("plan outside the shared navigation vocabulary")
    return "".join(SHARED[step[1]] for step in steps)


def bind_and_publish(arm, model, text, publish, cancelled):
    """Run the existing V3 decoder verbatim. No legacy fallback or text rewriting."""
    result = TRANSPORT[arm](model, text, cancelled)
    j = model.journal
    j.bindings.append(
        {"version": model.row["version"], "arm": arm, "at": j.at(), **asdict(result)}
    )
    if result.status == "cancelled" or cancelled():
        return result.raw, result.tokens
    if result.status != "ready":
        raise ValueError(f"{result.status}: {result.reason}")
    codes = shared_steps(result.steps)
    for code in codes:
        if cancelled():
            break
        publish(code)
    return result.raw, result.tokens


class Recorded:
    def __init__(self, trace):
        self.trace = trace

    def generate_stream_json(self, prompt, limit, stop, cancel):
        require(
            self.trace is not None
            and stop is None
            and limit == self.trace["max_new_tokens"],
            "unexpected decode",
        )
        return self.trace["raw"], self.trace["tokens"]


def verify_prompt(trace, arm, text):
    """The pinned tokenizer's no-thinking template. No model or hub access."""
    system = SYSTEM
    if arm in TRANSPORT:
        system = SYSTEM_V3_COMPLETE if arm == "complete" else SYSTEM_V3_LEDGER
        text = model_message(build_slot_ledger(text))
    prompt = (
        f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{text}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    require(trace["prompt"] == prompt, "input prompt changed")
    require(
        trace["max_new_tokens"] == (96 if arm in TRANSPORT else 32),
        "transport length changed",
    )


def verify_legacy(trace, streaming, *, interrupted_tail=False):
    """Check each actual release against what was available to the parser then."""
    prefixes, publications = trace["prefixes"], trace["published"]
    if not streaming:
        require(not prefixes, "prefix callback on buffered route")
    if "raw" in trace and streaming:
        require(
            len(prefixes) == trace["tokens"]
            and trace["raw"] == (prefixes[-1][1] if prefixes else ""),
            "prefix count or text",
        )
    available = ""
    last = trace["start"]
    for t, partial in prefixes:
        require(last <= t <= trace["end"], "partial chronology")
        last = t
        require(
            sum(at < t for at, _ in publications) <= len(available),
            "premature prefix",
        )
        if "|" in partial:
            try:
                codes = parse(partial.rsplit("|", 1)[0])
            except ValueError:
                require("error" in trace, "unreported prefix error")
                break
            require(codes.startswith(available), "prefix changed")
            available = codes
            for i, (_, code) in enumerate(publications[: len(available)]):
                require(code == available[i], "wrong prefix target")
    released = "".join(c for _, c in publications)
    if trace["cancelled"] or "error" in trace:
        require(available.startswith(released), "extra release on cancelled plan")
        return
    if trace["tokens"] == trace["max_new_tokens"]:
        require(available == released, "truncated tail release")
        return
    try:
        plan = parse(trace["raw"])
    except ValueError:
        require(available == released, "invalid tail release")
        return
    if interrupted_tail:
        require(
            released.startswith(available)
            and plan.startswith(released)
            and len(released) < len(plan),
            "invalid partial release after EOS",
        )
    else:
        require(released == plan, "published plan changed")
    require(
        all(t >= trace["end"] for t, _ in publications[len(available) :]),
        "early final target",
    )


def verify_language_spans(row):
    """Qwen forwards include EOS and a possibly discarded in-flight token."""
    remaining = list(row["timings"]["qwen"])
    previous = 0
    for trace in row["decoding"]:
        require(previous <= trace["start"], "overlapping model requests")
        count = 0
        previous = trace["start"]
        while remaining and remaining[0]["start"] <= trace["end"] + 0.0005:
            event = remaining.pop(0)
            require(
                previous - 0.0005
                <= event["start"]
                <= event["submitted"]
                <= trace["end"] + 0.0005
                and event["cuda_ms"] >= 0,
                "language event chronology",
            )
            previous = event["submitted"]
            count += 1
        if "tokens" in trace:
            n = trace["tokens"]
            require(0 <= n <= trace["max_new_tokens"], "invalid transport length")
            extra = {0, 1} if trace["cancelled"] else {int(n < trace["max_new_tokens"])}
            require(count - n in extra, "language event count")
        previous = trace["end"]
    require(not remaining, "unbound language event")


def validate_route(row):
    """Offline replay of binding with only the recorded text, never a live model."""
    arm = row["mode"]
    traces = {q["version"]: q for q in row["decoding"]}
    bindings = {b["version"]: b for b in row["bindings"]}
    require(
        len(bindings) == len(row["bindings"]) and len(traces) == len(row["decoding"]),
        "duplicate language version",
    )
    require(arm in TRANSPORT or not bindings, "binding on legacy route")
    require(
        set(bindings)
        == {
            r["version"] for r in row["requests"] if arm in TRANSPORT and r["language"]
        },
        "unexpected V3 binding",
    )
    for req in row["requests"]:
        version = req["version"]
        trace, binding = traces.get(version), bindings.get(version)
        if arm in TRANSPORT and req["language"]:
            require(binding is not None and binding["arm"] == arm, "missing V3 binding")
            require(
                req["submitted_at"] <= binding["at"] <= req["end"] + 0.001,
                "binding chronology",
            )
            if binding["status"] != "cancelled":
                result = TRANSPORT[arm](Recorded(trace), req["text"], lambda: False)
                require(
                    (
                        result.status,
                        result.reason,
                        result.raw,
                        result.tokens,
                        result.steps,
                    )
                    == (
                        binding["status"],
                        binding["reason"],
                        binding["raw"],
                        binding["tokens"],
                        tuple(map(tuple, binding["steps"])),
                    ),
                    "V3 result changed",
                )
            else:
                require(
                    req["status"] == "cancelled"
                    and not binding["steps"]
                    and (
                        not trace
                        or (binding["raw"], binding["tokens"])
                        == (trace["raw"], trace["tokens"])
                    ),
                    "forged cancellation",
                )
        if not trace:
            require(
                (
                    not req["language"]
                    or binding
                    and binding["status"] in ("abstain", "stop", "cancelled")
                )
                and not any(a["version"] == version for a in row["actions"]),
                "action without decoder",
            )
            continue
        verify_prompt(trace, arm, req["text"])
        publications = trace["published"]
        times = [t for t, _ in publications]
        require(
            times == sorted(times)
            and all(trace["start"] <= t <= req["end"] + 0.001 for t in times),
            "publication chronology",
        )
        demands = [
            (t, c) for t, v, c in row["demands"] if v == version and c is not None
        ]
        require(
            len(demands) <= len(publications)
            and all(
                p[0] <= d[0] and p[1] == d[1] for p, d in zip(publications, demands)
            )
            and (req["status"] != "complete" or len(demands) == len(publications)),
            "consumed goals out of order",
        )
        require(all(c in SHARED.values() for _, c in publications), "unshared target")
        if arm != "prefix":
            require(
                all(t >= trace["end"] for t, _ in publications), "early publication"
            )
        if arm in TRANSPORT:
            require(trace["end"] <= binding["at"], "early binding")
            if binding["status"] == "ready":
                expected = shared_steps(binding["steps"])
                released = "".join(c for _, c in publications)
                require(
                    all(t >= binding["at"] for t, _ in publications),
                    "publication before binding",
                )
                require(
                    expected.startswith(released)
                    and (req["status"] == "cancelled" or released == expected),
                    "release disagrees with binding",
                )
            else:
                require(not publications, "rejected plan emitted targets")
        else:
            verify_legacy(trace, arm == "prefix")
        for action in row["actions"]:
            if action["version"] == version:
                require(
                    any(
                        c == action["goal"] and t <= action["issue"] + 0.001
                        for t, c in publications
                    ),
                    "unpublished action",
                )


def route_stats(rows):
    decodes = [trace for row in rows for trace in row["decoding"]]
    before_end = []
    for row in rows:
        ends = {trace["version"]: trace["end"] for trace in row["decoding"]}
        if any(
            e["at"] < ends[e["version"]]
            for e in row["boundaries"]
            if e["phase"] == "issue"
        ):
            before_end.append(row["run"])
    return {
        "decode_count": len(decodes),
        "complete_tokens": percentiles(
            [t["tokens"] for t in decodes if not t["cancelled"] and "tokens" in t]
        ),
        "first_action_count": sum(r["first_action_ms"] is not None for r in rows),
        "pre_completion_dispatch": before_end,
        "binding_status": dict(
            Counter(b["status"] for r in rows for b in r["bindings"])
        ),
        "early_revision_ms": percentiles(
            [r["requests"][1]["submitted_at"] for r in rows if r["task"]["early"]]
        ),
        "outcomes": {
            str(i): dict(
                Counter(
                    "strict"
                    if r["strict"]
                    else "recovered"
                    if r["success"]
                    else "failed_with_actions"
                    if r["actions"]
                    else "failed_no_action"
                    for r in rows
                    if r["case"] == i
                )
            )
            for i in sorted({r["case"] for r in rows})
        },
    }
