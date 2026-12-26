"""Compare full-size and graph execution with the same Relay motor and verifier."""

from collections import Counter

from ..paired.evidence import require
from ..paired.hardware import DeviceSpans
from ..paired.protocol import verify_legacy, verify_prompt
from ..relay.evaluate import percentiles
from ..relay.streams import instruction
from .graph import GraphDecoder
from .header import SYSTEM_TOKENS, HeaderDecoder

LIVE_ARMS = ("eager_stream", "eager_buffer", "graph_stream", "graph_buffer")
LIVE_PAIRS = (
    ("graph_stream", "eager_stream"),
    ("graph_buffer", "eager_buffer"),
    ("graph_buffer", "graph_stream"),
    ("eager_buffer", "eager_stream"),
)
PREFIX_ARMS = ("graph_stream", "graph_buffer", "header_stream", "header_buffer")
PREFIX_PAIRS = (
    ("header_stream", "graph_stream"),
    ("header_buffer", "graph_buffer"),
    ("header_buffer", "header_stream"),
    ("graph_buffer", "graph_stream"),
)
LIVE_MODES = frozenset(LIVE_ARMS + PREFIX_ARMS)
# Reserve a bounded range from the language-only probe. Do not tokenize live
# requests to choose the captured shapes or use a test prompt as a cache seed.
SIZES = range(160, 185)


def live_arms(rows):
    modes = {r["mode"] for r in rows}
    for arms in (LIVE_ARMS, PREFIX_ARMS):
        if modes == set(arms):
            return arms
    raise ValueError("incomplete or mixed decoder comparison")


class Decoders:
    """Never capture the browser or a hook in a graph. Reuse the same frozen tower."""

    def __init__(self, native, *, prefix_board=None):
        self.native = native
        self.arms = LIVE_ARMS if prefix_board is None else PREFIX_ARMS
        if prefix_board is None:
            self.graph = GraphDecoder(native)
        else:
            self.graph = HeaderDecoder(native, SIZES, prefix_board, routes=("header",))
            self.graph.startup["seed_before"] = self.graph.seed.digest()
        self.paths = []
        self.tok = native.tok
        self.arm = None
        self.native_logits = []
        self.ids = []
        # Only the eager arm invokes Python inside the LM tower. Retain its
        # logits so the reference token IDs can be reconstructed after timing.
        self.tap = native._head.register_forward_hook(self.record)
        self.clocks = [
            DeviceSpans(native._lm, native._head),
            DeviceSpans(self.graph.prefill, self.graph.prefill),
            DeviceSpans(self.graph.step, self.graph.step),
        ]

    def record(self, module, args, output):
        self.native_logits.append(output.detach()[0, -1])

    def generate_stream_json(self, *args):
        require(self.arm in self.arms, "missing experimental arm")
        if self.arm.startswith("eager"):
            return self.native.generate_stream_json(*args)
        self.graph.execution = self.arm.split("_", 1)[0]
        try:
            return self.graph.generate_stream_json(*args)
        finally:
            self.ids.extend(self.graph.ids)
            if self.arms == PREFIX_ARMS and self.graph.ids:
                self.paths.append(list(self.graph.prefill.key))

    def take(self, origin):
        native, prefill, steps = [c.take(origin) for c in self.clocks]
        if self.arm.startswith("eager"):
            require(not (prefill or steps or self.ids), "graph leaked into eager arm")
            ids = [int(v.argmax()) for v in self.native_logits]
            self.native_logits.clear()
            return {"qwen": native, "ids": ids}
        require(not (native or self.native_logits), "eager leaked into graph arm")
        ids, self.ids = self.ids, []
        events = sorted(prefill + steps, key=lambda e: e["start"])
        data = {"qwen": events, "ids": ids}
        if self.arms == PREFIX_ARMS:
            data["prefills"], self.paths = self.paths, []
        return data

    def finish(self):
        self.graph.stream.synchronize()
        digest = self.graph.seed.digest()
        require(self.graph.startup["seed_before"] == digest, "prefix seed changed")
        return {"seed_after": digest}

    def close(self):
        self.tap.remove()
        for clock in self.clocks:
            clock.close()


def split_steps(row):
    events = row["timings"]["qwen"]
    ids = row["timings"]["ids"]
    require(len(ids) == len(events), "missing token id")
    start = 0
    for q in row["decoding"]:
        end = start
        while end < len(events) and events[end]["start"] <= q["end"] + 0.0005:
            end += 1
        yield q, ids[start:end], events[start:end]
        start = end
    require(start == len(events), "trailing token id")


def verify_seed(meta, rows, tokenizer=None):
    """Bind the actual prefill path, immutable seed and optional retokenization."""
    if not meta["manifest"]["suite"].startswith("speed-header-"):
        return
    startup = meta["startup"]["graph"]
    require(
        startup["prefix_len"] == SYSTEM_TOKENS
        and startup["header_tokens"] == 150
        and startup["seed_before"] == meta["postflight"]["seed_after"]
        and len(startup["seed_before"]) == 64,
        "changed system seed",
    )
    require(
        [(s["route"], s["tokens"]) for s in startup["shapes"]]
        == [("header", n) for n in SIZES],
        "captured sizes changed",
    )
    require(
        sorted(r["mode"] for r in meta["warmup_trials"]) == sorted(PREFIX_ARMS),
        "incomplete prefix warmup",
    )
    for row in (*meta["warmup_trials"], *rows):
        route = row["mode"].split("_", 1)[0]
        decoded = [q for q, ids, _ in split_steps(row) if ids]
        for (kind, n), trace in zip(row["timings"]["prefills"], decoded, strict=True):
            require(
                kind == route
                and (
                    (kind == "graph" and n is None) or (kind == "header" and n in SIZES)
                ),
                "wrong prefill path",
            )
            if kind == "header" and tokenizer is not None:
                tokens = tokenizer.encode(trace["prompt"], add_special_tokens=False)
                require(n == len(tokens), "prefill length mismatch")


def verify_live(row):
    versions = [q["version"] for q in row["decoding"]]
    require(
        versions == [r["version"] for r in row["requests"] if r["language"]]
        and not row["bindings"],
        "wrong decoder ownership",
    )
    require(
        all(a["version"] in versions for a in row["actions"]),
        "action without decoder",
    )
    for trace, ids, spans in split_steps(row):
        version = trace["version"]
        request = row["requests"][version - 1]
        text = request["text"]
        verify_prompt(trace, row["mode"], instruction(text)[0])
        verify_legacy(trace, row["mode"].endswith("_stream"))
        n = trace["tokens"]
        require(
            all(type(i) is int and 0 <= i < 248320 for i in ids), "out of vocabulary id"
        )
        eos = {248044, 248046}
        require(not eos.intersection(ids[:n]), "premature EOS")
        if not trace["cancelled"] and n < trace["max_new_tokens"]:
            require(bool(ids) and ids[-1] in eos, "missing EOS")
        if trace["cancelled"]:
            require(request["status"] == "cancelled", "unexplained cancellation")
        for i, (at, _) in enumerate(trace["prefixes"]):
            require(
                spans[i]["submitted"] - 0.000501 <= at
                and (i + 1 == len(spans) or at <= spans[i + 1]["start"] + 0.000501),
                "prefix outside its forward",
            )
        published = trace["published"]
        timestamps = [t for t, _ in published]
        require(
            timestamps == sorted(timestamps)
            and all(trace["start"] <= t <= request["end"] + 0.001 for t in timestamps),
            "publication chronology",
        )
        demands = [(t, c) for t, v, c in row["demands"] if v == version and c]
        # The optional literal is a separate final save on the last consumed
        # target. A page turn or a retry stays inside its original demand.
        note = instruction(text)[1]
        if note and len(demands) > len(published):
            at, goal = demands.pop()
            require(
                bool(published)
                and goal == published[-1][1]
                and at >= trace["end"]
                and (
                    request["status"] == "cancelled"
                    or any(
                        a["version"] == version
                        and a["kind"] == "save"
                        and a["issue"] + 0.001 >= at
                        for a in row["actions"]
                    )
                ),
                "unbound final save",
            )
        require(
            len(demands) <= len(published)
            and all(t >= u and c == d for (t, c), (u, d) in zip(demands, published))
            and (request["status"] != "complete" or len(demands) == len(published)),
            "consumed goals out of order",
        )
        for a in row["actions"]:
            if a["version"] == trace["version"]:
                require(
                    any(
                        c == a["goal"] and t <= a["issue"] + 0.001
                        for t, c in trace["published"]
                    ),
                    "unpublished motor action",
                )


def arm_stats(rows):
    prefill, steps, prefix, first_tokens, revisions = [], [], [], [], []
    for row in rows:
        if row["task"]["early"]:
            revisions.append(row["requests"][1]["submitted_at"])
        for q, _, events in split_steps(row):
            if events:
                prefill.append(events[0]["cuda_ms"])
            steps.extend(e["cuda_ms"] for e in events[1:])
            if q["prefixes"]:
                first_tokens.append(q["prefixes"][0][0] - q["start"])
            if q["published"]:
                prefix.append(q["published"][0][0] - q["start"])

    def latency(values):
        times = [v for v in values if v is not None]
        return {
            "n": len(times),
            "p50_p95": percentiles(times),
            "under_30_ms": sum(t < 30 for t in times),
        }

    return {
        "prefill_cuda": latency(prefill),
        "step_cuda": latency(steps),
        "stream_first_token": latency(first_tokens),
        "first_publication": latency(prefix),
        "first_action": latency(r["first_action_ms"] for r in rows),
        "wall": latency(r["e2e_ms"] for r in rows),
        "early_revision_actual_ms": latency(revisions),
        "peak_alloc_mib": max(r["timings"]["peak_alloc_mib"] for r in rows),
        "prior_actions_early": [
            r["run"]
            for r in rows
            if r["task"]["early"] and any(a["version"] == 1 for a in r["actions"])
        ],
    }


def compare(rows):
    arms = live_arms(rows)
    index = {(r["case"], r["round"], r["mode"]): r for r in rows}
    result = {}
    for release, ref, test in zip(
        ("stream", "buffer"), arms[:2], arms[2:], strict=True
    ):
        counts = Counter()
        differences = []
        for (case, repeat, arm), left in index.items():
            if arm != ref:
                continue
            right = index[case, repeat, test]

            def by_version(row):
                return {q["version"]: (q, ids) for q, ids, _ in split_steps(row)}

            a, b = by_version(left), by_version(right)
            for v in sorted(a.keys() | b.keys()):
                if v not in a or v not in b:
                    counts["unpaired"] += 1
                    continue
                (t, x), (u, y) = a[v], b[v]
                require(t["prompt"] == u["prompt"], "unequal paired prompt")
                if t["cancelled"] or u["cancelled"]:
                    counts["cancelled_either"] += 1
                    continue
                counts["completed_decodes"] += 1
                if x == y:
                    require(t["raw"] == u["raw"], "same ids changed text")
                    counts["same_ids"] += 1
                else:
                    same = t["raw"].split() == u["raw"].split() or t["raw"].replace(
                        " ", ""
                    ) == u["raw"].replace(" ", "")
                    counts["whitespace_only" if same else "other_difference"] += 1
                    differences.append([left["run"], right["run"], v])
        result[release] = {"counts": dict(counts), "different_ids": differences}
    return result
