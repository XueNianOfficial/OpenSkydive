"""Replay public paired V3 responses without generating or executing actions.

This is a source/transport compatibility diagnostic, not a new score for the
model or the desktop. An archived ready binding may precede a later cancel.
External replacement context is derived only from explicit journal fields.
"""
from __future__ import annotations

from collections import Counter
import gzip
import json
from pathlib import Path

from openskydive.duplex.contextual_navigation_v3 import (
    NavigationRevisionContext, build_contextual_navigation_ledger,
)
from openskydive.duplex.plan_ir_v3 import PlanIRValidationError
from openskydive.duplex.v3_language_route import (
    decode_complete_v3, decode_contextual_navigation_v3,
    decode_revision_navigation_v3,
)

ARCHIVE = Path(__file__).resolve().parents[1] / "research" / "paired" / "protocol01.jsonl.gz"


class RecordedReply:
    tok = None

    def __init__(self, trace):
        self.trace = trace
        self.calls = 0

    def generate_stream_json(self, prompt, limit, stop, cancelled):
        assert self.trace is not None and limit == self.trace["max_new_tokens"] and stop is None
        assert not cancelled()
        self.calls += 1
        return self.trace["raw"], self.trace["tokens"]


def archived_context(row, request, trace):
    """No fallback if the predecessor or its invalidation record is missing."""
    if trace is None or request["version"] <= 1:
        return None
    session = row["run"]
    prior = next((r for r in row["requests"] if r["version"] == request["version"] - 1), None)
    if prior is None or prior["invalidated_at"] is None:
        return None
    return NavigationRevisionContext(
        session, session, request["version"], prior["version"], request["submitted_at"],
        prior["invalidated_at"], trace["start"],
    )


def measure():
    groups = {key: Counter() for key in ("legacy", "revision", "contextual", "contextual_without_context")}
    differences = {key: Counter() for key in groups}
    with gzip.open(ARCHIVE, "rt", encoding="utf-8") as f:
        next(f)  # manifest
        for line in f:
            row = json.loads(line)
            if row["mode"] != "complete":
                continue
            traces = {q["version"]: q for q in row["decoding"]}
            requests = {r["version"]: r for r in row["requests"]}
            for binding in row["bindings"]:
                version, status = binding["version"], binding["status"]
                if status == "cancelled":
                    for counts in groups.values():
                        counts["archived_cancelled_excluded"] += 1
                    continue
                request, trace = requests[version], traces.get(version)
                text = request["text"]
                context = archived_context(row, request, trace)
                if context is not None:
                    assert context.validated()  # independent recorded chronology
                baseline = decode_complete_v3(RecordedReply(trace), text, lambda: False)
                assert (
                    baseline.status, baseline.reason, baseline.raw, baseline.tokens, baseline.steps,
                ) == (
                    status, binding["reason"], binding["raw"], binding["tokens"],
                    tuple(map(tuple, binding["steps"])),
                )
                if status == "abstain":
                    assert trace is None
                    groups["legacy"]["archived_abstain_not_admitted"] += 1
                    # No archived model reply: only measure source admission,
                    # and do not inject a fabricated actual generation.
                    for key, builder in (
                        ("revision", _revision_source),
                        ("contextual", build_contextual_navigation_ledger),
                        ("contextual_without_context", build_contextual_navigation_ledger),
                    ):
                        try:
                            builder(text)
                        except PlanIRValidationError:
                            groups[key]["archived_abstain_not_admitted"] += 1
                        else:
                            groups[key]["archived_abstain_newly_admitted"] += 1
                    continue
                assert status == "ready" and trace is not None
                for key, route, kwargs in (
                    ("legacy", decode_complete_v3, {}),
                    ("revision", decode_revision_navigation_v3, {}),
                    ("contextual", decode_contextual_navigation_v3, {
                        "revision_context": context, "request_session": row["run"],
                        "request_version": request["version"],
                    }),
                    ("contextual_without_context", decode_contextual_navigation_v3, {}),
                ):
                    stub = RecordedReply(trace)
                    result = route(stub, text, lambda: False, **kwargs)
                    if result.status == "ready":
                        assert result.steps == baseline.steps
                        groups[key]["archived_ready_still_ready"] += 1
                    else:
                        kind = "predecode_abstain" if not stub.calls and result.status == "abstain" else result.status
                        groups[key]["archived_ready_" + kind] += 1
                        differences[key][f"{row['case']}/v{version}:{kind}"] += 1
    return {"scope": "recorded complete-plan replies, no new model/inference or desktop action",
            "results": {key: dict(counts) for key, counts in groups.items()},
            "differences": {key: dict(counts) for key, counts in differences.items()}}


def _revision_source(text):
    from openskydive.duplex.revision_navigation_v3 import build_revision_navigation_ledger
    return build_revision_navigation_ledger(text)


if __name__ == "__main__":
    print(json.dumps(measure(), indent=2))
