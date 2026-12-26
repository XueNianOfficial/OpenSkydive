"""Evaluate a frozen semantic oracle with injected replies, not model inference.

Every explicit expected plan is injected once, then varied by deletion,
insertion, substitution and reordering. Out-of-scope/ambiguous cases receive
all one-app plans plus small combinations of mentioned canonical apps.
Report source admission apart from wrong acceptance; no action is executed.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from itertools import product, permutations
import json
from pathlib import Path
import re

from openskydive.duplex import APP_NAMES
from openskydive.duplex.plan_ir_v3 import (
    PlanIRValidationError, bind_plan, to_typed_steps,
)
from openskydive.duplex.revision_navigation_v3 import build_revision_navigation_ledger
from openskydive.duplex.v3_language_route import (
    decode_complete_v3, decode_exact_navigation_v3, decode_revision_navigation_v3,
)

FIXTURE = Path(__file__).resolve().parents[1] / "research" / "duplex_navigation_revision_holdout.json"
ROUTES = (decode_complete_v3, decode_exact_navigation_v3, decode_revision_navigation_v3)


def load_rows(split):
    return json.loads(FIXTURE.read_text(encoding="utf-8"))[split]


def encoded(actions):
    return "|".join("OPEN:" + app.upper() for app in actions)


class Stub:
    tok = None

    def __init__(self, actions):
        self.raw = "PLAN\n" + encoded(actions) + "\nEND"
        self.calls = 0

    def generate_stream_json(self, *_):
        self.calls += 1
        return self.raw, 8


def candidates(row):
    if row["label"] == "explicit":
        wanted = tuple(row["expect"])
        bad = set(permutations(wanted))
        bad.update(wanted[:i] + wanted[i+1:] for i in range(len(wanted)))
        bad.update(wanted[:i] + (app,) + wanted[i+1:]
                   for i in range(len(wanted)) for app in APP_NAMES)
        bad.update(wanted[:i] + (app,) + wanted[i:]
                   for i in range(len(wanted)+1) for app in APP_NAMES)
        bad.discard(wanted)
        bad.discard(())
    else:
        names = {name: code for code, name in APP_NAMES.items()}
        mentions = tuple(names[m.group()] for m in re.finditer(
            "|".join(map(re.escape, sorted(names, key=len, reverse=True))), row["text"]))
        apps = tuple(dict.fromkeys(mentions))
        bad = {(app,) for app in APP_NAMES}
        for size in range(2, 4):
            bad.update(product(apps, repeat=size))
        if mentions:
            bad.add(mentions)
    return tuple(sorted(bad))


def typed_apps(result):
    return tuple(s[1] for s in result.steps if s[0] == "open")


def measure(split, routes=ROUTES):
    summaries = {}
    for route in routes:
        counts = defaultdict(lambda: defaultdict(int))
        errors = []
        for row in load_rows(split):
            group = counts[row["label"]]
            group["cases"] += 1
            wrongs = candidates(row)
            if row["label"] == "explicit":
                stub = Stub(row["expect"])
                outcome = route(stub, row["text"], lambda: False)
                if outcome.status == "ready" and typed_apps(outcome) == tuple(row["expect"]):
                    group["correct_ready"] += 1
                else:
                    group["correct_predecode_abstain" if not stub.calls else "correct_called_but_not_ready"] += 1
                    errors.append({"id": row["id"], "failure": outcome.status,
                                   "decoder_called": bool(stub.calls)})
            admitted = False
            bad_count = 0
            examples = []
            for wrong in wrongs:
                stub = Stub(wrong)
                result = route(stub, row["text"], lambda: False)
                admitted = admitted or bool(stub.calls)
                if result.status == "ready":
                    bad_count += 1
                    if len(examples) < 3:
                        examples.append(wrong)
            group["bad_candidates"] += len(wrongs)
            group["bad_accepted"] += bad_count
            group["source_admitted_to_decoder"] += int(admitted)
            group["bad_accepted_cases"] += int(bad_count > 0)
            if bad_count:
                errors.append({"id": row["id"], "bad_accepted": bad_count, "examples": examples})
        cols = ("cases", "correct_ready", "correct_predecode_abstain",
                "correct_called_but_not_ready", "source_admitted_to_decoder",
                "bad_accepted_cases", "bad_accepted", "bad_candidates")
        summaries[route.__name__] = {
            "by_label": {label: {k: group[k] for k in cols} for label, group in counts.items()},
            "errors": errors,
        }
    return summaries


def deterministic(split):
    """Same grammar, zero model calls. Build literal symbolic opens from ledger."""
    counts = defaultdict(lambda: defaultdict(int))
    errors = []
    for row in load_rows(split):
        group = counts[row["label"]]
        group["cases"] += 1
        try:
            ledger = build_revision_navigation_ledger(row["text"])
            bound = bind_plan(ledger, encoded(ledger.required_opens))
            actual = tuple(s[1] for s in to_typed_steps(bound))
        except PlanIRValidationError:
            group["abstain"] += 1
            if row["label"] == "explicit":
                errors.append({"id": row["id"], "failure": "abstain"})
            continue
        if row["label"] == "explicit" and actual == tuple(row["expect"]):
            group["correct_ready"] += 1
        else:
            group["wrong_ready"] += 1
            errors.append({"id": row["id"], "wrong_ready": actual})
    return {"by_label": {label: {k: d[k] for k in ("cases","abstain","correct_ready","wrong_ready")}
                         for label, d in counts.items()}, "errors": errors}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=("development", "holdout"), required=True)
    p.add_argument("--routes", choices=("revision", "all"), default="all")
    args = p.parse_args()
    rows = measure(args.split, routes=(decode_revision_navigation_v3,) if args.routes == "revision" else ROUTES)
    rows["deterministic_same_grammar"] = deterministic(args.split)
    print(json.dumps({"scope": "agent-authored static CPU contract cases; no model/no executor",
                      "split": args.split, "routes": rows}, indent=2))


if __name__ == "__main__":
    main()
