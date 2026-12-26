"""Offline controlled perturbations of successful receipts; never dispatch input."""

import asyncio
from collections import Counter
from copy import copy, deepcopy

import torch

from ..paired.evidence import require
from ..recall import COMMANDS, Session
from ..recall.verified import ONLINE_PUBLICATION, Rejected, Ticket, validate
from .actor import ObservedMemory, drain
from .reproduce import compare

CHANGES = ("unchanged", "missing", "closing", "late", "generation", "after_candidate")
ARMS = {"A": ONLINE_PUBLICATION, "B": None}


def snapshots(row, nets):
    """Recreate the state just before each admitted receipt in command order."""
    reads = {o["seq"]: o for o in row["readings"]}
    commits = {
        t["ordinal"]: t
        for t in row["transactions"]
        if t["delivery"] and t["delivery"]["result"] == "committed"
    }
    memory = Session(nets["delta"], readonly_idle=True)
    for command in row["commands"]:
        if command["purpose"] == "receipt":
            if not command["committed"]:
                continue
            tx = commits.pop(command["ordinal"])
            yield tx, copy(memory)
            expected = tx["delivery"]["candidate_logits"]
        else:
            expected = command["logits"]
        source = reads[command["seq"]]["source"]
        output = memory.advance(
            torch.tensor(reads[source]["scores"]), COMMANDS[command["event"]]
        )
        compare(output, expected, "original memory prefix")
    require(not commits and memory.tick == row["ticks"], "incomplete replay prefix")


def prefix(row, tx):
    """Receipt-relevant prefix at delivery. Keep the eventual shutdown out of it."""
    index = tx["ordinal"]
    at = tx["delivery"]["start"]
    live = {
        "run": row["run"],
        "requests": [dict(r) for r in row["requests"][: tx["version"]]],
        "actions": row["actions"][: index + 1],
        "boundaries": row["boundaries"][: 2 * (index + 1)],
        "readings": [
            o
            for o in row["readings"]
            if "published_at" in o and o["published_at"] <= at
        ],
        "reads": [r for r in row["reads"] if r["end"] <= at],
        "captures": [
            {k: f[k] for k in ("seq", "start", "end")}
            for f in row["captures"]
            if f["end"] <= at
        ],
        "receipts": [r for r in row["receipts"] if r["end"] <= at],
    }
    live["requests"][-1].pop("end")
    live["requests"][-1]["invalidated_at"] = None
    return live


def alter(observation, deadline, change):
    """Mutate just one terminal publication field, leaving the actual model scores intact."""
    if change == "unchanged":
        return None
    if change == "missing":
        del observation["published_at"]
        return ["published_at", None]
    if change == "closing":
        key, value = "signal_closing", True
    elif change == "generation":
        key, value = "signal_generation", observation["signal_generation"] + 1
    elif change == "late":
        key, value = "published_at", round(deadline + 0.01, 6)
    elif change == "after_candidate":
        key = "published_at"
        value = (
            observation["end"] if observation["end"] < observation[key] else deadline
        )
        require(
            observation["end"] <= value <= deadline and value != observation[key],
            "no distinct legal terminal publication timestamp",
        )
    else:
        raise ValueError("unknown perturbation")
    observation[key] = value
    return [key, value]


def state_equal(actual, reference):
    return actual.tick == reference.tick and all(
        torch.equal(x, y) for x, y in zip(actual.state, reference.state, strict=True)
    )


async def challenge(models, tx, state, evidence, arm, change):
    """One distinct consumer and ticket per copy. Timestamps use the stored journal clock."""
    live = deepcopy(evidence)
    schema = ARMS[arm]
    if schema is not None:
        live.update(format=schema, publication=True, publication_lifecycle=True)
    d = tx["delivery"]
    trace = {}

    def recorded_clock():
        return d["end"] if "worker_end" in trace else d["start"]

    consumer = ObservedMemory(
        live["run"], models, recorded_clock, publication_schema=schema
    )
    consumer.session = copy(state)
    original = consumer.session
    reference = copy(state)
    reference.state = tuple(t.clone() for t in state.state)
    consumer.submit(tx["version"])
    ticket = consumer.expect(tx["version"], tx["ordinal"], tx["goal"])
    consumer.record = trace
    terminal = live["actions"][-1]["checks"][-1]["seq"]
    observation = next(o for o in live["readings"] if o["seq"] == terminal)
    deadline = next(r["end"] for r in live["reads"] if r["seq"] == terminal)
    before = validate(live, ticket, d["start"], publication_schema=schema)
    if change == "after_candidate":
        consumer.resume.clear()
        task = asyncio.create_task(consumer.consume(ticket, live))
        waiter = asyncio.create_task(consumer.staged.wait())
        try:
            await asyncio.wait(
                [task, waiter], timeout=2, return_when=asyncio.FIRST_COMPLETED
            )
            require(
                consumer.staged.is_set() and not task.done() and "computed" in trace,
                "did not reach the candidate barrier",
            )
            edit = alter(observation, deadline, change)
            # In isolation the edited evidence is still valid. The consumer
            # must compare it to the proof retained at initial admission.
            require(
                validate(live, ticket, d["end"], publication_schema=schema).equal(
                    before
                ),
                "intervention changed scores",
            )
        finally:
            consumer.resume.set()
            result = await drain(task, waiter)
    else:
        edit = alter(observation, deadline, change)
        result = await consumer.consume(ticket, live)
    require(state_equal(original, reference), "consumer mutated prior neural state")
    if "computed" in trace:
        for key in ("gate_logits", "candidate_logits"):
            compare(trace[key], d[key], key)
    changed = not state_equal(consumer.session, reference)
    replaced = consumer.session is not original
    if replaced:
        expected = copy(reference)
        expected.advance(before, COMMANDS[1])
        require(
            state_equal(consumer.session, expected),
            "published state differs from the real candidate",
        )
    return {
        "arm": arm,
        "change": change,
        "edit": edit,
        "result": result,
        "state_changed": changed,
        "hidden_changed": not torch.equal(
            consumer.session.state[0], reference.state[0]
        ),
        "matrix_changed": not torch.equal(
            consumer.session.state[1], reference.state[1]
        ),
        "session_replaced": replaced,
        "tick_before": reference.tick,
        "tick_after": consumer.session.tick,
        "gate_logits": trace.get("gate_logits"),
        "candidate_logits": trace.get("candidate_logits"),
        "duplicate": await consumer.consume(ticket, live),
    }


async def perturb(batches, models):
    cases = []
    for name, rows in batches.items():
        for row in rows:
            for tx, state in snapshots(row, models.nets):
                evidence = prefix(row, tx)
                cases.append(
                    {
                        "batch": name,
                        "run": row["run"],
                        "ordinal": tx["ordinal"],
                        "condition": tx["condition"],
                        "trials": [
                            await challenge(models, tx, state, evidence, arm, change)
                            for arm in ARMS
                            for change in CHANGES
                        ],
                    }
                )
    require(not torch.cuda.is_initialized(), "unexpected CUDA initialization")
    return cases


def verify_cases(batches, cases):
    """Join every public control to its admitted ticket and verify the evidence edit.

    A weights-free run can recheck the evidence, outcomes and logged logits.
    Inspecting the actual hidden tensors requires replay with the checkpoints.
    """
    expected = []
    for name, rows in batches.items():
        for row in rows:
            admitted = {
                tx["ordinal"]: tx
                for tx in row["transactions"]
                if tx["delivery"] and tx["delivery"]["result"] == "committed"
            }
            tick = 0
            for cmd in row["commands"]:
                if cmd["purpose"] == "receipt":
                    if not cmd["committed"]:
                        continue
                    expected.append((name, row, admitted.pop(cmd["ordinal"]), tick))
                tick += 1
            require(not admitted and tick == row["ticks"], "missing original commit")
    require(len(cases) == len(expected) and cases, "incomplete perturbation study")
    for (name, row, tx, tick), case in zip(expected, cases, strict=True):
        require(
            {k: case[k] for k in ("batch", "run", "ordinal", "condition")}
            == {
                "batch": name,
                "run": row["run"],
                "ordinal": tx["ordinal"],
                "condition": tx["condition"],
            },
            "wrong admitted receipt",
        )
        ticket = Ticket(row["run"], tx["version"], tx["ordinal"], tx["goal"])
        d = tx["delivery"]
        seq = row["actions"][tx["ordinal"]]["checks"][-1]["seq"]
        live = prefix(row, tx)
        i = next(i for i, o in enumerate(live["readings"]) if o["seq"] == seq)
        deadline = next(r["end"] for r in live["reads"] if r["seq"] == seq)
        plan = [(arm, change) for arm in ARMS for change in CHANGES]
        for (arm, change), trial in zip(plan, case["trials"], strict=True):
            require(
                (trial["arm"], trial["change"]) == (arm, change), "wrong intervention"
            )
            schema = ARMS[arm]
            before = {**live}
            if schema:
                before.update(
                    format=schema, publication=True, publication_lifecycle=True
                )
            scores = validate(before, ticket, d["start"], publication_schema=schema)
            after = {**before, "readings": list(before["readings"])}
            observation = after["readings"][i] = dict(before["readings"][i])
            edit = alter(observation, deadline, change)
            require(
                trial["edit"] == edit
                and (edit is None or type(trial["edit"][1]) is type(edit[1])),
                "incorrect publication edit",
            )
            try:
                current = validate(
                    after,
                    ticket,
                    d["end"] if change == "after_candidate" else d["start"],
                    publication_schema=schema,
                )
            except Rejected as exc:
                require(
                    change != "after_candidate",
                    "post-candidate edit is independently invalid",
                )
                status = str(exc)
                computed = False
            else:
                require(current.equal(scores), "altered scores")
                status = (
                    "changed_publication"
                    if schema and change == "after_candidate"
                    else "committed"
                )
                computed = True
            committed = status == "committed"
            require(
                trial["result"] == status
                and trial["duplicate"] == "obsolete"
                and type(trial["tick_before"]) is int
                and type(trial["tick_after"]) is int
                and trial["tick_before"] == tick
                and trial["tick_after"] == tick + int(committed)
                and trial["session_replaced"] is committed
                and trial["state_changed"] is committed
                and type(trial["matrix_changed"]) is bool
                and type(trial["hidden_changed"]) is bool
                and (
                    committed
                    or not (trial["matrix_changed"] or trial["hidden_changed"])
                ),
                "inconsistent memory update",
            )
            for key in ("gate_logits", "candidate_logits"):
                if computed:
                    require(
                        type(trial[key]) is list and len(trial[key]) == len(d[key]),
                        "wrong control logits",
                    )
                    compare(trial[key], d[key], key)
                else:
                    require(
                        trial[key] is None, "rejected evidence invoked the candidate"
                    )


def counts(cases):
    return {
        arm: {
            change: dict(
                Counter(
                    result["result"]
                    for case in cases
                    for result in case["trials"]
                    if result["arm"] == arm and result["change"] == change
                )
            )
            for change in CHANGES
        }
        for arm in ARMS
    }
