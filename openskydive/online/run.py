"""Collect live browser evidence and play the same admitted events to shadow policies."""

import argparse
import asyncio
import platform
import sys
import threading
from dataclasses import replace
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from time import perf_counter as now

import torch

from ..paired import ROOT
from ..paired.bridge import components
from ..paired.evidence import digest, new_run, require, write
from ..paired.publication import Publication
from ..paired.record import BrowserLatest, Journal
from ..recall import COMMANDS, Session
from ..recall.verified import ONLINE_PUBLICATION
from ..relay.environment import desktop
from ..studio.capture import browser_feed
from . import POLICIES, REVISING, SEED, schedule
from .actor import Actor
from .affinity import CLASSES, Schedule
from .models import cpu_models
from .placement import Placement


def consumer_contract(manifest):
    """Only the explicit, fixed selection may opt a run into receipt checks."""
    require(
        "trace_receipt_contract" not in manifest
        or manifest["trace_receipt_contract"] is True,
        "invalid receipt tracing flag",
    )
    require(
        not {
            "publication_schema",
            "publications",
            "publication_audit",
            "publication_audit_error",
        }.intersection(manifest),
        "unexpected paired evidence in online manifest",
    )
    if "receipt_publication_schema" not in manifest:
        require("format" not in manifest, "undeclared receipt schema")
        return None
    require(
        manifest.get("trace_receipt_contract") is True
        and manifest["receipt_publication_schema"]
        == manifest.get("format")
        == ONLINE_PUBLICATION
        and manifest.get("publication") is True
        and manifest.get("publication_lifecycle") is True,
        "invalid receipt publication selection",
    )
    return {
        key: manifest[key] for key in ("format", "publication", "publication_lifecycle")
    }


def order(pairs, offset, *, comparison=True):
    require(1 <= pairs <= 64 and 0 <= offset <= 100, "invalid session count or offset")
    return [
        schedule(i * 2 + side, comparison=comparison)
        for i in range(offset, offset + pairs)
        for side in (i % 2, 1 - i % 2)
    ]


def note(index):
    return f"项目进度{index:02d}完成"


def fault(condition):
    if condition in ("delay", "before_wait", "after_wait"):
        return "delay"
    if condition in ("refuse", "corrupt"):
        return condition
    return None


@torch.inference_mode()
def playback(row, nets):
    """Replay after the measured interval. Only Delta made the real clicks."""
    readings = {o["seq"]: o for o in row["readings"]}
    result = {}
    for kind in (*POLICIES, "terminal_only", "no_replacements"):
        # The last two ablations replay Delta with a changed admission decision.
        session = Session(nets.get(kind, nets["delta"]), readonly_idle=True)
        outputs = []
        for i, cmd in enumerate(row["commands"]):
            if cmd["purpose"] == "receipt":
                last = row["actions"][cmd["ordinal"]]["checks"][-1]
                accept = (
                    last["verdict"] == "accept"
                    if kind == "terminal_only"
                    else kind != "no_replacements" and cmd["committed"]
                )
                if not accept:
                    continue
            source = readings[cmd["seq"]]["source"]
            scores = torch.tensor(readings[source]["scores"])
            start = now()
            pred = session.advance(scores, COMMANDS[cmd["event"]])
            elapsed = round((now() - start) * 1000, 6)
            outputs.append(
                {
                    "index": i,
                    "ms": elapsed,
                    "proposal": int(pred.argmax()),
                    "logits": pred.tolist(),
                }
            )
        result[kind] = outputs
    return result


async def drive(actor, desk, item):
    """Only this harness may arrange stimuli or log simulator outcomes for scoring."""
    j = actor.j
    j.stimuli = []
    j.outcomes = []

    async def focus(app, page=0):
        start = j.at()
        desk.scene = replace(
            desk.scene,
            window=app,
            page=page,
            status="ready",
            note=desk.notes.get(app, ""),
            tick=desk.scene.tick + 1,
        )
        await desk.draw()
        j.stimuli.append({"start": start, "ack": j.at(), "app": app, "page": page})

    async def observe(app, purpose, page=0):
        actor.submit(purpose)
        await focus(app, page)
        return await actor.eyes.get(now())

    for app, event, purpose in (
        (item["work"], 1, "init_work"),
        (item["backup"], 2, "init_backup"),
        (item["work"], 3, "init_active"),
    ):
        obs = await observe(app, purpose)
        actor.command(obs, event, purpose)

    async def query(event, selected, **kwargs):
        pos, prev = len(desk.log), len(desk.opens)
        q = await actor.query(event, selected, **kwargs)
        await desk.settle()
        return {
            "index": len(j.queries) - 1,
            "events": desk.log[pos:],
            "opens": desk.opens[prev:],
            "window": desk.scene.window,
            "settled": j.at(),
            "action_end": q["action_end"],
        }

    for k, job in enumerate(item["jobs"]):
        app, role, condition = (job[key] for key in ("foreground", "role", "condition"))
        # Reset the visible page at the start of each job. A previous correct
        # backup click must not identify the bookmark through the page number.
        obs = await observe(app, "save_while_paused", k % 2)
        actor.command(obs, 5, "pause")
        actor.command(obs, 3 + role, "select")
        if error := fault(condition):
            desk.faults["save"] = error
        pos, prev = len(desk.log), len(desk.saves)
        await actor.save(obs, role, note(k), condition)
        await desk.settle()
        entry = {
            "index": k,
            "events": desk.log[pos:],
            "saves": desk.saves[prev:],
            "window": desk.scene.window,
            "settled": j.at(),
            "queries": [],
        }
        j.outcomes.append(entry)
        selected = role ^ int(condition in REVISING)
        switch = condition == "after_wait"

        async def displace(index=k):
            # A second outside focus change also flips the launcher page.
            await focus(
                item["jobs"][(index + 1) % len(item["jobs"])]["foreground"],
                1 - index % 2,
            )

        entry["queries"].append(
            await query(
                6,
                selected,
                switch=switch,
                displace=displace if condition == "at_receipt" else None,
            )
        )
        selected ^= int(switch)
        entry["queries"].append(await query(4 - selected, 1 - selected))
    j.requests[-1]["end"] = j.end = j.at()
    j.ticks = actor.memory.session.tick


async def episode(
    folder,
    item,
    desk,
    cdp,
    models,
    *,
    close_in_reader=False,
    publication_contract=None,
    placement=None,
    reader_schedule=None,
):
    await desk.reset(item["seed"], item["flipped"])
    j = Journal()
    source = BrowserLatest(browser_feed(cdp).acquire, j)
    spans = []
    loop = asyncio.get_running_loop()
    armed = threading.Event()
    staged = asyncio.Event()
    release = threading.Event()
    initial = None

    def begin(*_):
        nonlocal initial
        if placement is not None:
            initial = placement.current()
        spans.append({"start": j.at()})

    def end(*_):
        spans[-1]["end"] = j.at()
        if placement is not None:
            spans[-1].update(placement.endpoints(initial))
        if armed.is_set() and spans[-1]["start"] >= j.close_probe["armed"]:
            # Pause once after the real Reader forward, before see() returns.
            # Only the measured session's final, extra inference is eligible.
            armed.clear()
            j.close_probe["forward_at"] = spans[-1]["end"]
            loop.call_soon_threadsafe(staged.set)
            if not release.wait(4):
                raise TimeoutError("Reader shutdown barrier not released")
            j.close_probe["released_at"] = j.at()

    reader = models.vision.reader
    try:
        vision = (
            models.vision
            if reader_schedule is None
            else reader_schedule.wrap(models.vision, j)
        )
        with reader.register_forward_pre_hook(begin), reader.register_forward_hook(end):
            async with source:
                _, eyes = components("paced", source, vision, j)
                eyes.signal = Publication(eyes, lifecycle=True)
                async with eyes:
                    actor = Actor(
                        item["run"],
                        eyes,
                        desk.dispatch,
                        models,
                        publication_contract=publication_contract,
                    )
                    await drive(actor, desk, item)
                    if close_in_reader:
                        j.close_probe = {"armed": j.at()}
                        armed.set()
                        eyes.request_fresh()
                        try:
                            await asyncio.wait_for(staged.wait(), 2)
                        finally:
                            armed.clear()
                            # No yield between scheduling release and __aexit__.
                            # The producer first marks itself closing, then drains.
                            loop.call_soon(release.set)
                eyes.signal.finish()
        require(not torch.cuda.is_initialized(), "unexpected CUDA context")
        row = {
            "schedule": item,
            "mode": "paced",
            **j.dump(folder),
            "producer": {
                "target_roi": eyes.priority_roi_encodes,
                "watchdog": eyes.priority_watchdog_encodes,
            },
            "timings": {"cpu_reader": spans},
            "received": desk.log,
            "saved": desk.saves,
            "notes": desk.notes,
            "opens": desk.opens,
        }
        row["shadow"] = playback(row, models.nets)
        write(folder / (item["run"] + ".json"), row)
        return row
    except Exception as exc:
        write(
            folder / (item["run"] + ".error.json"),
            {
                "schedule": item,
                "exception": f"{type(exc).__name__}: {exc}",
                "received": desk.log,
                "timings": {"cpu_reader": spans},
                **j.dump(folder),
            },
        )
        raise


def sources(*, extended=False):
    paths = [
        p
        for module in (
            "online",
            "recall",
            "relay",
            "duplex",
            "paired",
            "studio",
            "continuum",
        )
        for p in (ROOT / "openskydive" / module).glob("*.py")
    ]
    if extended:
        paths.append(ROOT / "openskydive/__init__.py")
        for name in ("atlas", "fastdecode", "motor"):
            paths.extend((ROOT / "openskydive" / name).glob("*.py"))
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(paths)}


def imported_sources():
    """Check delayed imports as well as the collector invoked with python -m."""
    return sorted(
        {
            Path(m.__file__).resolve().relative_to(ROOT).as_posix()
            for key, m in sys.modules.copy().items()
            if (key == "openskydive" or key.startswith("openskydive."))
            and getattr(m, "__file__", None)
        }
        | {"openskydive/online/run.py"}
    )


async def run(
    name,
    pairs,
    offset,
    *,
    comparison=True,
    close_in_reader=False,
    verify_publication=False,
    cpu_placement=False,
    reader_schedule=None,
):
    require(
        type(verify_publication) is bool and type(cpu_placement) is bool,
        "invalid consumer or CPU sampling option",
    )
    require(
        reader_schedule is None
        or (
            reader_schedule in CLASSES
            and cpu_placement
            and verify_publication
            and comparison is True
            and close_in_reader is False
            and pairs == 1
        ),
        "Reader scheduling requires one paired, sampled, explicit natural-shutdown batch",
    )
    jobs = order(pairs, offset, comparison=comparison)
    folder = new_run(name)
    torch.set_num_threads(1)
    models = cpu_models()
    placement = None
    scope = None
    if cpu_placement:
        try:
            placement = Placement()
        except Exception as exc:
            # No manifest exists yet. Leave a minimal local stage marker; the
            # supervising process independently retains stderr and exit status.
            write(
                folder / "placement.error.json",
                {"stage": "reader_placement_init", "exception": type(exc).__name__},
            )
            raise
    if reader_schedule is not None:
        try:
            scope = Schedule(placement, reader_schedule)
            scope.manifest()
        except Exception as exc:
            write(
                folder / "affinity.error.json",
                {"stage": "reader_affinity_init", "exception": type(exc).__name__},
            )
            raise
    async with desktop() as (desk, cdp):
        manifest = {
            "scope": "isolated_headless_edge_cpu_reader_effect_receipt_live_delta",
            "seed": SEED,
            "pairs": pairs,
            "offset": offset,
            "comparison": comparison,
            "publication": True,
            "publication_lifecycle": True,
            "trace_receipt_contract": True,
            "close_in_reader": close_in_reader,
            "order": jobs,
            "started_utc": datetime.now(UTC).isoformat(),
            "edge": desk.page.context.browser.version,
            "models": models.meta,
            "python": platform.python_version(),
            "packages": {k: version(k) for k in ("torch", "playwright", "numpy")},
            "sources": sources(extended=scope is not None),
        }
        if verify_publication:
            manifest.update(
                format=ONLINE_PUBLICATION, receipt_publication_schema=ONLINE_PUBLICATION
            )
        if placement is not None:
            manifest["reader_placement"] = placement.manifest()
        if scope is not None:
            manifest["reader_affinity"] = scope.manifest()
        contract = consumer_contract(manifest)
        write(folder / "manifest.json", manifest)
        for item in jobs:
            row = await episode(
                folder,
                item,
                desk,
                cdp,
                models,
                close_in_reader=close_in_reader,
                publication_contract=contract,
                placement=placement,
                reader_schedule=scope,
            )
            print(
                item["run"],
                round(row["end"], 2),
                "ms",
                len(row["captures"]),
                "captures",
                {
                    tx["condition"]: tx["delivery"]["result"]
                    if tx["delivery"]
                    else "blocked"
                    for tx in row["transactions"]
                },
                flush=True,
            )
    extra = {}
    if scope is not None:
        imported = imported_sources()
        require(
            set(imported) <= manifest["sources"].keys()
            and manifest["sources"] == sources(extended=True),
            "unlisted or changed source",
        )
        extra = {"imported_sources": imported}
    write(
        folder / "postflight.json",
        {
            "sessions": len(jobs),
            "torch_cuda_initialized": torch.cuda.is_initialized(),
            "ended_utc": datetime.now(UTC).isoformat(),
            **extra,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("id")
    parser.add_argument("--pairs", type=int, default=1)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument(
        "--verify-publication",
        action="store_true",
        help="Validate live publication evidence when consuming save receipts",
    )
    parser.add_argument(
        "--cpu-placement",
        action="store_true",
        help="Record Windows CPU efficiency classes around each Reader forward",
    )
    parser.add_argument(
        "--reader-schedule",
        choices=tuple(CLASSES),
        help="Restrict only the Reader worker during forward (A unchanged, H class 1, L class 0)",
    )
    parser.add_argument(
        "--close-in-reader",
        action="store_true",
        help="after the last job, hold a Reader forward at return while shutting down",
    )
    parser.add_argument(
        "--original-smoke",
        action="store_true",
        help="repeat the original ten-condition pilot without comparison injection",
    )
    args = parser.parse_args()
    asyncio.run(
        run(
            args.id,
            args.pairs,
            args.offset,
            comparison=not args.original_smoke,
            close_in_reader=args.close_in_reader,
            verify_publication=args.verify_publication,
            cpu_placement=args.cpu_placement,
            reader_schedule=args.reader_schedule,
        )
    )
