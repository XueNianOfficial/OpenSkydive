"""One subprocess, one owned Relay browser, two fixed memory sessions."""

from time import perf_counter_ns

import torch

from ..online import SEED
from ..online.publication_study import fingerprint
from ..online.run import consumer_contract, episode, order
from ..paired.audit import verify_observations
from ..paired.evidence import digest, new_run, require, write
from ..paired.publication import verify_publications
from ..recall.verified import ONLINE_PUBLICATION
from ..relay.environment import desktop
from ..transient.consumption_plan import imported
from . import plan, reader


def manifest(name, settings, files, models, check, startup_ns, edge):
    _, off, _ = plan.DESIGN[name]
    require(edge == settings["edge"] == plan.EDGE, "browser version changed")
    jobs = order(1, off)
    selected = plan.selection(name)
    require(fingerprint(jobs) == selected["layout_order"], "changed session order")
    return {
        "scope": plan.SCOPE,
        "seed": SEED,
        "pairs": 1,
        "offset": off,
        "comparison": True,
        "publication": True,
        "publication_lifecycle": True,
        "trace_receipt_contract": True,
        "close_in_reader": False,
        "order": jobs,
        "started_utc": plan.utc(),
        "edge": edge,
        "models": models.meta,
        "python": settings["python"],
        "packages": settings["packages"],
        "sources": files,
        "format": ONLINE_PUBLICATION,
        "receipt_publication_schema": ONLINE_PUBLICATION,
        "reader_partition": selected,
        "worker_check": check,
        "pool_and_check_ns": startup_ns,
        "config": fingerprint(settings),
    }


async def session(folder, desk, cdp, models, arm, worker, executor, contract, item):
    actor, adapter = reader.adapted(models, arm, worker, executor)
    try:
        result = await episode(
            folder,
            item,
            desk,
            cdp,
            actor,
            publication_contract=contract,
            reader_schedule=adapter,
        )
    finally:
        # Even a failed session keeps all completed grids for diagnosis.
        keys = adapter.dump(folder / "grids", item["run"])
    reader.measured(result, arm, keys)
    verify_observations(result, cpu=True)
    verify_publications(result, lifecycle=True)
    plan.cpu_only()
    return keys


async def run(name, pin):
    _, _, arm = plan.DESIGN[name]
    folder = new_run(name)
    grids = folder / "grids"
    grids.mkdir(exist_ok=False)
    settings, files, models = plan.prepare()
    worker = reader.worker_for(models)
    grid_index = {}
    start = perf_counter_ns()
    with reader.helpers() as executor:
        check = await reader.probe(worker, executor)
        startup_ns = perf_counter_ns() - start
        require(
            fingerprint({"settings": settings, "workers": check}) == pin,
            "unregistered input or worker preflight",
        )
        async with desktop() as (desk, cdp):
            meta = manifest(
                name,
                settings,
                files,
                models,
                check,
                startup_ns,
                desk.page.context.browser.version,
            )
            contract = consumer_contract(meta)
            write(folder / "manifest.json", meta)
            for item in meta["order"]:
                keys = await session(
                    folder, desk, cdp, models, arm, worker, executor, contract, item
                )
                grid_index[item["run"]] = keys
                print(name, item["run"], len(keys), "complete", flush=True)
        final = await reader.probe(worker, executor)
        require(final == check, "different worker state after page shutdown")
    plan.cpu_only()
    keys = {key for group in grid_index.values() for key in group}
    require(
        {p.name for p in grids.iterdir()}
        == {*(k + ".f32" for k in keys), *(s + ".json" for s in grid_index)}
        and all(digest(grids / (k + ".f32")) == k for k in keys)
        and (settings["revision"], files) == plan.check_sources()
        and set(imported()) <= files.keys(),
        "changed input, runtime or grid inventory",
    )
    write(
        folder / "postflight.json",
        {
            "sessions": len(grid_index),
            "torch_cuda_initialized": torch.cuda.is_initialized(),
            "ended_utc": plan.utc(),
            "worker_check": final,
            "grid_index": grid_index,
            "partition_imports": imported(),
        },
    )
    print(name, "exit", fingerprint(grid_index), flush=True)
