"""One fresh process, one owned Relay session. Called only inside a supervised Job."""

import asyncio
import os
import platform
import sys
import traceback
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns as now

import cv2
import torch

from ..online.models import cpu_models
from ..relay.environment import desktop
from . import ADDENDUM, DESIGN, FORMAT, require
from .actor import StudyActor
from .authority import Mailbox
from .drive import Driver
from .eyes import StudyEyes, StudyJournal, observe_submissions
from .ledger import Ledger
from .observe import Captures, Hooks, drawings
from .page import RecordedDesk
from .plan import ROOT, layout_at, plan, schedule, sessions
from .store import Store, digest, fingerprint, write


def settings():
    require(
        sys.platform == "win32"
        and sys.version_info[:2] == (3, 12)
        and Path.cwd().resolve() == ROOT
        and torch.get_num_threads() == 1
        and os.getenv("CUDA_VISIBLE_DEVICES") == ""
        and not torch.cuda.is_initialized()
        and os.getenv("MKL_NUM_THREADS") == os.getenv("OMP_NUM_THREADS") == "1"
        and os.getenv("HF_HUB_OFFLINE") == "1"
        and cv2.getNumThreads() == 32,
        "unexpected host, threads or device",
    )
    return {
        "python": platform.python_version(),
        "opencv": cv2.__version__,
        "packages": {p: version(p) for p in ("torch", "numpy", "pillow", "playwright")},
        "font": digest(Path(os.environ["WINDIR"]) / "Fonts" / "msyh.ttc"),
        "torch_threads": torch.get_num_threads(),
        "opencv_threads": cv2.getNumThreads(),
        "cuda_initialized": torch.cuda.is_initialized(),
    }


def load_models(spec):
    models = cpu_models()
    require(fingerprint(models.meta) == spec["models"], "different model bundle")
    for module in (
        models.vision.reader,
        models.vision.effect,
        models.vision.receipt,
        models.nets["delta"],
        models.nets["gate"],
    ):
        require(
            not module.training
            and all(
                t.device.type == "cpu" and t.dtype == torch.float32
                for t in module.parameters()
            ),
            "unexpected model device, precision or mode",
        )
    return models


class Trial:
    def __init__(self, folder, ticket):
        self.folder, self.ticket = folder, ticket
        self.spec = plan()
        self.session = tuple(sessions(self.spec))[ticket["index"]]
        self.name = self.session[0] + self.session[3]
        require(self.name == folder.name == ticket["name"], "wrong session")
        self.layout = layout_at(self.spec, self.session[2])
        self.agenda, _ = schedule(self.spec, self.session)
        self.ledger = Ledger(Mailbox())
        self.j = StudyJournal()
        self.desk = self.driver = self.grabs = self.hooks = None
        self.data = {
            "format": FORMAT,
            "protocol": DESIGN,
            "addendum": ADDENDUM,
            "ticket": fingerprint(ticket),
            "session": self.session,
            "name": self.name,
            "ready": False,
            "stages": [],
            "complete": False,
        }

    def stage(self, name):
        self.data["stages"].append([name, now()])

    def announce(self, t0):
        # The supervisor reads once the complete file is visible. No feedback.
        temp = self.folder / "clock.pending"
        write(
            temp,
            {
                "t0": t0,
                "name": self.name,
                "ticket": self.data["ticket"],
                "pid": os.getpid(),
                "parent": os.getppid(),
                "runtime": self.ticket["runtime"],
            },
        )
        temp.rename(self.folder / "clock.json")

    async def run(self):
        observe_submissions()
        self.data["settings"] = settings()
        self.stage("loading")
        models = load_models(self.spec)
        self.data["models"] = models.meta
        self.stage("loaded")
        self.hooks = Hooks(models, self.ledger, self.j)
        self.data["schedule"] = self.hooks.settings
        with self.hooks.installed() as vision:
            self.stage("launch")
            async with desktop(show=False) as (base, cdp):
                self.stage("page")
                self.data["edge"] = base.page.context.browser.version
                require(
                    self.data["edge"] == self.ticket["edge"], "browser version changed"
                )
                desk = self.desk = RecordedDesk(base.page, self.j, self.ledger)
                await desk.install(self.layout["seed"], self.layout["flipped"])
                try:
                    self.grabs = Captures(cdp, self.j, now)
                    async with self.grabs.source as source:
                        eyes = StudyEyes(
                            source, vision, self.j, self.ledger, self.session[3]
                        )
                        actor = StudyActor(self.name, eyes, desk.dispatch, models)
                        self.driver = Driver(actor, desk)
                        async with eyes:
                            self.stage("continuous")
                            await self.driver.initialize(self.spec, self.session[2])
                            self.data["ready"] = True
                            await self.driver.run(
                                self.agenda, self.spec["lead_ms"], self.announce
                            )
                        eyes.signal.finish()
                        self.stage("reader_drained")
                    self.stage("capture_drained")
                    require(not source.worker.cancelled(), "capture aborted on close")
                finally:
                    self.ledger.inbox.stop()
                    await desk.settle()
                    await desk.seal()
                    self.stage("sealed_page")
            self.stage("browser_closed")
        require(settings() == self.data["settings"], "changed CPU settings")
        self.data["complete"] = True

    def save(self):
        """Finalize after all workers, including the default executor, have drained."""
        data = self.data
        data.update(
            events=self.ledger.events,
            calls=self.ledger.calls,
            entries=self.ledger.entries,
            journal={
                k: v for k, v in vars(self.j).items() if k not in ("frames", "origin")
            },
            page=self.desk.records if self.desk else None,
            trusted=self.desk.received if self.desk else None,
        )
        if self.driver:
            data["t0"] = self.driver.t0
            if self.driver.sender:
                data["deliveries"] = [
                    {**asdict(arrival), "notified": notified}
                    for arrival, notified in self.driver.sender.deliveries
                ]
        write(self.folder / "events.json", data)
        store = Store(self.folder)
        raw = {}
        try:
            if self.grabs:
                raw["captures"] = self.grabs.save(store)
            if self.hooks:
                raw["models"] = self.hooks.save(store)
            if self.desk:
                raw["draws"] = drawings(self.desk, store)
        finally:
            write(self.folder / "evidence.json", {**raw, "inventory": store.inventory})
        return {
            key: digest(self.folder / key)
            for key in ("events.json", "evidence.json", "clock.json")
            if (self.folder / key).is_file()
        }


def collect(folder, ticket):
    """A started directory is consumed even if imports, setup or collection fail."""
    write(folder / "started.json", {"ticket": fingerprint(ticket), "at": now()})
    trial = Trial(folder, ticket)
    try:
        asyncio.run(trial.run())
    except BaseException as exc:
        trial.data["failure"] = {
            "type": type(exc).__name__,
            "trace": traceback.format_exc(),
        }
        raise
    finally:
        files = trial.save()
        write(
            folder / "sealed.json",
            {
                "files": files,
                "at": now(),
                "complete": trial.data["complete"],
                "ticket": fingerprint(ticket),
                "cuda_initialized": torch.cuda.is_initialized(),
            },
        )
