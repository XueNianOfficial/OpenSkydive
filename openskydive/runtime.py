"""Asynchronous replay on CPU features. This module never drives a real desktop."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from threading import RLock
import torch
from .policy import POINT, WAIT, CANCEL
from .scene import NO_POINTER


@dataclass(frozen=True)
class Proposal:
    revision: int
    frame: int
    action: int
    slot: int


class Session:
    """Single frame producer, independent input and stop, one slow worker.

    Supersede queued work rather than delaying new commands. On the same
    instruction keep sequential slow updates, skipping frames when busy.
    """
    def __init__(self, model):
        if model.initial(1).device.type != 'cpu':
            raise ValueError('CPU replay only. CUDA streams require separate synchronization.')
        self.model = model.eval()
        self.lock = RLock()
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.state = model.initial(1)
        self.pointer = NO_POINTER
        self.revision = self.frame = self.committed = 0
        self.pending = self.job = None
        self.job_revision = -1
        self.stopped = False

    def instruct(self, embedding):
        with self.lock:
            if self.stopped:
                raise RuntimeError('Session is stopped')
            self.revision += 1
            self.pending = embedding.detach().clone().view(1, -1)

    def stop(self):
        with self.lock:
            self.stopped = True
            self.revision += 1
            self.pending = None
            if self.job:
                self.job.cancel()

    @torch.no_grad()
    def _update(self, revision, obs):
        state, _ = self.model.slow(obs)
        with self.lock:
            if self.stopped or self.revision != revision:
                return False
            self.state = state
            self.pending = None
            return True

    @torch.no_grad()
    def propose(self, screen):
        with self.lock:
            if self.stopped:
                raise RuntimeError('Session is stopped')
            self.frame += 1
            rev, frame = self.revision, self.frame
            if rev == 0:
                return Proposal(rev, frame, WAIT, -1)
            if self.job and self.job.done() and not self.job.cancelled():
                self.job.result()
            event = self.pending is not None
            text = self.pending if event else self.state.new_zeros(1, self.model.text_dim)
            state, pointer = self.state, self.pointer
        obs = self.model.observe(screen[None], text, torch.tensor([event]),
                                 state, torch.tensor([pointer]))
        with self.lock:
            if self.stopped or rev != self.revision or frame != self.frame:
                return Proposal(rev, frame, WAIT, -1)
            if self.state is state and (not self.job or self.job.done() or self.job_revision != rev):
                if self.job:
                    self.job.cancel()
                self.job_revision = rev
                self.job = self.worker.submit(self._update, rev, obs)
        action, location = self.model.fast(obs)
        return Proposal(rev, frame, action.argmax(-1).item(), location.argmax(-1).item())

    def commit(self, proposal):
        with self.lock:
            if (self.stopped or proposal.revision != self.revision
                    or proposal.frame != self.frame or proposal.frame <= self.committed):
                return False
            self.committed = proposal.frame
            if proposal.action == POINT:
                self.pointer = proposal.slot
            elif proposal.action == CANCEL:
                self.stop()
            return True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.stop()
        self.worker.shutdown(wait=True, cancel_futures=True)
