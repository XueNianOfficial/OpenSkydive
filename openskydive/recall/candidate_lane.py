"""Event-loop owned staging lane: one live CPU receipt job and one replaceable waiter."""

import asyncio


class CandidateLane:
    """No unbounded queue of obsolete model calls. The active thread is not preemptible."""

    def __init__(self):
        self.active = None
        self.waiter = None
        self.closed = False

    @property
    def busy(self):
        return self.active is not None and not self.active.done()

    def invalidate(self):
        if self.waiter is not None and not self.waiter.done():
            self.waiter.set_result(None)

    async def wait_turn(self):
        if self.closed:
            return False
        if not self.busy:
            return True
        changed = asyncio.get_running_loop().create_future()
        self.waiter = changed
        try:
            # Neither cancellation nor supersession may cancel the live thread's task.
            await asyncio.wait((self.active, changed), return_when=asyncio.FIRST_COMPLETED)
            return not changed.done() and not self.closed
        finally:
            if self.waiter is changed:
                self.waiter = None
            changed.cancel()

    def _finished(self, task):
        if self.active is task:
            self.active = None
        # A caller may already have cancelled; retrieve abandoned exceptions.
        if not task.cancelled():
            task.exception()

    async def run(self, callback, *args):
        # wait_turn + validation + run contain no suspension after acquiring the turn.
        if self.closed or self.busy:
            raise RuntimeError("receipt staging lane unavailable")
        active = asyncio.create_task(asyncio.to_thread(callback, *args))
        self.active = active
        active.add_done_callback(self._finished)
        return await asyncio.shield(active)

    async def close(self):
        """Drain the active job before propagating cancellation or worker failure.

        If both occur, preserve the first close cancellation and chain the job's
        failure as its cause. A later close need not replay a completed failure.
        """
        self.closed = True
        self.invalidate()
        active = self.active  # _finished can clear the slot while close is waiting.
        if active is None:
            return
        cancelled = None
        while not active.done():
            try:
                # Cancelling asyncio.wait leaves the actual to_thread task alive.
                await asyncio.wait((active,))
            except asyncio.CancelledError as exc:
                if cancelled is None:
                    cancelled = exc
        try:
            active.result()
        except BaseException as exc:
            if cancelled is not None:
                raise cancelled from exc
            raise
        if cancelled is not None:
            raise cancelled
