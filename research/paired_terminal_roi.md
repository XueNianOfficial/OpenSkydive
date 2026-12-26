# Published paired bridge: ROI route and terminal/Reader drainage

Base: public main fec25de (contains paired research 2acd281). The three
already-published Relay/ROI candidate commits were selectively ported to
this isolated main-based branch before the real bridge tests. The fixtures
exercise actual BrowserLatest -> Passive -> ScheduledEyes -> Prediction,
and MeasuredPipeline for the pre-dispatch failure boundary. Only the
camera frames and Reader are injected; no browser or real desktop runs.

The real bridge confirms the route regression: targets 0.47 and 0.49
really select page and a tiny page-only change launches a second Reader
pass; target 0.50 selects its direct icon and a page-only change is cached.
These three controls passed before the new terminal patch.

Two additional defects reproduced before the patch (both with and without
a second, later Reader exception):
* With frame 2 physically encoding, an upstream capture fault immediately
  rejects a new consumer and pre-dispatch action call, but consumers already
  awaiting DuplexEyes.signal remain asleep beyond the fixture's 250 ms
  guard. They must learn of terminal acquisition independently of encoding.
* Cancelling the shutdown owner while the Reader is physically running
  ends the unshielded close immediately, before model reuse is safe.

The candidate passes terminal notifications from the real Passive wrapper
to DuplexEyes's reader and pacing signals. Existing Passive error/cause
semantics remain intact. It stops publication after close, drains pending
capture waits, and shares the already tested Relay shielded physical
worker drain. On repeated owner cancellation the physical worker must
finish first; the original cancellation is then raised with any worker
fault attached. Source ownership and action dispatch rules are unchanged.
Direct Studio Latest users retain the unwrapped original exception.

Controls also exercise healthy idle close while the source remains
available, duplicate/cancelled waiters, terminal listener cleanup, and
multiple consumers rejecting in-flight pre-boundary captures from a stale
generation until a real post-boundary encode appears. Existing priority
rate bounds, default-disabled strategy, and earlier Relay stale-action
regressions are retained.

The timeouts above are fixture guards, not measured system latency.
No model weights, accelerator, native UI, browser, screen capture, or
input is used. Cooperative shutdown cannot guarantee a deadline if a
native Reader never returns, and cannot recall already-dispatched input.
This is not a real hardware performance or trained model accuracy result.

Reproduce with CPU-only pytest:

`python -B -m pytest -q tests/test_paired_terminal_roi.py tests/test_duplex_roi_route_threshold.py tests/test_duplex_stream_priority.py tests/test_duplex_vision_scheduling.py tests/test_relay_shutdown.py tests/test_relay_upstream_liveness.py tests/test_relay.py tests/test_studio.py tests/test_paired_bridge.py tests/test_paired_audit.py tests/test_paired_protocol.py tests/test_fastdecode.py`
At this revision the twelve-file targeted run passed 177/177 (including
10 new real-bridge/Latest checks); an independent four-file Recall run
(planner binding, verified recall, protocol audit, receipt timing) passed
107/107. Static diff checks are performed separately; no GPU claim follows.