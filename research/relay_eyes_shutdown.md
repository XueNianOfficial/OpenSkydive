# Relay: capture waits versus physical Reader drain

Base: 902ff70, the preceding upstream-liveness candidate on the public
Relay base ccc925a. This follows the production Latest -> Eyes interface,
not a synthetic reimplementation of the scheduling loop.

Two independently reproducible shutdown problems:

* An ordinary stop after frame 1, when capture remains healthy but has no
  pending updated frame, blocks in Eyes.produce -> feed.get. The former
  close exceeded the test's 250 ms bound; a real stalled capture may consume
  the full get timeout instead of ending cleanly.
* A caller cancellation during Eyes.__aexit__ formerly propagated into the
  producer's to_thread await. The close task ended before the fake Reader's
  physical completion event, so the next episode could reuse a busy model.

The candidate separates the pending capture waiter from active inference.
Close cancels only the capture waiter, stops publication, and drains actual
Reader completion before returning (even after repeated owner cancellation).
The original caller cancellation is then re-raised; when the Reader also
fails, that failure is retained as the cause and on the worker. Capture
ownership is unchanged; the upstream context closes independently.

The dual-fault fixture additionally confirms every noncancelled consumer is
woken with the original capture fault while the Reader is held, the later
Reader fault remains observable, no old view is returned, and a new healthy
episode starts at its own first frame. It is not necessary to aggregate all
faults into one get() exception. Previously published upstream liveness and
old-cache action dispatch regressions are rerun here.

The synthetic 250 ms/50 ms limits are test guards, not measured desktop
latencies. No GPU, model weights, browser, screen capture, or input is used.
Awaiting a noncooperative Reader is deliberately unbounded; forced external
cancellation of the producer itself is outside this cooperative close API.
The extra feed-wait task's production latency has not been benchmarked.

Reproduce: `python -m pytest -q tests/test_relay_shutdown.py
tests/test_relay_upstream_liveness.py tests/test_relay.py tests/test_studio.py`
(on one line).