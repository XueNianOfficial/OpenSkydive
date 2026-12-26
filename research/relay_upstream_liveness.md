# Relay: capture failure while the Reader is in flight

Base: `ccc925a` (the public Relay integration branch). This is a CPU
fault-propagation experiment, not an inference-speed or desktop result.

There are two independent producers: `studio.capture.Latest` acquires frames
and `relay.streams.Eyes` encodes them. Checking only `Eyes.worker.done()`
does not protect an eligible cached observation if acquisition has already
failed but an encode is still running. Even checking `Latest.get` first is
insufficient while the encoder has not yet requested another frame.

The fixture emits source frames 1 and 2, waits until the Reader is blocked
inside encoding 2, and then fails the source. On the base, an ordinary
source reader and a continuous vision reader both return an older cached
value instead of reporting the fault. In the candidate:

* `Latest.get` checks terminal state before cache eligibility. Healthy
  sequence and source-start barriers are unchanged.
* The production source notifies existing vision readers on closure/fault.
  A waiting vision reader does not wait for the in-flight encode to finish.
  An unrestricted reader, and an action consumer asking for its first
  observation, also receive the original exception.
* The encode may finish and drain normally, but cannot publish its result
  after the source fails. No extra capture, inference, input, polling timer
  or per-frame task is introduced. A get-only custom feed without the new
  terminal notification contract retains its prior behavior.

Reproduce using `python -m pytest -q tests/test_relay_upstream_liveness.py
tests/test_relay.py tests/test_studio.py` (one command). The fixtures use a
queue of arrays, a gated Reader, and a mock CDP session. No browser, model,
desktop, or CUDA was run. This checks an observation-consumption boundary;
it cannot recall input already dispatched before the fault, nor substitute
for a final liveness check in an independently queued input writer.
