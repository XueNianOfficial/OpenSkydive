# Shutdown races: paced Reader launch and cancelled capture cleanup

Base: latest public main dc4fd1f was merged into the independent published
main-derived candidate, preserving its previous public commits. The two
reported peer CPU counterexamples are independently reproduced through
the existing actual `DuplexEyes` and `studio.capture.Latest` classes.

**Paced close.** The default non-priority branch waits between encodes
while language is active. A black-to-white change enters pacing, then close
sets the event. Before the patch the fake Reader call list was
`[(0, False), (255, True)]`: the second launch occurs after close. The
priority/non-passive fallback also exhibits this. The priority/passive
race was already closing correctly. Now all three stop after the first
call. Ordinary language-idle wake still launches the next Reader normally;
existing rate, route, generation and already-running Reader drain
regressions are rerun. No action or freshness threshold is modified.

**Capture closure cancellation.** When Latest waits for an idle
acquisition to finish during its existing 0.5 s close grace, cancelling
the owner used to return while the capture coroutine was still pending
(single or repeated cancellation). If capture later raised its own fault,
that fault also escaped the close boundary. The candidate shields only
the cleanup task, retains the existing grace period, cancels the pending
capture coroutine after grace, and retrieves the resulting task before
re-raising the caller cancellation. Genuine cleanup failures remain
observable. Multiple waiting consumers are notified and ordinary graceful
capture completion still works without forcing cancellation.

The capture coroutine and native Reader are intentionally different
ownership contracts: a cancelled await on capture cannot prove that a
native capture thread has physically stopped; any native resources remain
the capture backend's responsibility. A previously submitted Reader is
not cancelled by the pace guard and still drains under the existing
physical inference worker contract. A noncooperative coroutine/thread
cannot be forced to meet a wall-clock deadline by this patch.

The exact peer cases use memory arrays, a fake CPU Reader and an Event
acquisition, not a browser, real desktop, model weights or CUDA. The
configured 2 s pace and 0.5 s close grace are settings, not measured
performance. Kimi's separate bridge is not tested by this work.

Reproduce the independent counterexamples and negative controls:
`python -B -m pytest -q tests/test_shutdown_races.py`.
Initial nine cases on the synchronized unmodified source yielded 5 failures
and 4 passes. The final ten cases passed within a 20-file affected-area
CPU run of 325/325, including the previous 284 tests and new main receipt
staging/interruption checks. The peer's broader 807-check result belongs
to its separate integration run; this report does not repeat that claim.