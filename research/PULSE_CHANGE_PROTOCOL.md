# Can a changed position identify a fresh observation?

Freeze this follow-up on local review `bba4ea8e23d492edc81f85ef49a002a4d182ec3c`
(public main `970cb2646b5db50689b1e883fd9a8be01f08d599`).
The earlier [source-pair replay](PULSE_SOURCE_PAIRS.en.md) and its outcomes are
known. This is an exploratory historical analysis plus synthetic falsification.
The public discussion on repeated **source IDs** describes a different filter.
Here even a new direct encoding can repeat a location. No input authorization,
new model run, native action or default change.

## Online contract

Read a request once from its actual first C observation. No warmup reconstruction.
Each input is an integer decision completion time in ns (the observed decision's
`at` field) and the earlier Read projection (sequence, original source,
generation, cache bit, goal, decision kind and optional integer coordinates).
No ACK, window, exposure, score, arm, layout, pixels, digest, prior truth, future
observations or missing subscription tail. Ignore absolute time except for
differences. Validate increasing delivery sequence, nondecreasing decision time
and coherent cache identity. Requests start cold. A source may be cached even
if this subscriber never saw its original encoding.

- direct emits every uncached open with source equal to delivery.
- change emits the first such open and a new one if the previous emitted
  (generation, goal, x, y) no longer matches. A non-open or any disagreement
  invalidates the prior key, even when seen in cache. Cached reads can never
  emit, seed or advance a clock. No support survives invalidation.
- renew behaves like change and also emits an identical direct observation
  at least 32,000,000 ns after its most recent emission. This interval inherits
  the 32 ms evidence lifetime from the synthetic study as a fixed probe.
  It measures time between outputs, not the age of the original image.
  Repeated but suppressed observations never extend this interval.

## Public panel

Process every delivery before scoring, including those outside the windows.
Project exactly 120 C requests from both pinned public archives. Preserve all
direct decisions and the selected IDs in each arm. Compare whole streams and
three deletion controls. Number observed direct opens from zero per request.
In thin0, thin1 and thin2 respectively discard direct opens whose index mod 3
equals the suffix and all cache deliveries for that source. Leave an initial
unseen-source cache untouched. Never alter IDs or clocks, generate replacement
reads, or assume that backpressure would preserve this timing. These controls
represent lost evidence downstream of the subscriber. No independent trials
are added by the controls.

Use the same eight windows per request, original integer clock boundaries and
strict source plus delivery checks as source_pairs. Score the first retained
decision by completion time in [ack,until). Count strict, aligned but non-strict,
wrong and absent. Count timely only for strict completion <30 ms from ACK.
Record all first-label transitions, timely gains/losses, suppressed first errors
and added absences. Reconcile whole/direct with the original single result.
Separate dataset, arm and nominal duration. Report counts by historical layout.
Do not use an eventual correct decision to repair a wrong first choice.

## Synthetic returns

Use source_scene 32 historical layouts and the 32 new band-study layouts.
Generate a small paired counterexample for each layout using the actual A/B
glyphs, status checks and direct observations. Place A at its original centre
or exchange its position with B. First observe the original A at 0 ms, cache at
4 ms. Use direct observations at 12, 24, 36, 48, 60 ms and a cache 4 ms after
each. A moves at 8 ms in move and excursion, returns at 20 ms only in excursion.
Steady never moves. Paired loss removes source 2 at 12 ms and its cache.
At 20 ms a renewed request for A either produces an observable generation
increment or gives the filter no signal. No reset on an invisible boundary.
Keep cold traces and require scoring only after the stream has been read.
Use captures 5 ms before each direct decision (first at −5), original source
IDs for caches, no action. A missed excursion and steady can have identical
observations. Compare first results in [20,52) and strict <30 ms after 20.
Do not attribute this artificial timing to the public trace. The semantic
ground truth changes at 8 and 20 ms, so use the actual capture at +19 ms
for the decision at +24 ms. Treat pre-boundary captures with the correct
location as aligned but non-strict, even with an updated command ID.

## Decision

No recommendation if any public group retains a first error, loses a strict
or timely first success relative to direct, or if a viable request can be
silenced until the end. Count gains and losses separately even when net
counts improve. Keep all controls and negative cases. Two alternating
positions in a known historical panel cannot establish general validity.
No claim about unobserved physical display, dispatch, verification or completion.

### Pre-run correction on causal timing

Before reading any new results, align the synthetic loss with the capture clock.
The 12 ms decision saw +7 ms and cannot expose the [8,20) excursion. It is the
24 ms decision that saw +19 ms. Remove that third observation and its cache
for the loss control, retaining all other observations. Interleave sequence
numbers as direct 1,3,5,7,9,11 and cache 2,4,6,8,10,12. The lost direct source
is therefore ID 5. A visible renewal is a new decision-side command identifier
as of 20 ms. It does not certify the capture. No change to the public panel.
