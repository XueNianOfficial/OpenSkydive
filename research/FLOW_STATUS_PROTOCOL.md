# Flow · Returning to a cached target with a visible status check

Local protocol for the follow-up to [the first source study](FLOW_SOURCE.en.md).
Baseline `c7dd6eb98b8ff3f5ea768bb5032ccd5828fa4de7`. The earlier result and
its failure modes are known. This is a new controlled synthetic experiment.
The original decisions, criteria and archive stay unchanged.

## Fixed before evaluation

1. Use the previous 32 historical layouts. Draw 32 new layouts using
   `Random(140000000+i)`, jitter each coordinate by a uniform integer in
   [−4,4] on the Cartesian product of x=(150,180,210) and y=(30,72,114)
   in that order, and sample four without replacement. Check that no complete
   layout matches either prior stratum. Reuse the first study's clock
   generator with input 25000+i, i=0..31. Old/new use identical schedules.
2. Each episode contains the same kind of binding, interrupt, revision, nested
   interrupt and two returns. Keep stable, immediate move, covered, duplicate,
   always absent, visibly disabled, delayed move and invisible disablement
   (twin) from the previous experiment. At each return independently, draw
   a disabled duration uniformly from (12,20,32,40,56) ms and a delayed move
   time uniformly in [8,36] ms using `Random(811000+i)`, duration then
   motion, first return then second. Use the same duration for twin.
   Other interventions keep their earlier boundaries. Add a visibly disabled
   condition in which the status stripe alone is masked grey for that duration.
   The target is not actionable then. This is an explicit missing-information
   control. Twin has the same pixels as stable throughout. Report it separately.
3. Fully cross the loss of the first 0, 1, 2 or 3 sources at **each** return
   with normal delivery, delay alone, replay alone and delay plus replay.
   Delay adds 31 ms to every fifth fast read. Replay repeats every seventh
   fast read 41 ms after its first delivery. Count from one before losses.
   One original ID never yields a second independent observation. Compare
   replay-on and replay-off decisions by source and time, not row number.
4. Readers know only the raster and closed glyph set. All arms pay the same
   simulated 2 ms extra on every fast result, including the sham that computes
   the status test and ignores it. There is no implied hardware speedup.
   For every detected fast glyph, examine only the 22 pixels of the familiar
   stripe at its predicted position in **that same frame**. An enabled
   mark requires every green channel to exceed red by at least 32 and
   green to exceed 128. Unknown or negative status removes the hit.
   The slow reader is unchanged. The policy sees only hits, channel, source
   ID and start, arrival time and chronologically released commands. Never pass
   target annotations, intervention type, drop counts, clock schedules,
   simulator status, ACK or future callback data to memory.
5. Primary pair is `sham` (original linked memory with the delayed fast
   glyphs) against `status` (same memory and timing with the marker).
   Report `instant` (first eligible status-aware fast reading, no slow
   anchor), `reset` (status-aware, slow anchor also post-command),
   and `slow` alone. Keep the previous inclusive 64/32/24 ms limits.
   A return carries no target. Every arm locks its first proposal, including
   incorrect ones. Preserve abstention and cancellation.
6. Dispatch would occur at proposal +8 ms unless preempted at or before
   that instant. Two additional diagnostics operate only on status's first
   proposal. Veto if a later delivered fast or slow observation of a strictly
   newer source, available by dispatch, is missing, ambiguous or inconsistent.
   Require rejects those same conflicts and also cancels without a newer
   agreeing source. Check all available sources in the interval, including
   the dispatch tick. No replacement or retry. These two variants cannot
   change the first-proposal score. No work, timing or action outside
   the synthetic trace is implied. No closed-loop completion measurement.
7. For each layout stratum and transport condition report counts out of all
   eight visible interventions, both depths, plus per-scene results. First
   proposal, correct/wrong simulated dispatch, cancellation, abstention and
   correct dispatch strictly before command +30 ms remain distinct. Compare
   paired wins and losses. The primary claim is narrow: the extra visual
   bit improves the known visible-status failure. In each stratum at zero
   loss and ordinary delivery, require fewer first errors and dispatch errors
   on the visibly disabled and masked cases together, at least 99% retention
   of correct dispatches overall and no loss of timely successes. Elsewhere
   report failures without tuning. Identical views with hidden disablement
   and moves after the last observed capture are negative controls.
8. Separately test whether slow memory adds value over reading the stripe
   immediately. At zero loss and ordinary delivery in **both** strata,
   require fewer wrong dispatches, at least 99% of all correct dispatches
   retained and the same or more timely correct dispatches. A positive result
   on the first claim alone cannot support the second claim. No adoption or
   switch of defaults follows from this experiment.
