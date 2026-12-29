# Reusing a slow visual observation after interrupting a task

Local protocol fixed on 2026-12-26 before evaluating these synthetic streams.
Base [970cb26](https://github.com/XueNianOfficial/OpenSkydive/commit/970cb2646b5db50689b1e883fd9a8be01f08d599).
Issue #2 was readable. The write attempt returned 403. This is a local protocol, not an externally timestamped registration.

## Question

Does retaining a prior slow observation across a command help a new fast read
identify the target earlier without reviving the wrong target? This separates
command memory from permission to reuse visual evidence. Earlier
[delivery](FLOW_DELIVERY.en.md) and [resume](FLOW_RESUME.en.md) studies measured
age and target binding. Here fast and slow readers can **share the same capture**
and finish out of order. A second channel alone cannot make two captures.

## Frozen design

* Use the 32 ordered four-target layouts from the all-enabled opaque entries
  in the [old Reader bank](flow/reader_bank.json). Project cell centers to
  240 × 144. The pixels are newly rendered, without fonts or weights.
  Generate 32 disjoint right-side layouts from seeds 130000000 through
  130000031. Pair both sets by index for the same command order and clock.
* Bind one target, push a second, revise it, push again, then pop twice.
  Draw a permutation of A–D. The two pop windows are the primary units.
  The preceding four commands build context and are not extra samples.
  Command gaps are 80–144 ms. Commands precede callbacks at a tie.
  World changes apply on their boundary. Each window is half open.
* Eight paired conditions at each pop. Keep the target stable, change its
  location, cover it for 32 ms, disable it visibly for 40 ms, show a second
  matching icon for 40 ms, move it 16 ms after the command, keep it absent,
  or hide a 40 ms disablement from both readers. The last condition is a
  counterfactual twin of stable with identical visual input. Exclude it
  from the adoption comparison and always show its failures separately.
* Fast reads inspect the glyph and slow reads additionally inspect a visible
  status mark. Both operate on the same synthetic RGB bytes. No oracle
  coordinates, command labels, ACK, frame truth, future callbacks or
  intervention labels go to a reader. Commands and timestamped visual hits
  alone go to a policy. Timings are simulated integers, never CPU speed claims.
* Capture every 8, 12 or 16 ms. A fast result takes 3–7 ms.
  Every third capture gets a slow result after 15–27 ms.
  Compare ordinary delivery with a paired stress stream that drops the
  first three sources of each pop, delays every fifth fast read by 31 ms,
  and replays every seventh fast read after 41 ms. No new capture is
  synthesized for a replay. The stress comparison is a joint intervention.
* Compare hold (reuse even missing), fresh (latest first arrival),
  fast-only and slow-only variants of fresh, double (two consecutive sources),
  linked (pre-command slow evidence allowed) and reset (same policy,
  slow evidence must also be post-command). Strict arms require an
  unambiguous post-command observation no older than 32 ms. Linked and reset
  require a fresh fast hit, an earlier slow anchor at most 64 ms old and
  matching evidence in between. Adjacent gaps may not exceed 24 ms.
  Same-source replay cannot supply a second vote. Earlier slow callbacks
  may support the latest fast hit without changing its source time.
* Keep the first proposal in each pop, even when wrong. Score its position
  against the world at capture, callback and simulated dispatch at callback
  +8 ms. A new command or the end of the stream cancels dispatch on a tie.
  Record no proposal and cancellation separately. Timely means correct
  dispatch strictly before command +30 ms. No input or completion is measured.
* Primary comparison is linked against reset. In **each** layout stratum
  and transport condition over the seven visible scenarios, there must
  be no increase in wrong first proposals or wrong simulated dispatches,
  at least 99% of the correct dispatch count must remain and the timely
  correct count must increase. Report each scenario and pop depth as well
  as paired gains and losses. Slow-only is a separate control. No tuning
  after scoring and no pooling repeated views as independent experiments.
  This study does not enable any product path even if all criteria pass.
