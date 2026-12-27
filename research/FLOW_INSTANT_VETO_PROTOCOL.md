# Flow · Independent return and veto replication

Baseline `c271403ac8028878e1b66e4d67977791d88cea32`. The old
[status experiment](FLOW_STATUS.en.md) and an exploratory replay on its
already seen ordinary arrivals suggested that checking for fresh conflicts
after an instant read could prevent 4 of 22 errors without losing any of
424 correct dispatches. The change of mind during that queue could itself
be temporary. This local protocol and its generator precede any run on the
holdout. There is no independent external registration or training step.

## Design fixed in advance

* Two cadence strata, each with 64 **new** layouts, clocks and command
  permutations sampled from independent PRNG streams. No prior winner
  selection or tuning. Per stratum, 64 layouts × 2 nested returns × 8
  visible interventions = 1,024 paired windows for each of two loss
  conditions. One further hidden twin adds 128 windows per cell. In total
  128 independent generator draws, 2,304 episodes, 4,608 windows. Neither
  return, condition, treatment nor repeated observation adds an independent
  layout. All arms share each stream.
* The [generator](../openskydive/flow/instant_veto_design.py) fixes seeds,
  sample order and inclusive integer bounds. The A tile has x in 16..19,
  excluding prior historical grid coordinates and prior right-side layouts.
  B–D and a vacant move destination are distinct jittered grid positions.
  Commands bind, push, revise, push, pop, pop. Each pop contains no hint.
  Use RGB 240 × 144 and the previous glyph and status readers. Neither
  arm sees the label, selected return target, intervention or future plan.
* Fast delivery costs 5–9 ms including the stripe. Every third source,
  with random phase, also has a slow result after 15–27 ms. Cadences are
  4/6/8 ms and 8/12/16 ms. Compare intact delivery with dropping the first
  capture after each pop (both channels). At equal arrival times process
  commands, then captures in ascending source ID with fast before slow.
* In both return windows independently, choose an onset 4..22 ms after
  pop, a brief duration 3..11 ms. Keep the target steady, absent throughout,
  move it permanently, move it away and back, disable it permanently,
  disable then re-enable it, remove it permanently, or hide it then restore
  it. Apply transitions on the boundary. The temporary state lasts through
  onset + duration exclusive. An additional twin disables the target from
  onset with **no pixel change**, separately from all adoption checks.
* Both arms lock the first eligible post-command fast result from
  `source_study.infer(..., "fast")` with same-frame stripe filtering.
  No slow anchor. Dispatch is scheduled 8 ms later unless interrupted by
  another command or stream end at or before the tick. The veto arm alone
  inspects additional deliveries until that tick inclusive, using
  `source_status.inspect_newer` from the baseline. Only a strictly newer
  capture with conflicting position, ambiguous or missing target, or a
  contradictory repeat of newer evidence vetoes. No additional vote is
  required. No replacement or retry. No gate sees the dispatch label.
* Score first proposal, correct/wrong dispatch, no proposal, preemption,
  veto and timely correct dispatch (strictly less than 30 ms from pop).
  Abstention includes all no-proposal, preempted and vetoed windows. Count
  paired gains/losses including lost timely and correct results. Tabulate
  first and second returns and interventions. In each cadence × loss cell
  require at least 10% fewer wrong dispatches versus instant, at least
  99% retention of its correct dispatches, **zero lost timely** successes,
  and no new errors. Require a positive reference error denominator.
  All four cells must pass. Failed criteria and twins remain in the record.
* This measures simulated dispatch only. No device input, actual wall-clock
  latency, action completion, production path or change to defaults.
