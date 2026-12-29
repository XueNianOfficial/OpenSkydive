# Flow · Does revising an action in flight beat shortening its queue?

This protocol and the [generator](../openskydive/flow/dispatch_design.py)
are frozen locally on top of `31c6cb628c8c822b90ad643c06bccb396da492ec`
before the new simulation. This is an internal record. The outcomes from
the existing [instant veto study](FLOW_INSTANT_VETO.en.md) are known.
On those clocks, scoring the same locked proposals at 2 ms instead of
8 ms increased timely successes from 137 to 290 in sparse delivery with
one dropped source. It also raised errors from 158 to 191. This motivates
two separate interventions.

## Scope and inputs

* Replay the previous 4,608 windows for diagnostics only. Reproduce the
  exact 8 ms instant outcomes, initial targets and source times from the
  [public archive](flow/instant_veto.json.gz), uncompressed SHA-256
  `7e63ab26ac0844dfe57689126306f723b3781a11a7cbcf8473d5153a497fc2d7`.
  Do not select any candidate on those windows.
* Primary evidence comes from a disjoint 128 layout and clock draws on
  fixed PRNG streams, 64 per cadence. A has x in 24..28, disjoint from
  the previous 16..19. Jittered positions, the vacant move destination,
  command order and effect timing follow the generator. After the first
  four commands the two return windows last 18..62 ms independently.
  Fast costs vary from 3 to 12 ms and can reorder adjacent deliveries.
  The previous slow channel is recorded but unused by every arm.
* Reuse the 240 × 144 RGB renderer, instant visible state, arrival logic
  and same-frame marker rule. Compare no loss with dropping the first
  entire capture starting at or after each pop. Dense intervals are
  4/6/8 ms, sparse 8/12/16 ms. The first pop restores the revised target
  and the next restores the root. Commands never supply a pop target.
* Reuse all eight visible interventions in the previous design. Each
  cadence × loss cell therefore has 64 × 8 × 2 = 1,024 visible windows.
  Also keep 128 hidden twins per cell. They share steady pixels but
  the target becomes disabled. Include them separately, without using
  them to choose an arm. Paired arms, scenes, returns, loss conditions
  and repeat measurements do not create new independent samples.

## Online rule

A single pending slot is associated with the current command revision.
A command or session end cancels the slot even at the exact deadline.
At tied times, handle the command, then reads in source order with fast
before slow, then dispatch. A read after a deadline cannot affect it.
Only reads with a capture start at or after the current command and
newer source identity than any fast source already seen for the command
can supply evidence. Missing or ambiguous targets count as observations.
The first uniquely enabled fast result after each pop fixes the due
time. Ineligible initial reads leave the window open to later results.
Do not retry or shift the due time after locking. No frame captured
before the command may rebind the restored target. Do not expose the
intervention, next command time, simulator permissions, return label
or a future arrival to the decision rule.

|Arm|Queue|Coordinates at due time|
|---|---:|---|
|lock8|8 ms|First eligible, reference|
|lock2|2 ms|First eligible, primary speed intervention|
|refresh8|8 ms|Most recent eligible-source observation, primary revision intervention|
|lock4, lock0|4 or 0 ms|First eligible, descriptive controls|
|refresh2|2 ms|Most recent eligible-source observation, interaction control|

A refresh retains the initial action when no newer fast capture arrives.
Otherwise take the highest source ID delivered by the due time, including
a missing or ambiguous hit. In that case abstain unless an even newer
source has restored a unique hit. A visible move may replace the position.
Ignore older captures arriving later. All six policies have identical
pixels, source clocks and fast outputs until their decision diverges.
Scoring alone uses the world state at the scheduled dispatch.

## Evaluation fixed before the new run

For each arm and cell count right, wrong, no proposal, preemption and
abstention. A timely success is right and strictly earlier than 30 ms
from the corresponding pop. Count paired new and prevented wrong outcomes,
gained and lost correct and timely outcomes, including previously
preempted decisions. Retain results by intervention and return depth.
Report the number of layouts harmed as well as totals. For each primary
arm separately require, **in each of the four new visible cells**,

* a positive reference error denominator and at least 10% fewer errors,
* at least 99% of previously correct windows retained as correct,
* no new wrong window and no lost timely success.

Use integer comparisons. A primary candidate must satisfy all conditions
across all cells. Others remain descriptive. A failed condition in any
cell rules out a default change. These are synthetic timing interventions
with no training, measured wall-clock improvement, actual desktop input
or claim about physical action completion.
