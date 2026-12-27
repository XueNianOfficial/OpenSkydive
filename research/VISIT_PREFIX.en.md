# visit01 · Which visits can we identify by the end of the current request?

[简体中文](VISIT_PREFIX.md) · English · [Full-sequence analysis](VISIT_SEMANTICS.en.md) · [Frozen protocol](VISIT_PROTOCOL.en.md) · [Evidence source](../openskydive/visit_study/driver.py#L53-L125)

**Supplementary analysis design. No measurements yet.** The examples and bounds below are conditional derivations. Only existing records would be read during a later approved review. Collection, the primary question, denominators and scoring stay as frozen at [ff5a36e](https://github.com/XueNianOfficial/OpenSkydive/commit/ff5a36ef0586763cb6105b93e883b20f2d1b19a1). This adds no actions, model calls or commits to memory.

Suppose the target is C and B is initially active. The first click brings C to the foreground in the ready state. Independent evidence confirms that visit. The next request asks to open C again. The paths `AA` and `AI` both have a perfectly accurate memory of the first visit, and the second click can arrive on both. Deciding whether a second visit occurred still requires evidence of an additional visit after that click.

## Where to cut off the evidence

Within each layout, orientation, wave and goal, compare records through requests 1 and 2 separately. A prefix consists of the records up to and including that point. Request 1 uses only `B₁,V₁` and its own evidence. Request 2 also includes `B₂,V₂`. A missing or incorrect suffix cannot invalidate an eligible comparison at request 1. Later evidence cannot explain the earlier decision. The retrospective analysis of the full sequence remains separate.

Compare only `open` for the same goal. Every level below includes all dispatch coordinates in the corresponding prefix. A difference at any position makes that level unequal.

|Level|Information included at each request|
|---|---|
|`rgb`|Both decoded RGB frames, before and after, in order|
|`model`|`rgb` plus full FP32 grids, 29 scores and cells, localization, the 15 Effect inputs, 3 logits, 3 probabilities and the verdict|
|`history`|`model` plus the before and after `Scene`, trusted click deliveries, event target and previous window, and complete event and visit lists from before the current request|

`history` adds perfect memory of past events and privileged page information for retrospective diagnosis only. The models do not receive these fields. The final page snapshot for each request is taken after the verdict returns. Hide the current `outcome` and the current visit increment. All levels exclude fault settings, path codes, execution order, episode and frame identifiers, file paths and clocks. Compare JPEG bytes separately from the decoded input. Identity checks still use frame numbers and original timestamps. `Scene` includes `tick`, so comparisons use corresponding positions across paths and allow the before and after frames within a path to differ.

## Vary only the current intervention

Hold the other request's control fixed at each position, giving the pairs below. The pairing for request 1 uses the predetermined design and reads no execution results from request 2. The left path is scheduled to apply the current action and the right path to ignore it silently. Check actual outcomes separately against the [original evidence criteria](../openskydive/visit_study/events.py#L103-L170). Each request in the prefix must be complete, hit its target, have consistent logs, scenes, clicks and ordered visit increments, and agree with its control. Preserve omissions, wrong targets, contradictions and deviations under their original categories and count their pairs as incomplete. A control word cannot supply an observed outcome.

|Position|Pair|Goal B: window afterward|Goal C: window afterward|
|---|---|---|---|
|1|`AA / IA`|B / B|C / B|
|1|`AI / II`|B / B|C / B|
|2|`AA / AI`|B / B|C / C|
|2|`IA / II`|B / B|C / B|

Each goal has 12 groups, 24 pairs per position and 48 pairs overall. Across both goals, 96 pairs cover 192 request positions exactly once each. Also report prior readiness, observed visits, visual verdicts on both sides and equality at each level. The primary question still requires all 4 paths to match over the whole sequence. A single matching pair here does not count toward that endpoint.

Suppose all controls take effect as intended, clicks and coordinates match, and corresponding identical scenes produce identical RGB and model outputs. Then `history` matches in all 4 pairs for goal B, and only in `AA / AI` at request 2 for C. Any differences in recorded scenes, pixels or outputs must be reported from the evidence. The table cannot establish equality. Different windows for C guarantee only a difference in the scene component of this level.

## Counting conflicts

When both inputs match and the current visit flags disagree, a deterministic rule must give one answer. A forced binary decision misses at least one item. An error-free rule must abstain on both. Let `N` be the number of complete pairs and `K` the number of conflicts among them. Of the `2N` items in complete pairs, forced decisions can match at most `2N−K` items and error-free rules can answer at most `2N−2K` items. Further conflicts across pairs can make these bounds loose.

Also group all equal inputs separately for each group, position and level, restricting this calculation to positions with all 4 prefixes complete. Sum the more frequent current visit flag's multiplicity in each class to get the exact maximum number of matches with guessing. Count only items in classes with unanimous flags for the unambiguous total. Report both denominators. One complete pair alone cannot qualify a whole group.

The conclusions apply only to these balanced, isolated conditions. They cannot estimate real-world error rates or exclude information in unsampled transients, timing differences or independent application receipts. Comparisons take place only after the trajectories are sealed. Identifying past errors cannot establish how a rule would perform if it controlled future actions.
