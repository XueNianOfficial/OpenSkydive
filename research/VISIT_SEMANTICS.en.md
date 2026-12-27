# Why can the order of two visits be impossible to recover from images?

[简体中文](VISIT_SEMANTICS.md) · English · [Protocol](VISIT_PROTOCOL.en.md) · [Execution conditions](VISIT_EXECUTION.en.md) · [Earlier measurements](EFFECT_BOUNDARY.en.md) · [Per-request decisions](VISIT_PREFIX.en.md)

**Static analysis. No `visit01` run data are used.** This note derives what an ideal observer could distinguish from the [frozen implementation](https://github.com/XueNianOfficial/OpenSkydive/commit/ff5a36ef0586763cb6105b93e883b20f2d1b19a1). All fractions below are conditional calculations by hand. They carry no model performance credit. The preregistered primary denominator of 12 groups, the 6 offline rules and the scoring remain unchanged.

Suppose both requests ask to open B, which is already active and ready. Both clicks arrive and hit B. The final visit list is `[B]`. Either the first request took effect and the second was ignored, or the first was ignored and the second took effect. Even with the final count and both click locations, we still lack evidence tying that visit to one particular request.

## What changes

Fix the layout, orientation, first page and empty notes. Start in window B with status ready. Each request issues exactly one `open` that hits its target. Consider only normal application A and silent ignore I. Exclude concurrent inputs, delays, redirects, extra writes and missing evidence. The control words enumerate possible paths for this derivation. **Measured labels require independent checks of events and visit increments.**

1. [`Desktop.dispatch`](../openskydive/relay/environment.py#L63-L116) reads one page event, records the hit and prior window, takes the current fault and increments `tick` by 1. A silent ignore records `ignored`, redraws and returns.
2. Normal handling of that target calls [`Desktop.apply`](../openskydive/relay/environment.py#L131-L144). It appends the target to `opens`, activates the corresponding window, sets status to ready, retrieves the window's empty note, redraws and records `applied`.
3. [Rendering](../openskydive/relay/desk.py#L52-L171) reads `Scene`. The activity bar changes with `tick`. Neither the visit list nor the event log is a rendering argument. When the target is already active and ready, the two paths produce the same next `Scene`. Thus images **can change within an episode** while **matching across episodes** at corresponding steps.

Assume the active window is observed perfectly at each step. The following table gives the resulting windows. `10` denotes a target visit on the first request only. No operation intervenes between the first after frame and the second before frame, so the table lists the intermediate window once.

|Path|Visit flags|Count|Goal B: initial → after request 1 → after request 2|Goal C: initial → after request 1 → after request 2|
|---|---|---:|---|---|
|AA|`11`|2|B → B → B|B → C → C|
|AI|`10`|1|B → B → B|B → C → C|
|II|`00`|0|B → B → B|B → B → B|
|IA|`01`|1|B → B → B|B → B → C|

There are two separate questions here. For goal C, `AI` and `IA` end in the same state. The intermediate window distinguishes them. The paths `AA` and `AI` for C share the intermediate window as well. They diverge on the second request, when the target is already ready.

## How much can be inferred?

Give each path one occurrence. Assume matching dispatch coordinates and trusted left-click records at corresponding positions on all paths. Observe only the specified windows. Identifiers, times, execution order, control words and ground truth are unavailable. A deterministic decision must give one answer per class of identical observations. To bound sequence or count matches, sum the most frequent label's multiplicity in each class. For example, the final window for C puts `AA,AI,IA` in one class. Each sequence occurs 1 time, while count `1` occurs 2 times. `II` occupies a separate class.

The last column asks a different question. If we can answer “unknown” for individual requests, how many visit flags are determined when every positive or negative answer must agree with **all** paths in its class? This looks back at both positions after observation ends. It cannot inform the first request in advance.

|Goal and visible windows|Equivalence classes|Maximum sequence matches|Maximum count matches|Unambiguous request flags|
|---|---|---:|---:|---:|
|B, final or ordered windows|`AA AI II IA`|1/4|2/4|0/8|
|C, final window|`AA AI IA` · `II`|2/4|3/4|2/8|
|C, ordered windows|`AA AI` · `II` · `IA`|3/4|3/4|6/8|

For example, the ordered windows for C separate `II` and `IA`, giving 4 unambiguous flags. The first request on both `AA` and `AI` adds a visit, giving 2 more. Their second requests disagree. Adding the intermediate window raises the bound for sequence matches and leaves the bound for count matches unchanged.

For B, adding the final visit count distinguishes `AA` and `II`, while `AI` and `IA` still share a class. The order is determined for 2/4 records. Allowing a guess in the ambiguous class gives at most 3/4 matches. If the same complete, append-only visit list can be checked after each request, and only the current request can append an entry, two prefix increments locate the visit. This study reserves these checks for offline scoring.

## Why speed, additional frames or memory may still fall short

Suppose initial memory is identical, and each step receives identical goals, coordinates, images and other available inputs. Any deterministic update then gives the same next memory. Applying this argument step by step gives the same final decision. With independent randomness for identical inputs and equally weighted paths, the expected number of matches also cannot exceed the largest label multiplicity in the class. A lucky single realization can exceed that expectation.

This conclusion requires **identical inputs**. Earlier capture could expose a different transient, timing could leak the branch, and an application acknowledgment could add independent evidence. `visit01` compares only the fresh `B₁,V₁,B₂,V₂` observations and specified model representations. Identical `Scene` values cannot guarantee byte-identical JPEGs or decoded RGB from a real browser. Two callbacks cannot guarantee physical presentation either. The experiment still requires independent checks of actual frames, coordinates and events.

## Training labels and the visit objective

For `open`, [`transitions`](../openskydive/relay/train.py#L27-L48) bases acceptance on whether the after image shows the target active and ready. Suppose an ideal observer always supplies that state label correctly. Using it directly to predict whether this request added a visit gives the **conditional confusion table** below. It follows by hand from the 4 paths above. No actual model predictions are assumed.

|Goal|True positives|False positives|False negatives|True negatives|Source of false positives|
|---|---:|---:|---:|---:|---|
|B|4|4|0|0|Every I|
|C|4|1|0|3|Request 2 of `AI`|

The questions “Is the goal ready after the request?” and “Did this request add a visit?” need separate checks. The answers can differ even with perfect state prediction. `isTrusted`, dispatch return and visual acceptance each constrain a different stage. Recording a particular visit in long-term memory would still require evidence linking the request to an application outcome. Uncertainty should remain explicit when such evidence is missing. This note leaves dispatch, retries, [save content checks](../openskydive/relay/receipt.py), memory and commit policies unchanged. It makes no latency or real desktop claim.
