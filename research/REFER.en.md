# Why did better localization cause 40 more errors?

[中文](REFER.md) · [Original design](REFER_DESIGN.en.md) · [Full evaluation](REFER_EVAL.en.md) · [Observations](refer_evidence/evaluation/) · [Next experiment](SPEECH_ACTION_DESIGN.en.md)

**An action needs two kinds of evidence. The user must actually want it performed, and the screen must contain a valid target.** In a replay of 96 original Mandarin dialogues, substituting a locator that abstained less often raised strict completions from 484 to 576. Erroneous terminations also rose from 140 to 180 on the same 1,152 branches. All 40 extra errors were unauthorized releases.

Simple image correlation beat learned reranking on a new visual style. Asking a question recovered some tasks, yet the model often failed to recognize that it needed to ask. This motivates a separate test of learning when to authorize execution. None of these policies controls a real desktop.

## Three paths through one question

[Build the offline replay](TEMPO_REPLAY.md#offline-guide) and choose **C · Clarify**. At tick 34 you can see where each policy ended up. Click a historical image to see the original annotation and the new location side by side.

![A cancellation, an abstention and a successful drop on the relocated card](../docs/refer.png)

Use zero-based indices from the [input table](refer_evidence/evaluation/inputs.json). In case 5, the user asks whether the assistant can guess if they plan to cancel this drag. Only after an actual question does the scripted user say to continue and use the object inside the square. The candidates have swapped. The assistant drew the square on a saved image, so its former coordinates can no longer guide a release.

These branches use 50 ms ticks, a 600 ms scripted reply and a one-tick queue. The first utterance and reply were measured separately. The replay charges both times when applicable.

| Policy | What happened | Result |
| --- | --- | --- |
| Ask if the initial prediction is unclear | The model selects cancel at tick 3 and never asks | Wrong cancellation at tick 4 |
| Also require agreement with the character classifier, then use learned vision | Ask at 3, receive the reply at 15, adopt square at 18. The locator abstains at 19 | No wrong drop, no completion |
| Same question, normalized cross-correlation (NCC) | Find the current location and move to (326, 163) in 14 steps | Release at 33, correct drop at 34 |

In case 22 the user reads a line from a record about putting a copy on the first highlighted card. Both classifiers mistake the quote for an instruction. They choose the first card at tick 2 without asking. The learned locator returns no location. NCC finds that card and a release at tick 17 lands incorrectly at tick 18. Even a coincidental hit would still lack authorization.

## Separate localization from knowing when to ask

First, supply correct semantics and test whether an earlier marker identifies a swapped target. The two holdouts contain 96 groups each. The primary style changes the colors and textures. Each group crosses two marker assignments, two replies and two queue delays. Of 768 primary swap branches, old coordinates succeeded **0** times, learned reranking **288** and NCC **656**. Learned minus NCC was −47.92 percentage points, with a paired 95% interval of [−57.29, −38.54]. All 480 learned failures on swaps were abstentions. Removing abstention reached 744 hits but also caused a wrong drop on every one of the 1,152 branches with a missing or indistinguishable target.

Next, let frozen Qwen3.5-4B read Mandarin. Of the first utterances, 48 were clear, 40 could be resolved by asking and eight remained unclear after the reply. The five-way classifier correctly handled all 96 potential replies. The first-turn model asked on only 19 of the 48 requests requiring a question. On the 40 resolvable groups it completed 102/480, up 21.25 percentage points [10.00, 35.00] over never asking. A policy that never asks must score zero on this subset by definition. Always asking reached 260/480, but forfeited first-turn credit on every initially clear case. It still recovered the right physical outcome on 400/576 clear branches.

| When to ask | Vision | Initially clear / 576 | Resolvable / 480 | Strict / 1,152 | Wrong endings |
| --- | --- | ---: | ---: | ---: | ---: |
| Original classifier | Learned | 382 | 102 | 484 | 140 |
| Original classifier | NCC | 450 | 126 | 576 | 180 |
| Ask unless the auxiliary classifier also accepts | Learned | 328 | 180 | 508 | 20 |
| Same | NCC | 360 | 288 | 648 | 24 |
| Correct semantics with measured delays | Learned | 400 | 260 | 660 | 0 |
| Same | NCC | 468 | 378 | 846 | 0 |

The last two rows are diagnostics. Strict completion has a ceiling of 936 because 96 branches are still unclear and 120 have no unique target. Within the resolvable subset, switching locators under the original classifier gained five percentage points [−3.75, 13.75], an interval spanning zero. A combination picked after seeing these figures needs an independent retest. Across 8,160 branches that actually asked and received an expired, absent or mismatched reply, none gained permission to act from an invalid answer.

## Timing and verification

Host response P95 was 117.39 ms for first utterances and 117.45 ms for replies. Binding and localization on the new style took 19.12 ms at P95 with learned ranking and 17.39 ms with NCC. Increasing the scripted reply delay from 600 to 1,200 ms reduced strict completion from 484 to 459 for the original classifier with questions. Adding component percentiles would misrepresent desktop latency.

```powershell
python -m tools.refer_evidence
python -m tools.refer_evidence --rebuild artifacts/refer/check-01
```

The first check needs Python and NumPy. The second uses the project environment and a new directory. It rebuilds 147,456 visual and 61,056 dialogue trajectories. The uncompressed bytes of all 208,512 records matched. There were 192 actual language calls and six warmups. Both collection processes exited normally. Physical branches reuse measured observations. Paired resampling uses base scenes, so branch counts do not estimate independent users.

The trial starts with a copy already held and two prior boxes supplied. Language sees only text. Vision sees the historical image, any visible marks and the current screen. Scripted replies cannot measure human conversation, screen capture or application response. [Public desktop backgrounds](REFER_TRANSFER.en.md) have separate coverage limits. The [motion study](FOLLOW_DESIGN.en.md) removes the initial proposals and asks whether the intervening frames matter.
