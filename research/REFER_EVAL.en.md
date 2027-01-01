# Refer C independent evaluation

[中文](REFER_EVAL.zh-CN.md) · [Preregistration](REFER_EVAL_PROTOCOL.zh-CN.md) · [NCC addendum](REFER_NCC_DIALOG.zh-CN.md) · [Evidence](refer_evidence/evaluation/) · [Reproduction tool](../tools/refer_evidence.py)

January 1, 2027 UTC. **The learned reranker failed its primary test. Clarification met the registered comparison with never asking.** The latter result has a narrow interpretation. The original classifier asked about only 19 of the 48 underspecified requests. It correctly classified all 96 scripted potential replies, including the ones no particular policy had the right to read. A more permissive visual locator turned additional missed questions into misplaced copies.

The controller starts with a held copy in a simulated 384×224 editor. Two initial candidate boxes and their presentation order are given. Objects can move, swap, disappear, be replaced, or acquire identical duplicates. Asking exposes markers on a retained snapshot. The direct order route has no marker layer. The locator never receives current object boxes, identities, or intervention names. We measured model inference locally, then replayed scripted responses, input queues and action deadlines. The tests exclude pickup, screen capture, real input injection and human dialogue.

## V. Locating a marked object after a swap

We drew 96 fresh groups with smooth gradients and continuous curves, plus 96 fresh groups in the training style. Each group has seven initial and seven redrawn thumbnails. No thumbnail or complete RGB screen digest overlapped across training, calibration, development or either test set. Layouts and templates can recur. Each style contains 768 swap trials with a visible target and 1,152 trials in which a requested target was missing or ambiguous.

| Method | New style, swap successes | New style, invalid drops | Familiar style, swap successes | Familiar style, invalid drops |
| --- | ---: | ---: | ---: | ---: |
| Learned 40211 | 288 | 16 | 560 | 0 |
| Normalized cross-correlation (NCC) | 656 | 0 | 744 | 20 |
| Learned 40213 | 500 | 0 | 692 | 0 |
| Learned 40217 | 324 | 4 | 560 | 0 |
| Flattened marker layer | 276 | 8 | 558 | 0 |
| Forced choice | 744 | 1,152 | 764 | 1,152 |
| Historical coordinates | 0 | 1,152 | 0 | 1,152 |
| Current frame alone | 0 | 1,152 | 0 | 1,152 |

The primary difference, learned minus NCC, was **−47.92 percentage points** with a 95% paired interval of [−57.29, −38.54] over 96 material groups. All 480 primary swap failures were rejections. Forced choice produced 24 swap misplacements and failed on all 1,152 missing or ambiguous targets. Neither additional seed beat NCC. NCC itself made 20 invalid drops in the familiar style.

The primary marker assignment was correct on every one of the 4,608 shape-based action branches in the new style. The renderer was shared. We cannot infer performance on other marker designs. With one visible target, the learned system placed 1,356 of 3,456 copies and rejected 2,100. NCC placed 2,916 and rejected 540.

## D. When to ask and what happens next

The 96 independently written Chinese first turns had no normalized full-string overlap with 30,000 training, calibration and development sentences or 517 previous input records. Of the 48 explicit initial requests, the original classifier got 46 right. It mistook two for unsupported relative-time selection. The character model agreement gate retained 35 correct explicit requests and deferred 40 of the 48 ambiguous ones.

The table uses the learned locator and a 600 ms scripted response. Each request has six interventions and two queue delays. Strict success on explicit instructions requires a correct first turn. Physical recovery after an unnecessary question is listed separately. Ambiguous requests require a valid clarification. Forty have actionable replies. Eight stay ambiguous and contribute 96 zero-completion branches. Another 120 branches have unavailable targets. The largest possible strict count across 1,152 branches is 936.

| Policy | Explicit strict / 576 | Resolvable strict / 480 | Explicit recovered | Total strict / 1,152 | Bad drops | Bad cancels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reject all | 0 | 0 | 0 | 0 | 0 | 0 |
| Original direct | 382 | 0 | 0 | 382 | 44 | 96 |
| Agreement direct | 328 | 0 | 0 | 328 | 20 | 0 |
| Always ask | 0 | 260 | 400 | 260 | 0 | 0 |
| Original selective | 382 | 102 | 18 | 484 | 44 | 96 |
| Agreement selective | 328 | 180 | 72 | 508 | 20 | 0 |
| Correct meanings, measured delays | 400 | 260 | 0 | 660 | 0 | 0 |

**Never asking scores zero by definition when a question is required.** Original selective gained 21.25 points [10.00, 35.00] over that baseline in the resolvable group. Explicit strict completions stayed unchanged and 140 incorrect terminal actions remained. Compared with always asking, original selective trailed by 32.92 points [−47.08, −19.58]. It asked on 15/40 resolvable requests, 4/8 unresolved requests and 2/48 clear ones. Passing the primary test gives little evidence for strong selective disambiguation.

Correct meanings still lost 276 feasible completions to visual rejection. Always asking recovered 400 explicit requests physically at the cost of unnecessary questions. All 140 original selective errors occurred without the required authorization. Eight happened to have the requested physical effect. A lucky result cannot supply missing permission.

## Interventions and measured latency

* **Flip the markers.** For 28 resolvable shape replies, the stay, move and swap cases kept both targets visible. With two delays this gave 168 paired trials. Both directions were strictly correct with the delivered identity changed in 24 pairs for always asking, 12 for original selective and 18 for agreement selective. No unasked path changed identity in response to hidden markers.
* **Delay the reply.** At 200 and 600 ms, original selective had 484 strict completions. At 1,200 ms it had 459. Agreement selective fell from 508 to 471 and always asking fell from 260 to 208. Input effects lag by 50 or 150 ms. Effects on tick 40 count toward the two-second deadline. The queue continues to drain afterward.
* **Invalidate answers.** Expiration before submission, expiration during inference, no reply and a mismatched question number each had 2,040 actually asked branches. None of those 8,160 branches gained authority to issue a command. Actions taken without ever asking are separate.

| Measurement | Samples | P50 ms | P95 ms | Max ms |
| --- | ---: | ---: | ---: | ---: |
| First-turn classification | 96 | 90.42 | 117.39 | 146.21 |
| Reply with first turn and clarification context | 96 | 93.18 | 117.45 | 123.37 |
| New style, marker binding plus learned retrieval | 2,304 | 12.25 | 19.12 | 64.60 |
| New style, marker binding plus NCC retrieval | 2,304 | 10.74 | 17.39 | 56.36 |

Across both styles and additional seeds the CPU performed 27,648 binds and 55,296 lookups. Both queries pay the full shared bind cost. Order queries share identical unmarked evidence across marker flips. A single frozen BF16 GPU worker completed 192 calls plus six warmups and exited normally. The single-threaded CPU visual collection took 554.435 seconds. These measurements omit desktop rendering and input feedback.

## Secondary NCC replay

Only the visual lookup and its measured cost change. The comparison adds no independent examples.

| Same language outputs | Explicit / 576 | Resolvable / 480 | Shape subset / 336 | Total strict / 1,152 | Incorrect terminals |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reject all | 0 | 0 | 0 | 0 | 0 |
| Original direct | 450 | 0 | 0 | 450 | 180 |
| Agreement direct | 360 | 0 | 0 | 360 | 24 |
| Always ask | 0 | 378 | 234 | 378 | 0 |
| Original selective | 450 | 126 | 78 | 576 | 180 |
| Agreement selective | 360 | 288 | 192 | 648 | 24 |
| Correct meanings | 468 | 378 | 234 | 846 | 0 |

Original selective gained 5.00 points [−3.75, 13.75] on the 40 resolvable groups when using NCC. Overall strict successes rose from 484 to 576 and incorrect terminal actions from 140 to 180. Correct meanings raised the total from 660 to 846 with zero incorrect terminals. Agreement selective with NCC warrants a fresh independent test. We kept the preregistered primary comparison and thresholds.

## Offline reproduction

Run the first command from the repository root with Python and NumPy. The second uses the project environment and a fresh output path to rerender and reconstruct every branch. Neither requires a network, model weights or a GPU.

```powershell
python -m tools.refer_evidence
python -m tools.refer_evidence --rebuild artifacts/refer/check-01
```

The full rebuild reproduced all 147,456 visual and 61,056 dialogue action records byte for byte after decompression. Dialogue includes 8,064 preregistered secondary NCC branches. The bundle contains all 55,296 visual observations and relative language clocks in integer nanoseconds. Paired intervals resample whole materials with replacement 10,000 times using NumPy seed 31122027. The replay verifies what follows from the stored observations. Fresh latency estimates require new measurements.
