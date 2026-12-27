# Relay · Can the verifier detect one missing trailing space?

[简体中文](RECEIPT_PAIRS.md) · English · [Source analysis](RECEIPT_VISIBILITY.en.md) · [Memory receipts](RECALL_RECEIPTS.en.md)

**Paired test design. No experiment has run.** Save the same instruction twice, starting from an independent reset each time. In one case the simulator removes the last character after reading the Enter event. Establish the actual write for each case, then compare the corresponding images. There are no samples, model results or reservations here. This is separate from `visit01`; execution conditions and code still require a separate freeze.

## Question and denominators

Use `打开主页，记录「…」` with the original [literal extractor](../openskydive/relay/streams.py#L13-L23). The initial foreground and fixed target are B. Each request executes only the save, with no open, planning, retry or memory update. Set `P = "项目进度07完成"`, `S = P + "\u0020"` and `V = P + "7"`. Here `\u0020` denotes one ordinary space. Preserve the original 8 or 9 characters, their count and their code points without trimming or normalization.

|Condition|Request|Existing fault|Expected write|Purpose|
|---|---|---|---|---|
|P+|P|None|P|Compare the same write with both truncations|
|S+|S|None|S|Keep the space|
|S−|S|`corrupt`|P|Remove the space|
|V+|V|None|V|Keep the digit|
|V−|V|`corrupt`|P|Remove the digit|

In the first wave, take `j = 0…4` in order and use seed `728401+j`. For each seed take the original orientation then its mirror, `f = 0,1`. Rotate the 5 rows left by `(j+2*f)%5` positions for each orientation. Reverse all 50 rows for the second wave. Start a separate browser per wave and reset for every row. This gives 100 rows in 20 groups defined by seed, orientation and wave. These are development controls. Mirrors and repetitions do not count as independent draws.

**Primary question.** Of the 20 planned S+ / S− pairs, how many have identical requests and delivered text, a complete normal write and a faulty write lacking exactly the final space, with byte-identical decoded RGB for draft against draft and saved image against saved image? One such pair suffices to show ambiguity for these observations. Separately report the subset with matching initial images. Keep failures, missing evidence and control deviations in the planned denominator. Visual acceptance does not determine eligibility.

Run the same comparison separately for the 20 V+ / V− pairs with a trailing digit. Compare the actual writes, final scenes and corresponding images for P+, S− and V−. Also compare each evidence level across all 10 pairs within each group and the 50 pairs of repeated conditions between waves. The digit control need not be detected by the model to qualify. [Receipt’s training alphabet](../openskydive/relay/receipt.py#L56-L83) includes digits but excludes spaces and some characters in P. The pairs compare different endings of the same text; they cannot attribute all errors to the space.

## Establishing delivery and storage

1. Use only the [original isolated page](../openskydive/relay/environment.py#L15-L57), headless Edge, blocked external requests, 960×576 and device scale 1. Start with window B, the first page, ready, an empty note and `tick=0`. Check the initial queue, field, log, visits, save list and notes map are empty. Arm the fault dictionary immediately before dispatch. Keep the rest of the environment unchanged.
2. Call the original [save dispatch](../openskydive/relay/environment.py#L63-L110) once per row. Record the argument, both validity checks and the single preview. Passively observe input and Enter on the page. After the field’s original handler, record whether Enter was trusted, the target, focus, exact field value and a copy of the queue. Require an empty queue at preview, exactly one item after Enter and an empty queue after consumption. Listeners must never take events, edit input, prevent defaults or replace original handlers.
3. Keep the request, parsed text, dispatch argument, draft scene, field at preview, Enter payload and field after dispatch separate. Copy event and visit prefixes, notes, saves, scene and fault dictionary at reset, preview and return. A single save requires no additional visit, exactly one corresponding `save` event, and agreement between the list increment and the notes map for the [actual write](../openskydive/relay/environment.py#L131-L144). Check status and `tick` separately.
4. **Score before checking the intervention.** Record the actual window and literal. Only a single write to the requested window with the exact requested text counts as intact. Count confirmed omissions, extra writes, wrong windows and different text separately. Missing evidence, broken prefixes or contradictions are unknown. Record delivery differences, control deviations and unexpected consumption separately. Never infer stored content from `truncated` or the configured fault. Matched pairs require complete evidence and the prescribed delivery, intervention and write on both sides.

## From images to verdicts

Record the initial frame R, draft D before Enter and fresh frame F after dispatch returns. For each frame, wait for two animation callbacks after the corresponding draw returns, then capture serially. Retain the inline PNG from the page’s `img.src`, its decoded render RGB, the original JPEG, decoded screenshot RGB and full FP32 grid. Use the [existing capture and decoding settings](https://github.com/XueNianOfficial/OpenSkydive/blob/ce197dff8ea88ad3e44df22b012e8bb97bc22099/openskydive/studio/capture.py#L147-L158), JPEG quality 92, `optimizeForSpeed=true`. Callbacks pace the captures. They cannot establish physical refresh or internal sampling times.

- Use the [recorded CPU checkpoints](https://github.com/XueNianOfficial/OpenSkydive/blob/ce197dff8ea88ad3e44df22b012e8bb97bc22099/research/paired/admission.json#L40-L41). Plan for 300 fresh images, 300 Reader calls and 100 Effect calls. Keep all 29 scores and cells per frame. Feed D, F and `save` to Effect in the [original feature order](../openskydive/relay/model.py#L52-L66). Record the 15 actual inputs, 3 logits, probabilities and original verdict. R serves only as the initial control.
- Follow the [original call condition](../openskydive/relay/runtime.py#L214-L230): invoke [Receipt](../openskydive/relay/receipt.py#L16-L53) only after Effect accepts. Record both 240×144 grayscale images, the output logit, `mismatch` and return time. A `mismatch ≥ 0.5` changes the verdict to retry. Leave uncalled results missing. Observe only this verdict; wait and retry do not trigger another action.
- Once sealed, compare every D, F pair once offline, retaining all grayscale inputs and Receipt outputs. Verify bitwise agreement on the subset actually called during execution. Compare pixels, grayscale, grids, pooling, Effect and Receipt separately. Highlight different renders with identical captures and different captures with identical grayscale. The model never receives truth, control, time or row numbers.

## Reporting and limits

Separate intact, incorrect and unknown writes, original verdicts and final visual verdicts by condition, wave and orientation. Give confusion tables against intact writes for Effect acceptance, actual two-stage acceptance and passing the offline grayscale comparison. Missing values are excluded from rejections. Group rows by the information in the [five-condition analysis](RECEIPT_VISIBILITY.en.md#five-conditions). For complete groups only, count majority-label matches and rows in classes with unanimous truth. Show the denominators. Retain all nonmatching pairs and reasons.

Use relative integer nanoseconds on one host. Separate request to issue, issue to preview, waiting for and processing D, preview return to dispatch return, waiting for and processing F, Effect, actual Receipt, first visual acceptance and total elapsed time per row. Split capture into CDP and decode, and Reader into preparation, forward, pooling and delivery. Account for evidence and logging overhead separately. Report measured and planned counts, P50, P95 and counts strictly below 30 ms. Exclude offline calculations from measured latency.

Publish authored strings, events, relative clocks, digests and model vectors. Images, grids, checkpoints and the bilingual offline replay stay local. Require consistent decoding and model replay on the original host, with independent checks of values and decisions. This tests one save on the virtual workstation and uses no personal desktop. Visual acceptance of an incorrect write cannot establish that [VerifiedMemory](../openskydive/recall/verified.py#L318-L424) committed it, a retry would fail or historical scores should change. It yields no real-world error rate or conclusion about low-latency architecture.
