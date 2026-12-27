# Flow · Does an immediate status read help after interruption?

[简体中文](FLOW_STATUS.md) · [Protocol](FLOW_STATUS_PROTOCOL.md) · [Previous study](FLOW_SOURCE.en.md) · [Scenes](../openskydive/flow/source_status_scene.py) · [Evaluation](../openskydive/flow/source_status.py) · [Record](flow/source_status.json.gz)

**Both gates failed.** With ordinary delivery and no losses, checking the visible stripe cut wrong virtual dispatches from 118 to 22. Correct dispatches before 30 ms also fell from 135 to 107. Using a fast read without a slow anchor yielded 172 timely successes with the same 22 errors. The study leaves all defaults unchanged.

## Paired experiment

- Each stratum uses 32 layouts, two returns after nested interruptions, and eight visible scenarios. That gives 512 windows per transport. One stratum reuses historical Reader cells. The other uses new four-point layouts distinct from both earlier strata. They share 32 new clocks and command sequences. The two strata give identical counts and are reported once. Replays, policies, scenes and paired layouts do not multiply independent trials.
- The 240×144 synthetic RGB reader finds the four A–D glyphs. Its status variant checks all 22 pixels of the same frame's stripe. Green must exceed 128 and exceed red by at least 32. A mask is grey 100, which the slow reader also rejects. The closed glyph vocabulary is shared with the renderer. Clean glyphs are easy to recognize here.
- The sham computes the marker and ignores it. All fast results take the same extra simulated 2 ms, for 5–9 ms total. One source in three also has a slow result after 15–27 ms. Memory sees chronologically released commands, channel, source number, capture start, arrival and hits. The two returns have no target parameter. The intervention, transport schedule, labels and ACK are excluded. Scoring follows inference.
- Both sham and status need a continuous chain back to a slow reading. Reset additionally requires that the anchor be captured after the command. Instant and slow use their respective channels alone. The current age, history and inter-source limits remain 32, 64 and 24 ms. Each window locks its first proposal. Virtual dispatch occurs 8 ms later unless another command or the end of the stream arrives by then. Timeliness requires correct dispatch strictly before return +30 ms. There is no device capture, model inference, real input or completion measurement.
- Veto inspects later arrivals of strictly newer sources through the dispatch tick. Any missing, ambiguous or inconsistent target cancels status's first proposal. Require also cancels without a newer agreeing source. Neither retries. A repeat or the other channel from the original capture cannot supply a new source.

## Ordinary delivery, zero loss

|Arm|First right|First wrong|None|Sent right|Sent wrong|Cancelled|Timely|
|---|---:|---:|---:|---:|---:|---:|---:|
|sham|322|122|68|314|118|12|135|
|status|426|8|78|388|22|24|107|
|instant|440|8|64|424|22|2|172|
|reset|423|10|79|390|15|28|7|
|slow|401|33|78|372|38|24|10|
|veto|426|8|78|388|18|28|107|
|require|426|8|78|176|2|256|27|

1. **The stripe.** On 128 disabled and masked windows, first errors fell from 114 to zero and dispatch errors from 96 to zero. Other scenes were unchanged. All 314 previously correct dispatches remained correct and 74 were gained. However, 28 timely successes were lost and none gained. Inner returns fell from 63 to 53 timely successes and outer returns from 72 to 54.
2. **The slow anchor.** Instant gained 36 correct and 65 timely dispatches over status. The same 22 dispatches were wrong. Both got all 64 immediate moves right but instant made 63 in time versus three for status. Retention is shown both as the earlier ratio of totals and as a stricter count of the same successes retained. The two readings agree on each gate.
3. **Later observations.** All 22 status errors came from delayed moves. Eight were wrong at proposal and 14 went stale in the queue. Veto stopped four errors without losing correct dispatches. Require stopped 20 errors while losing 212 correct dispatches. Two errors survived. In 64 additional hidden-disablement controls, the pixels matched steady throughout. Status made 16 right and 48 wrong dispatches versus 64 right when steady.

## Loss, delay and replay

Each cell gives virtual dispatches right / wrong / cancelled / no proposal / timely correct. Drop the first n captures after each return including their slow reads. Delay adds 31 ms to every fifth original fast read. Repeating every seventh original fast read after 41 ms leaves the full proposal sequences by time and source and all window scores unchanged.

|n|Extra delay ms|status|instant|reset|Veto errors|
|---:|---:|---|---|---|---:|
|0|–|388/22/24/78/107|424/22/2/64/172|390/15/28/79/7|18|
|0|+31|376/26/20/90/84|419/25/2/66/149|383/13/24/92/7|23|
|1|–|389/19/26/78/13|415/31/2/64/35|402/3/28/79/0|16|
|1|+31|383/17/22/90/8|413/31/2/64/32|395/1/24/92/0|15|
|2|–|397/2/34/79/0|425/21/2/64/0|399/0/34/79/0|1|
|2|+31|389/2/28/93/0|428/16/2/66/0|390/0/28/94/0|1|
|3|–|377/0/49/86/0|446/0/2/64/0|377/0/49/86/0|0|
|3|+31|368/0/37/107/0|444/0/2/66/0|368/0/37/107/0|0|

With one loss and no extra delay, status makes 12 fewer errors than instant and 26 fewer correct dispatches. With two losses the earliest possible fast dispatch is 16+5+8=29 ms, but the sampled clocks have no timely successes. Three losses make the minimum 37 ms. The gap across the command is at least 32 ms and breaks the chain. The first return decisions of status and reset match exactly. Lower error counts under loss also reflect later decisions.

## Post-hoc checks

An [additional standard-library diagnostic](../openskydive/flow/source_status_review.py) reads only the frozen record. The original gates stand.

- All 28 lost timely sham successes came from sources captured while the target was unavailable. In 18 cases it was still unavailable when proposed. If success also requires valid coordinates at capture and proposal, both sham and status have 107 timely successes.
- For a delayed move, hold the target steady for **only this return**. Keep all earlier history and the same clocks. Compare every delivered RGB digest up to and including dispatch. Each of the 18 remaining ordinary veto errors has an identical observed prefix in a world where the original coordinate succeeds. The same holds for all remaining veto motion errors under other transports. A deterministic policy must wait, abstain in both cases, or get another signal to distinguish these worlds.
- In historical layout 4 on the inner return, captures at +11 and +19 ms show C at (28,92). The first proposal comes at +17 ms, then C moves to (120,76) at +21 ms. The second agreeing result arrives exactly at dispatch, +25 ms. It describes an earlier position. In layout 19 another move at +22 ms defeats an agreeing read arriving at +24 ms.

## Reproduction

The independent forecast used grey 128 because the protocol left the precise grey open. That changed 356 source digests relative to grey 100, with identical readings and scores. Matching the shade allowed verification of 681,948 deliveries, 46,080 proposal-stream digests, 129,024 arm scores and 416 groups on the same design.

The record covers 9,216 trajectories and 18,432 returns including hidden controls. The design stores commands, source clocks, RGB digests per scenario, hit lists per digest and delivery plans by transport. Each proposal stream hashes ordered arrival time, target, coordinates, supporting source and its start. Uncompressed SHA-256 is `2fd79d968398105dc83dabffd7103fb2bcf059e50a951012c3f8c09c8a2975b9`. Verification regenerates the entire record byte for byte.

**Follow-up correction.** The first pre-dispatch diagnostic checked a simulator replay flag. Removing all such flags changed none of 14,560 audited intervals, but a forged flag could hide a constructed conflict. Rechecks now deduplicate by observable source and channel, treating inconsistent repeats as a conflict. Full regeneration gives the same bytes. In a separate sensitivity check, changing grey 100 to grey 160 made the green-only slow channel yield 16 wrong dispatches instead of zero in each stratum's 64 ordinary masked windows.

```sh
python -B -m openskydive.flow.source_status --verify research/flow/source_status.json.gz
python -B -S -m openskydive.flow.source_status_review
python -B -m pytest -q tests/test_flow_source_status.py tests/test_flow_source_status_scene.py
```
