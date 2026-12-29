# T3 · Can a better onset timestamp still change where the drag ends?

[中文](REVISION_EVAL_T3.zh-CN.md) · [Registration](REVISION_EVAL_CLOCK_ACTION.zh-CN.md) · [Measured T1](REVISION_EVAL_T1.en.md) · [T2 writer](REVISION_EVAL_T2.en.md) · [Counts](revision_evidence/clock_action/rates.csv) · [Paired intervals](revision_evidence/clock_action/paired.json)

**At T1's original admission steps, using estimated onset times increased successful clock pairs from 209 to 254 out of 384, compared with the fixed calibration.** This gain of 45 pairs is +11.72 percentage points, paired 95% interval +7.29 to +16.41. The new method won 20 scenes, tied 28 and lost none. Requiring all 16 branches of a sentence to succeed raised the count from 2/48 to 4/48.

This offline diagnostic was proposed after seeing T1 and T2. It reuses the T1 scenes. There are no new independent cases, training, language calls, desktop inputs or live timing claims.

## Changing only the time selector

All 96 sentences use their original measured predictions and admission steps. We preserved frame times, swaps, action lag, the permission light, frozen models and WAIT while pending. T2 wrote each of four historical streams once per sentence. Each policy ran a separate synthetic closed loop using its own issued commands and feedback. Messages arrived 100 or 200 ms after the drag reached the center. Only an admitted time classification changes the active selection rule. Earlier commands take effect in FIFO order, with due effects settled before new messages at a shared step.

Independent scoring first matched all 3,072 original learned and nearest trajectories on proposals, guarded and issued actions, pending state, selection, reading and final outcome. Only then were the two added policies scored. There were 6,144 four-policy episodes and 768 reachability checks. A successful continuation existed for 638 branches and was impossible for 130. Results below cover 48 timed sentences with 10,000 paired whole-sentence resamples, seed 29122026, and percentile intervals. Selection omits duplicate future swaps.

| Method | Both selections /192 | Single /768 | Both completed /384 | All 16 /48 | 100 ms /192 pairs | 200 ms /192 pairs | Wrong drop | Late | Unfinished |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| T2 estimated onset | 192 | 638 | 254 | 4 | 192 | 62 | 0 | 20 | 110 |
| Saved time, reference +32 ms | 167 | 589 | 209 | 2 | 150 | 59 | 46 | 20 | 113 |
| T1 learned gate | 166 | 588 | 211 | 3 | 154 | 57 | 45 | 19 | 116 |
| Nearest saved time | 139 | 536 | 155 | 2 | 94 | 61 | 104 | 21 | 108 |
| Prior T1 uniform clock | 0 | 299 | 0 | 0 | 0 | 0 | 305 | 12 | 158 |

Estimated onset gained 43 pairs over the learned gate, +11.20 points with an interval of +7.03 to +15.89. It gained 99 pairs over direct nearest, +25.78 points with an interval of +20.31 to +31.51. Uniform timing is a previously observed comparator. For the 32 other explicit sentences onset solved 454/512 branches. The original misclassification of one non-time request as a time request remained in effect. The 16 ambiguous sentences have no success score. Each arm issued 100 releases on 7 sentences.

## Why 130 branches still failed

Estimated onset solved all 384 distinct selection opportunities. The 768 resulting command tapes matched the prior T1 reference that supplied the correct event ordinal at actual admission. All 130 failures were on 200 ms arrivals. This reference measures how the original controller handles the correct ordinal.

For a separate optimistic limit, fix every command through the wait before admission, including movement still in flight. From the admission step assume full knowledge of the target, swap, permission and physical lag. One horizontal move is possible per step. Release uses its own step, cannot be issued before permission and must take effect by step 16. The judge searches possible release steps, constructs a witness where reachable, and checks it in the original environment. This information never enters the policies.

Given these fixed prefixes, at most **638/768 branches, 254/384 pairs and 4/48 whole sentences** could succeed. Every successful branch had a witness. The remaining 130 lacked sufficient time. Changing movement before the reply or obtaining a reliable answer earlier can change this limit.

Consider the first such timing contrast by index. Sentence 2 (rank 1), history 1, no swap and clock 0 issued `1100002222223000` for early receipt and `1111000022222222` for late receipt. Digits 0, 1, 2 and 3 mean WAIT, left, right and release. At early admission on step 6, two left moves were already issued. Six right moves allow release on step 12, effective two steps later at 700 ms. At late admission on step 8, four left moves had been issued. Eight right moves would allow release no earlier than step 16, effective on step 18 at 900 ms. The last issue step is 15 and the deadline is 800 ms, so there is no release in the late tape. Both cases are included above.

## Correction and verification

The initial CSV round-trip check caught an error in the auxiliary field `same_as_true_outcome`. The original exporter compared in-memory integer outcomes with CSV strings and counted zero agreements. The initial files and source are retained in local commit `12307ff`. See the [original hashes](revision_evidence/clock_action_erratum/archive.json), [statistics](revision_evidence/clock_action_erratum/selection.original.json) and [certificate](revision_evidence/clock_action_erratum/verified.original.json). An independent per-branch comparison corrected that field to 768 and updated the [certificate](revision_evidence/clock_action/verified.json). No model or simulation was rerun for this correction. Tapes, choices, main results, intervals, source and lock were untouched.

Run these standard-library checks from the repository root. The first recomputes counts. The second compares all 768 branches and verifies the unique correction against the original hashes.

~~~text
python -m openskydive.revision_memory.clock_audit_action verify
python -m openskydive.revision_memory.clock_audit_action_erratum
~~~

The frozen `formal` mode is retained for historical audit and still contains the export type mismatch. Avoid using its uncorrected auxiliary value. With matching local checkpoints and runtime locks, `python -m openskydive.revision_memory.clock_audit_action replay` reconstructs all four arms on CPU from recorded T1 predictions and admission times, compares each row against the corrected records and makes no language calls.
