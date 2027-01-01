# How many placements can a different locator recover after a question?

[中文](REFER_NCC_DIALOG.zh-CN.md) · [Primary protocol (中文)](REFER_EVAL_PROTOCOL.zh-CN.md) · [Development observations](REFER_VISION.en.md)

1 January 2027 UTC. Supplement registered after observing frequent rejection of correct candidates on 32 synthetic development groups and before generating either formal image set or the formal dialogue. The primary dialogue study always uses learned vision. To test whether localization still limits a correct exchange, add the following paired replays. All primary samples, policies, criteria and clocks remain unchanged.

Use the new style, fresh replies, a 600 ms scripted delay and the original marker order. Keep the first utterance and reply, marker reader for seed 40211, and the same measured query bank. Substitute the normalized cross-correlation (NCC) locator and charge its own measured binding and lookup time. Preserve calibrated score and margin thresholds. A branch has no access to future answers and cannot choose the better result per case.

| Segment | Comparison | Extra trajectories |
| --- | --- | ---: |
| `ncc_main` | Six original policies, each on 96 groups × 6 scene changes × 2 queue delays | 6,912 |
| `ncc_oracle` | Correct semantics with the same language, question and reply delays | 1,152 |

The main diagnostic is the change in strict completion for `raw_ask`, which asks when the original answer is uncertain, on the **40 groups requiring a question with a resolvable answer**. Subtract learned reranking from NCC. Weight all 12 branches within each group equally. Resample whole groups with replacement 10,000 times using NumPy seed 31122027. Report the difference and its 2.5th and 97.5th percentiles. When a requested target has disappeared, appropriate stillness earns no placement credit.

Also report 48 initially explicit groups, 28 groups with shape replies, and all 96 under correct semantics. Keep strict completion and erroneous terminations separate for every policy and the oracle. Identical predictions of cancel or hold bypass the locator and should remain unaffected. A locator cannot correct an erroneous intent to cancel or hold.

These 8,064 auxiliary replays add no independent groups, language calls or visual queries. The result informs which component deserves further study.
