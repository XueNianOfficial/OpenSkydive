# Tempo independent evaluation and reproduction

[中文](TEMPO_EVAL.zh-CN.md) · [Decision rules](TEMPO_DESIGN.en.md) · [Registered protocol](TEMPO_EVAL_PROTOCOL.zh-CN.md) · [Verifier](../tools/tempo_evidence.py) · [Public results](tempo_evidence/results/)

**Neither candidate qualified.** Learned pacing sometimes released the copy before the new request arrived. Agreement between two language models prevented many unintended terminal actions but blocked many clear requests too. The offscreen editor starts with a copy already held. Pickup and the preparation phase are scripted.

## A · When to move with correct semantics

Each method faces 3,456 ordinary and 41,472 revision branches. All nine methods solve all ordinary trials by the deadline. Raw counts put equal weight on swap and no swap. The primary analysis uses current swap probabilities 1/6, 1/2 and 5/6 for the three history strata. U averages ordinary success minus the fraction of time consumed with revision success.

| Pacing | U | Ordinary effect, mean ms | Revision success | Clear revisions |
| --- | ---: | ---: | ---: | ---: |
| No delay | 0.58351 | 527.26 | 82.61% | 77.95% |
| One tick | 0.60236 | 510.07 | 84.23% | 80.38% |
| Two ticks | 0.60963 | 494.97 | 83.80% | 80.64% |
| Three ticks P3 | 0.64591 | 496.18 | 91.20% | 86.81% |
| Four ticks | 0.62760 | 520.14 | 90.54% | 85.81% |
| Visible change rule | 0.64674 | 493.87 | 91.08% | 86.62% |
| Same-information table | 0.64724 | 493.85 | 91.18% | 86.77% |
| Retrained without history | 0.64591 | 496.18 | 91.20% | 86.81% |
| Learned, primary seed 95131 | 0.64269 | 493.96 | 90.28% | 85.90% |

All columns use primary weights. The learned policy's paired U difference against P3 was −0.003219, 95% interval [−0.006032, −0.000442]. Against the table it was −0.004557 [−0.006904, −0.002279]. Retraining without history tied P3 for the primary initialization. The two additional learned seeds gave 0.63817 and 0.64259. Independent and reversed histories reduced primary learned U to 0.63490 and 0.62711. The table fell to 0.63979 and 0.63234. P3 retained 0.64591. The table's small lead in the primary condition does not establish a general historical pattern. [Primary](tempo_evidence/results/A-summary.json) · [95137](tempo_evidence/results/A95137-summary.json) · [95141](tempo_evidence/results/A95141-summary.json)

Unweighted successes numbered 37,406 for learned pacing, 37,824 for P3 and 37,794 for the table. Learned pacing recovered 254 and lost 672 branches relative to P3. The corresponding counts against the table were 164 and 552. All 270 erroneous drops in learned pacing followed releases committed before a tick-seven receipt. Among 312 precommitted terminal branches, 36 had already taken effect before receipt. These branches clustered in 17 scenes with replicated delays. P3 and the table had zero such commitments. Both clocks succeeded on 2,826/4,608 timing pairs for learned pacing, 2,880 for P3 and 2,946 for the table. Their unweighted ordinary P95s were 650, 700 and 650 ms respectively. [Stratified counts](tempo_evidence/results/A-counts.csv.gz)

## B · Classification versus physical effects

One real inference per sentence, 144 total. The first two columns score language. The last two replay each observed delay under four receipts, three histories and eight physical cases with primary weights and learned pacing. Clear strict completion requires both correct meaning and timely effect. Ambiguous terminal actions include those already in flight.

| Decision | Correct clear / 96 | Specific answer on ambiguous / 48 | Strict clear completion | Release or cancellation on ambiguous |
| --- | ---: | ---: | ---: | ---: |
| Original answer | 95 | 28 | 91.40% | 42.25% |
| Highest of six probabilities ≥ 0.90 | 79 | 8 | 76.07% | 14.76% |
| Lexical veto | 56 | 10 | 54.43% | 18.68% |
| Clarity only | 80 | 14 | 77.35% | 22.64% |
| Agreement | 74 | 11 | 71.69% | 18.68% |
| Universal deferral | 0 | 0 | 0.00% | 0.95% |

Agreement minus original reduced erroneous terminal effects on ambiguous requests by 23.57 percentage points, 95% paired interval [−35.59, −12.33]. It also reduced strict clear completion by 19.70 points [−27.50, −12.49], exceeding the two-point tolerance. The fixed confidence threshold performed better than agreement on both endpoints. This is a secondary observation and the six-way scores are uncalibrated on real users. Even universal deferral cannot prevent a precommitted release. Under P3, universal deferral had zero ambiguous terminal actions and zero strict clear successes. [Confusion matrices](tempo_evidence/results/semantic.json) · [Weighted estimates](tempo_evidence/results/B-summary.json)

The unweighted replay had 4,608 ambiguous branches per method. Releases and cancellations respectively numbered 1,184 and 768 under original answers, 478 and 384 under agreement, and 296 and 384 under confidence. Universal deferral still released 44 times, all signed before receipt. Strict clear completions out of 9,216 were 8,454, 6,626 and 7,032 for original, agreement and confidence. All shared the same observed adoption tick. No inference-speed claim follows from disabling a guard. [Replay counts](tempo_evidence/results/B-counts.csv.gz)

**The foreground uses separate denominators.** Each sentence has a designated receipt and history. P3 and learned pacing are crossed with original and agreement, eight variants each. Learned pacing gave 700/768 and 548/768 strict clear successes respectively, with 164/384 and 72/384 ambiguous terminal outcomes. P3 gave 710/768 and 556/768, with 166/384 and 72/384. All 4,608 live records matched corresponding replays exactly, including proposals, guarded actions, dispatches and vetoes. [Foreground](tempo_evidence/results/foreground.csv.gz) · [Messages and candidate scores](tempo_evidence/results/calls.csv)

## Timing and interrupted run

| Interval, ms | P50 | P95 | Maximum |
| --- | ---: | ---: | ---: |
| Host receipt to language answer | 84.50 | 133.27 | 214.55 |
| Small classifier | 2.37 | 4.82 | 6.54 |
| Host receipt to both decisions ready | 84.55 | 133.36 | 214.60 |
| Host receipt to actual adoption | 100.04 | 150.16 | 250.06 |
| Foreground work per 32-way tick | 5.62 | 8.53 | 30.32 |
| Writing the 24-frame prefix | 56.30 | 70.45 | 113.09 |

All 2,304 ticks met the 50 ms schedule. Adoption took two, three, four or five ticks in 123, 18, 1 and 2 cases respectively. The first post-warmup measured answer returned after 124.25 ms. The remaining 143 had median 84.48 ms and P95 133.28 ms. The foreground includes offscreen RGB, motor computation, interlocks and simulated dispatch. Local frozen Qwen3.5-4B BF16 was configured for SDPA. Startup indicated reference PyTorch implementations for convolution and the gated delta rule. The batch excludes desktop capture, speech and application response. Its timings cannot establish single-stream desktop performance.

The collection session was interrupted. The original directory contained 144 independent compressed files without the worker's closing report. Neither a matching live process nor a complete exit log was found. **Worker metadata, load, warmup and total wall times and exit status remain null.** The pre-recovery inventory covers 144 records and five files without answers and has digest `0f821155…59e1e46`. A later inventory cannot prove bytes had not changed before recovery.

Before unblinding, recovery verified source and model file hashes, complete single-member gzip files, IDs, schedule, serials 4–147, retokenized lengths, vocabulary winners, six logits, three-way mean probabilities, lexical features, all gating decisions and each tick's proposals and dispatches. It did not run either language model again. This checks consistency of saved records and cannot prove every neural forward operation independently. The derived report SHA-256 is `c2b529dd607d235cb13d62909d22e1137b530185aa08b017bd365c11be093874`. Original files were untouched. A separate unblinding step then replayed the frozen motor and scoring functions against every foreground record. [Recovery](../tools/tempo_recover.py) · [Report](tempo_evidence/results/recovered.json) · [Timing traces](tempo_evidence/results/responses.jsonl.gz)

## Verification

From the repository root with Python 3.12 and NumPy, without PyTorch, model weights or network access, run

```powershell
python -m tools.tempo_evidence
```

The grouped counts cover 749,952 branches. A has 404,352, each additional seed has 89,856 and B has 165,888. The foreground subset is not added twice. Within each scene, history stratum, swap status, method and trial type, preserve integer counts. Apply swap versus no-swap masses of 1 to 5, 3 to 3 and 5 to 1. Resample whole scenes or the applicable 96/48 sentence subgroup 10,000 times with seed 31122026. Compare the resulting intervals and decisions with saved values. Raw counts do not directly yield the weighted rates. Intervals describe variation among these cases. All published evaluation items have been unblinded.

The complete local archive retains the four individual branch ledgers and original timing records. With that archive, use `python -m tools.tempo_evidence --ledger artifacts/tempo/judge/recovery01/accepted01/replay` to regenerate and byte-check the integer table. [Dedicated recovery](../tools/tempo_recover.py) requires the original records and local model files. Separate `capture`, `recover` and digest-bound `score` stages use fresh destinations. This recovery inventory is specific to these interrupted records. A new run cannot reproduce historical wall times.
