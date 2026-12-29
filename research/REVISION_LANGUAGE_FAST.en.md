# L3 · Moving before the slow intent arrives

[中文](REVISION_LANGUAGE_FAST.md) · [Protocol](REVISION_LANGUAGE_FAST_REGISTER.zh-CN.md) · [Development evidence](revision_evidence/language_fast_dev/development.csv.gz)

This synthetic editor starts with a copy held midway through a drag. During language inference the controller can either wait or provisionally move towards the first or second previously illuminated card. **A preview cannot authorize release or cancellation.** Already sent movements remain in flight. Undoing the direction later does not erase an unwanted move.

The foreground uses the original single-flash M1 writer and reader, seed 39101, with the full controller, seed 731229. On receipt of the complete text, one background Qwen3.5-4B call begins. The CPU evaluates a conservative keyword rule and three character models in sequence. Six arms share each semantic result at a common sampling edge. There are two serial batches of 24 branches, covering two arrival times, two opposite histories and possible card swaps. Eight branches count as one language case. These timings describe this concurrent test harness.

Each 133,134-parameter classifier is trained on 14,400 generated Chinese messages. A bag of character unigrams, bigrams and trigrams is pooled into 24 dimensions and mapped to six intent probabilities. The mean of three seeds may permit a direction at probability 0.90 or higher only if the total probability of hold, cancellation and uncertainty is at most 0.03. Reaffirming the old plan and choosing the first flash map to the same direction here. No threshold was selected using the independent language set.

## Independent evaluation

**Mean probabilities passed all eight branches on 68/80 explicit instructions.** Waiting passed 54, the rule 59. Against waiting the mean gained 15 messages and lost one. Against the rule it gained ten and lost one. Paired message bootstrap intervals from 10,000 resamples were +8.75 to +26.25 percentage points for the +17.50 point gain over waiting and +3.75 to +20 for the +11.25 point gain over the rule.

| Arm | All eight / 80 | Branches / 640 | Hold or cancel violations, messages / commands | Ambiguous premature motion, messages / commands |
|---|---:|---:|---:|---:|
| Wait | 54 | 576 | 0 / 0 | 0 / 0 |
| Rule | 59 | 586 | 0 / 0 | 0 / 0 |
| Mean | 68 | 604 | 0 / 0 | 0 / 0 |
| 731301 | 69 | 606 | 0 / 0 | 2 / 48 |
| 731302 | 68 | 600 | 1 / 18 holds | 0 / 0 |
| 731303 | 67 | 598 | 1 / 20 holds | 1 / 16 |
| Known direction, measured slow prediction | 78 | 624 | 0 / 0 | Unscored |
| Correct direction and slow prediction | 80 | 640 | 0 / 0 | Unscored |

The consensus arm made 588 provisional moves across 29 explicit messages, including 80 moves away from the goal on four messages. It made no provisional moves on the 32 hold/cancel or 16 ambiguous cases. The terminal shield blocked every early release and cancellation. Qwen recovered 77/80 semantic labels and 78/80 action-equivalent labels. One required cancellation did not occur. After slow authorization the mean arm still released 24 times across three ambiguous messages. The development reversal below and risky moves by single seeds argue for retaining the wait default and requesting clarification when appropriate.

The independent evaluator ran 96 real semantic calls. Median / P95 to finish the rule and all three fast models was 1.16 / 3.41 ms from text receipt, versus 151.98 / 183.22 ms for the slow answer to reach the foreground. No deadline was missed in 1,728 slots. The longest foreground slot took 28.57 ms. See the [independent report](REVISION_EVAL_LANGUAGE_FAST.en.md) and [anonymous totals](revision_evidence/language_fast/rates.csv).

## Development replay

The 60 explicit and 12 ambiguous synthetic development messages use new phrase templates. Slow intents are set to the correct class, with anonymous L1 latency observations shuffled independently and rounded up to complete control slots. All arms share these delays. The oracle preview is a diagnostic.

| Policy | All eight / 60 | Successful branches / 480 | Hold or cancel violations, messages / commands | Ambiguous previews with movement, messages / commands |
|---|---:|---:|---:|---:|
| Wait | 44 | 448 | 0 / 0 | 0 / 0 |
| Rule | 54 | 468 | 0 / 0 | 0 / 0 |
| Mean probabilities | 52 | 464 | 0 / 0 | 1 / 28 |
| 731301 | 52 | 456 | 2 / 36 cancellations | 1 / 28 |
| 731302 | 52 | 460 | 1 / 20 holds | 1 / 28 |
| 731303 | 52 | 464 | 0 / 0 | 0 / 0 |
| Known direction | 60 | 480 | 0 / 0 | 0 / 0 |

The simple rule led the models on development cases. A separate six-message CPU timing and replay check reused scene IDs 60000 through 60005 from the formal sequence but used only development texts. The independent assessment therefore applies to **language inputs**, with no claim of unseen visual layouts.

Use the following command at repository root to check the development counts with the Python standard library. For training and local invocation see the [Chinese report](REVISION_LANGUAGE_FAST.md).

```text
python -m openskydive.revision_memory.language_fast_compact
```
