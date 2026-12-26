# Recall · Binding multiple windows to new names

[简体中文](./RECALL_ALIASES.md) · [Previous live sessions](./RECALL_DENSE.en.md) · [Model](../openskydive/recall/aliases.py) · [Benchmark](../openskydive/recall/alias_bench.py) · [Independent scoring](../tests/test_recall_aliases.py)

We recommend evaluating the 32-dimensional character embeddings with INT8 persistent state alongside an explicit dictionary. The learned model retained 15 bindings through 128 rounds and a final sweep of all names. Reducing persistent storage from 49,152 to 12,292 bytes per session preserved the scores. The dictionary also passed every trial. These results do not establish a benefit over an explicit table.

## Addresses and scope

Bind 春光 to mail and 春影 to the calendar. A verified replacement for 春光 should leave 春影 unchanged. A query for an unbound 夏光 should return WAIT. The adapter accepts two-character names from two 32-symbol alphabets. Other strings are rejected.

The caller supplies the bind or read operation, name and eligibility. Foreground probabilities supply values. Two normalized learned character vectors a and b form a flattened outer-product address k. The query compares 12 window scores with a learned null score.

```text
k = vec(a bᵀ)
M ← M + k (v − kᵀM)ᵀ
answer = argmax([kᵀM, null])
```

Address similarity is the product of character similarities, so the second character can distinguish names with the same first character. A neural session retains only the matrix and an optional scale. At width 32 the model has 2,050 parameters and 1,024 × 12 state elements. The address dimension equals the number of possible names. Inputs still rely on two fixed alphabets, structured commands and 12 foreground classes. This isolated memory test does not evaluate free-form language, visual discovery, asynchronous preemption or clicking. The existing Delta and VerifiedMemory interfaces are unchanged.

## Data and scoring

- The parity of the two character indices splits training and evaluation names. Test characters are familiar, while combinations are held out. All 512 held-out names occur in the standard set, including 510 with at least one binding. An unbound name can be known in a different session.
- Training uses synthetic one-hot foregrounds, six initial bindings, four replacement attempts and eight queries per sample. Each of seeds 7161, 7162 and 7163 uses 600 batches of 32 with identical sample order across variants. The untrained control keeps its random initialization.
- Evaluation resamples the [120 Edge saves](./recall/continuous-reuse.json.gz) with replacement. Revalidate original timing and terminal evidence on committed writes. Feed stored eligibility and Reader scores to the model. Compute expected answers independently from content integrity and supersession. The 48 valid and 72 invalid records are reused offline, with no additional browser actions.
- The standard set covers 2, 4, 8 and 12 names over 32 rounds. A separate long set covers 15 names over 128 rounds. Each count includes random names, shared first characters and shared last characters with 32 pairs per condition. Partners differ only in their first foreground binding.
- Rounds alternate valid and rejected updates, then query the affected name, an untouched protected name and an unbound name. A final sweep reads every binding and the unbound name. Strict success requires every answer and abstention to be correct. Three training seeds share the same 768 standard and 192 long trajectories. The explicit dictionary stores eligible foreground predictions by name and runs once.

| Variant | Standard 16 / 2,304 | Standard 32 / 2,304 | Long 16 / 576 | Long 32 / 576 |
|---|---:|---:|---:|---:|
| Concatenation + Delta | 498 | 606 | 0 | 4 |
| Outer product + accumulation | 0 | 0 | 0 | 0 |
| Untrained outer product + Delta | 1,274 | 1,638 | 108 | 188 |
| Trained outer product + Delta | 2,262 | 2,304 | 354 | 576 |
| Same weights with packed state | 2,262 | 2,304 | 355 | 576 |

The dictionary passed 768/768 and 192/192. On the long set the 16-dimensional FP32 model passed 190/192 random, 66/192 shared-prefix and 98/192 shared-suffix sessions. Similar names were the main failure condition. Accumulation struggled with replacement. Concatenation uses less state, so that comparison also changes capacity. The 32-dimensional follow-up was added after the initial experiment. The long set uses a separate task seed of 31991. The report distinguishes round checks (`full`), the final sweep (`all_final`) and their intersection (`strict`).

## Storage and timing

After each permitted write, symmetric INT8 storage uses one FP32 scale per session derived from its maximum absolute value. Arithmetic uses FP32 after unpacking. Rejection preserves the exact stored bytes. On the standard set with 32-dimensional embeddings, median read time rose from about 0.158 to 0.183 ms and write time from 0.272 to 0.410 ms. These are medians of first-trajectory single-thread CPU P50s across groups and seeds on a shared machine. Avoid timing comparisons across widths measured at different times. Values exclude capture, language, receipt checks and actual input. State bytes exclude temporary buffers, parameters and framework overhead. Packing changed which queries failed at width 16, so error-free compression is not guaranteed.

[Standard 16](./recall/aliases-16/report.json) · [Long 16](./recall/aliases-16/long/report.json) · [Standard 32](./recall/aliases-32/report.json) · [Long 32](./recall/aliases-32/long/report.json). Each adjacent `rows.json.gz` contains names, source indices, per-round predictions and final reads. Tests reconstruct labels from the source journal without weights. Training and evaluation write to local `artifacts/recall/aliases-*` directories.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -B -m pytest -q tests/test_recall_aliases.py
foreach ($width in @(16, 32)) {
    & $py -m openskydive.recall.train_aliases --width $width
    & $py -m openskydive.recall.alias_bench --width $width
    & $py -m openskydive.recall.alias_bench --width $width --long
}
```
