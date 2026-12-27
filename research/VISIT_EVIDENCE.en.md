# visit01 · How to check each visit

[简体中文](VISIT_EVIDENCE.md) · English · [Findings](VISIT_IDENTITY.en.md) · [Tables](VISIT_TABLES.md) · [Execution](VISIT_EXECUTION.en.md) · [Episodes](online/visit01.jsonl.gz) · [Statistics](online/visit01.json) · [Read-only recount](../openskydive/visit_study/recount.py)

## Finding the original records

The compressed archive contains UTF-8 JSONL. Line 1 binds the collection plan, environment, versions, resource checks, supervision receipts, file digests and numerical checks. The next 96 lines follow actual episode order. Each row's `spec` describes the layout and planned intervention; `requests` holds both independent requests. In the statistics file, `episodes` contains event assessments and six rule outputs, `comparisons` contains within-group, across-wave and level comparisons, and `timing_ms` contains the original timing distributions.

After line 1, compare episodes 1 and 3. The former's visit list grows from empty to `[B]` to `[B,B]`; the latter's stays empty. Each has two trusted left clicks and two `accept` verdicts. All four calls received the same 15 FP32 values bit for bit. The original outputs in [class order](../openskydive/relay/model.py#L10-L13) were:

|Class|Logit|Probability|
|---|---:|---:|
|`accept`|6.581986427307129|0.9999767541885376|
|`wait`|−5.517335891723633|5.5631526265642606e-06|
|`retry`|−4.361530780792236|1.76717912836466e-05|

For the right count in the wrong order, see episodes 29 and 68, both clicking (592,304) twice. The first click was ignored. Counting from 0, the only pooled value to change was item 24, the active score for L, from 2.777836016321089e-05 to 2.781700277409982e-05, still at cell 468. The second click visited B with every pooled score and cell unchanged. Thus `pooled` counted only the first request in both waves. [Effect](../openskydive/relay/model.py#L43-L61) takes the target button, target active score and four state scores on each side. The changed non-target score never reached its input.

## How to check a visit

Find the row by episode number and follow `B₁ → V₁ → B₂ → V₂`. Each before image starts a new localization. Compare `point` with the trusted left click delivered to the page. Then compare `pre` and `post` for each of `clicks`, `log` and `opens` in order. Each request must preserve the previous prefix. A target hit with an `applied` event must add one corresponding visit. An `ignored` event must leave the list unchanged. Keep both entries even when their letters are identical.

`AA`, `AI`, `II` and `IA` describe the planned interventions. Scoring recovers both flags from observed events and visit increments before checking the plan. Contradictions are unknown. Off-target hits retain their actual destinations; omissions are counted separately. `ready_after` checks whether the target is active and ready after processing. This can already hold when the request begins.

### Two comparisons

- Full episode: fix wave, layout, orientation, target and both actual coordinates, then form classes of identical evidence. Each class gets one answer. The most frequent label gives the match count with guessing; unanimity counts items with an unambiguous label. Only groups with all 4 paths complete contribute to the unanimity count.
- Through the current request: request 1 cannot see request 2. In addition to images and model evidence, `history` includes the scenes and clicks delivered so far, the target hit and original window of the current event, and previous events and visits. The current `outcome` and visit increment are reserved for scoring. The post-action snapshot follows the verdict, so this layer is retrospective.

[Prefix inputs](../openskydive/visit_study/recount.py#L154-L194) exclude fault assignments, episode IDs, clocks and future requests. For N complete pairs with K identical-input conflicts and no reused endpoints, forced answers can match at most `2N−K` items. At most `2N−2K` items can be answered without errors. Different pairs may share an input, so the [four-path calculation](../openskydive/visit_study/recount.py#L255-L289) separately groups all identical inputs. Here the bounds happened to agree at each level.

### Timing

Each request starts at `query_start` and includes a fresh capture, inference and localization. `issue` and `sent` bracket the original dispatch call. `accept` is the return time of an original acceptance. `end` includes evidence collection. Each episode begins at reset and spans both requests. Durations use one host clock and the strict `<30 ms` threshold. Missing observations stay in the planned denominator. The activity strip, internal records and unsampled browser states between captures provide different kinds of evidence.

Timestamps are relative integer nanoseconds on the host. Each image has 8 timestamps: start, CDP return, decode completion, preparation, forward, pooling, delivery and localization. The [interval check](../openskydive/visit_study/timing.py#L34-L73) requires nonnegative disjoint segments summing exactly to the interval from request start through evidence collection. Fresh pre-action and post-return captures are bound by sequence and role. The page waits for two callbacks after each reset and each dispatch return.

## What can readers verify publicly?

From the research branch root, the Python 3.12 standard library suffices to inspect full-episode classes, per-request pairs and gaps in the published archive. The script checks the compressed digest, order and episode bytes before validating the event prefix and current visit on each side. It opens no browser, loads no model and writes no file.

```console
python openskydive/visit_study/recount.py
```

For example, inspect `B → prefix → 2 → pair_bounds → history`. The conflict count, forced upper bound and error-free upper bound should be 24, 24 and 0. The corresponding `exact → history` gives 24 classes, at most 24 forced matches and 0 unambiguous items. At `C → prefix → 2` the same level has 12 conflicts, 36 classes, at most 36 forced matches and 24 unambiguous items.

To locate the first counterexample, run this snippet from the same directory. It checks each target event, click and visit increment and compares full RGB digests. Expect `11`, `10`, `00` and `01` in order, with two original acceptances on every line. The comparison covers only the first 4 episodes.

```python
import gzip
import json
from hashlib import sha256
from pathlib import Path

data = Path("research/online/visit01.jsonl.gz").read_bytes()
assert sha256(data).hexdigest() == "c26b895c3e1d9a75d4bb868333fa522d6ebd72d872157532e707b7aaf250e186"
signatures = set()
for line in gzip.decompress(data).splitlines()[1:5]:
    row = json.loads(line)
    qs = row["requests"]
    assert row["spec"]["goal"] == "B" and len(qs) == 2
    assert qs[0]["post"] == qs[1]["pre"]
    signatures.add(tuple(q[k]["rgb"] for q in qs for k in ("B", "V")))
    bits = ""
    for q in qs:
        a, b = q["pre"], q["post"]
        assert q["point"] == [144, 208]
        assert b["clicks"] == a["clicks"] + [[144, 208, 0, True]]
        event = b["log"][-1]
        assert b["log"] == a["log"] + [event] and event["event"] == "B"
        delta = {"applied": ["B"], "ignored": []}[event["outcome"]]
        assert b["opens"] == a["opens"] + delta
        bits += str(len(delta))
    print(row["spec"]["episode"], bits, [q["effect"]["verdict"] for q in qs])
assert len(signatures) == 1
```

A full Git checkout with project dependencies and the frozen commit can also check the [archive](../openskydive/visit_study/archive.py#L352-L395). The `--git` option checks collection sources, files and imports. This read-only command creates no official results.

```console
python -m openskydive.visit_study.archive --git
```

The public archive includes each frame's 29 scores and cells, prediction, every Effect input and raw output, events, clocks and binary digests. Complete images, grids, weights, raw board readings and visual replay stay on the original host. Readers can check consistency among public records. Comparing the actual image bytes and replaying real weights require the original host materials.

## Original host checks

Collection was frozen at `ff5a36ef0586763cb6105b93e883b20f2d1b19a1`. Python 3.12.13, Edge 159.0.4402.78 and Torch 2.12.1+cu132; Torch, OMP and MKL used 1 thread each, OpenCV was configured for 32. CUDA was hidden and uninitialized. Each wave started a separate isolated headless page with network interception, 960×576 resolution, device scale 1, JPEG quality 92 and `optimizeForSpeed=true`. No personal desktop was observed.

The resource ledger records relative times and eligibility flags for 574 board samples. Check 87 first met both conditions. The qualifying board streak lasted 30.5542903 s, with 15% peak utilization and at least 29693 MiB free. All 102 subsequent checks were present. System CPU busy time during the active interval was 8.907040062232594%. Across all samples, peak temperature was 54.63°C and minimum free memory was 29589 MiB. These system and board readings cannot be attributed to one process.

1. Following 129 synthetic tests and file checks, collection received [separate approval](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8113556462). The sole formal supervisor ran during 2026-12-27 06:12:07.636570–06:14:13.773632 UTC and exited with status 0. [Collection was released](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8113621033). It preserved 99 originals, 1824 journal entries, 425 source files and a list of 129 imports.
2. The [independent audit](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8114424480) ran seven sequential steps during 07:08:09.168991–07:09:29.436403 UTC, including 134 archive tests and offline replay, then [released the slot](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8114539773). Only five digest locations were filled in the publication code.
3. A scheduling update followed [publication approval](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8114940092). The unused plan was preserved. A [fresh review](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8115085917) and [new confirmation](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8115127737) bound the same slot and ten sequential checks. Each of the official archive, statistics and local ZIP must be created once and match its reviewed copy byte for byte.

The official checks ran from 07:58:10.006860 to 08:04:35.263433 UTC. All ten supervised steps exited with status 0, followed by [release of the slot](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8115467780). All three files matched their reviewed copies byte for byte. We checked 17 supervision receipts and their logs across both phases. Final receipt SHA-256: `2c865843f48aa9c3177cd1e3a940fdc31f07676d80057116c6eef16bff64e51f`. The full CPU suite had 3909 passes and 2 skips in 223.19 s. The skipped GPU tests were `test_graphs_replay_isolated_sessions` and `test_real_qwen_stream`.

[Host replay](../openskydive/visit_study/local.py#L53-L145) covered all 384 frames, 11136 scores and 192 Effect calls. There were 30 distinct contents each for JPEG, RGB and complete grids, and 24 distinct Effect inputs. Each decode, FP32 grid, score and model output matched the recording. The maximum absolute differences from independent FP64 pooling and classification were:

|Quantity|Maximum difference|Per-item limit|
|---|---:|---|
|Pooled score|4.948161157480868e-07|`1e-5 + 1e-5 × abs(reference)`|
|Logit|1.5731541287422601e-06|`1e-4`|
|Probability|7.906827648174186e-08|`1e-5 + 1e-5 × abs(reference)`|

Cells, thresholds, localization, actions and verdicts all agreed. A separate `Decimal` softmax from the recorded logits gave a maximum probability difference of `7.9056758172954052770423738446033209076671798812217173E-8`. Checks covered 354 timing distributions, 24 groups, 144 within-group pairs, 48 across-wave pairs, 96 per-request pairs and every rule. Disclosure review covered 719 distinct text values and field names.

## Local replay and digests

The [viewer](../openskydive/visit_study/viewer.html) aligns four paths at their own request starts. The timeline reveals an image after decoding, marks coordinates at dispatch and reveals clicks and visits after the closing snapshot. Top summaries always show final records. In the expanded grid of 16 images, compare image numbers only within a column. Switch goals or waves and inspect 11 input levels, request pairs, raw outputs and six rules.

Offline checks covered 24 groups, 192 request panels, 384 frames and corresponding positions, 48 across-wave pairs, 96 per-request pairs, 528 level comparisons, 8906 clock positions and 4608 intervals. Wide and narrow views in both languages included the main view, frame grid and per-request pairs in 12 screenshots. The [local bundle](../openskydive/visit_study/replay.py#L57-L116) contains one HTML file and 30 lossless PNGs. All digests below use SHA-256.

On narrow screens, scroll the per-request table horizontally for verdicts and current visits. We also compared 12 pairs of viewer screenshots from audit and publication. Of these, 9 matched byte for byte. `en-375.png`, `en-grid-1510.png` and `zh-CN-grid-375.png` differed at 227, 41 and 28 pixels respectively, with maximum absolute channel differences of 32, 1 and 1. The cause is unknown. The visual verification records matched. These screenshots check the viewer only. All 384 experiment frames were verified against the originals from collection.

|Item|Bytes|Digest|
|---|---:|---|
|`visit01.jsonl.gz`|74652|`c26b895c3e1d9a75d4bb868333fa522d6ebd72d872157532e707b7aaf250e186`|
|Uncompressed, 97 lines|766131|`8e19b960409c4bafd1b280a4c6865c82d9ea84204f3143c1499bee94b1fc09be`|
|`visit01.json`|700297|`1b77a21016142bfa5582ca6ceb6a0beb63328d740755c1e96d870bb5b12c9073`|
|Local `visit01.zip`|5072950|`85096fc865720dd631849f16dffe736676c21f43c534125b7747f4c449b4983e`|

Original `observer.pt` digest: `21bd8fc18b235bebf09edc70d2e63f7548423c772d7d16a0e6fbaa5d78a853e1`. The study used only the original `open` path. It did not test external effects, save integrity, language models, a real desktop or physical refresh between captures.
