# Cloud review · What can be used on main

[简体中文](CLOUD_REVIEW.md) | English · [Follow-up on pending actions](FLOW_DISPATCH.en.md)

> Update, 2026-12-29. This report describes the initial review. The [research index](README.md) now includes the additional experiments and counterexamples. Default reading and dispatch remain unchanged.

This tree retains the [original studies](https://github.com/XueNianOfficial/OpenSkydive/commit/c952f50ba998a4b8595890e89004af91f62c0124), cross-checks and counterexamples. Only the [two offline readers](FLOW_TILES.en.md) were selected for main. Existing models, dispatch permissions, defaults and input paths are unchanged.

## When to reuse a detection

The [band reader](FLOW_BANDS.en.md) rechecks the pixels across boundaries. The [shape and stripe reader](FLOW_MASK.en.md) keeps disabled candidates that could become eligible again. Retaining only previously enabled targets changed 784 proposal streams in the negative control.

The [parity replay](../openskydive/flow/tile_parity.py) runs both ports on the same 240 × 144 synthetic RGB sequences. It verifies input digests and delivery schedules, then compares ordered hits, individual proposals and the available records of recomputed regions.

|Archive|Sequences|Delivered frames|Reference proposals|
|---|---:|---:|---:|
|Bands|3,456|172,584|151,536|
|Shape and stripe|4,608|232,344|202,200|
|Total|8,064|404,928|353,736|

Both ports matched the reference, including any detector errors. The timing checks recompute archived statistics. They do not benchmark these ports. Widespread threshold changes, ambiguous targets and stale frames remain separate concerns.

## Why the decision path stays unchanged

|Study|Finding|Scope|
|---|---|---|
|[Source pairs](PULSE_SOURCE_PAIRS.en.md) and [coordinate changes](PULSE_CHANGE.en.md)|Pairing left 188 wrong first proposals. Filtering by changes cut first errors from 227 to 40 but lost 44–62 timely outcomes when selected sources were dropped.|The same 960 public Pulse05/06 windows.|
|[Cross-command memory](FLOW_SOURCE.en.md) and [status stripes](FLOW_STATUS.en.md)|Evidence from an old command increased wrong dispatches. Same-frame status helped but could not guarantee eligibility after queueing.|Two synthetic nested-return studies with separate controls.|
|[Pre-dispatch veto](FLOW_INSTANT_VETO.en.md)|In the dense, intact cell a veto prevented 121 wrong dispatches but also blocked 72 timely successes. Of these, 69 had an identical visible prefix to permanent changes at the deadline.|128 fresh layout and clock draws, 4,608 related windows. All four cells failed.|
|[Local lighting](https://github.com/XueNianOfficial/OpenSkydive/blob/e5aa30fb2c2e17b5c5dd0a9f26d3ee68c2b991a8/research/FLOW_GAIN_CONTROLS.en.md)|Local differences cannot separate identical pixels with conflicting labels. Neither stricter support condition retained enough correct decisions.|3,200 observations on a separate branch.|
|[Isolated pages](https://github.com/XueNianOfficial/OpenSkydive/blob/7f50eb9832deb067872645bfc5d7372cb3ab0be2/research/READER_PAGE.en.md)|P4 issued later in 242 of 528 pairs. Extra waiting alone offset the reader gain in 172. Another 65 required adding capture time. First issues below 30 ms rose from 135 to 156.|Recomputed existing records. Retain H. Timing components do not identify causal effects.|

The review fixed redated duplicate evidence, missing deletion controls with one-shot iterators and incomplete validation of timing summaries against delivery plans. Rechecking the data adds no independent trials.

## Replay this tree

Run at the checkout root with Python 3.12 and the project dependencies. These commands read archives or regenerate synthetic inputs. Use the separate linked commits for page and lighting checks.

```sh
python -B -m openskydive.flow.tile_parity
python -B -m openskydive.flow.band_time --verify research/flow/band_time.json.gz
python -B -m openskydive.flow.mask_time --verify research/flow/mask_time.json.gz
python -B -m openskydive.reencode.source_pairs
python -B -m openskydive.reencode.change_study
python -B -m openskydive.flow.instant_veto --verify research/flow/instant_veto.json.gz
```
