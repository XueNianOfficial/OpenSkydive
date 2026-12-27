# effect01 · How to audit a visual check

[简体中文](EFFECT_BOUNDARY_EVIDENCE.md) · English · [Findings and examples](EFFECT_BOUNDARY.en.md) · [Frozen protocol](EFFECT_BOUNDARY_PROTOCOL.en.md) · [Original page evidence](online/reader-page.jsonl.gz) · [New records](online/effect01.jsonl.gz) · [Statistics](online/effect01.json)

`effect01` uses the original images and clocks from `rpage01–24`. The page clicks, visits and checks have already happened. **All new Reader and Effect evaluations run offline.** There is no new dispatch, measured live speedup or permission to act. Constructed inputs measure the response of the model.

## Files and digests

These SHA-256 values identify the reviewed contents. The first two files are public. The last stays on the original host.

|File|Bytes|SHA-256|
|---|---:|---|
|`effect01.jsonl.gz`|1312912|`a0e5cfb725fd93bd4d277d70a588ff50aa09e2b122eb4d56db01a6849853972b`|
|`effect01.json`|1190216|`8e89213876fd2e0a3032e9bf8f7eb7fb172a9372015c6774390145dca50c1e33`|
|`effect01.zip`|37568772|`df60c807b7da0b9d6705a488cb40472f1dcb25815d0531176be3fa0ba7a6ea55`|

The uncompressed archive contains 11447866 bytes in 1576 lines. An independent reconstruction matched each call in the sealed journal. We checked 782 distinct strings in the projection and 181 in the report. Public process arguments contain only interpreter options, the module entry point, the `--child` flag and an input fingerprint. The header references original digests. Only the original host can verify the private files themselves.

## What can be checked

From the repository root with the project Python environment and the research branch history:

```console
python -X utf8 -B -m openskydive.effect_study.archive --git
python -X utf8 -B -m openskydive.effect_study.diagnostics
python -X utf8 -B -m pytest -q tests/test_effect_boundary.py tests/test_effect_archive.py
```

The first command reads both public archives, verifies the frozen Git revisions and sources, reconstructs queries, events, frame selections, generations, reads and pairs, and checks the new vectors and statistics. With just the files, omit `--git` to skip comparing committed bytes. Both modes work without images, weights, a browser or a GPU. The project still uses PyTorch on the CPU. The tests use synthetic inputs to exercise the implementation and sealed public records to recount the observations.

The second command needs just the Python standard library and the digest-pinned `effect01.jsonl.gz`. [Additional diagnostics](../openskydive/effect_study/diagnostics.py) count verdicts on repeated inputs by prior foreground, action and highest-scoring state. They join each original publication to the offline output for that frame. In `during.groups`, `frames` counts frames and `actions` takes the union per action. `published_under_30` always starts at `issue` and uses a strict deadline. Unpublished frames miss it. `offline_accept_examples` lists the union of two diagnostic sets with batch, session, action index and frame number. `margin_change` compares the acceptance logit minus the larger of the other two logits. Adding `--local` requires the project dependencies and original RGB on the host. It compares two region digests split before row 496. Neither region was submitted to the model separately.

On the original host only, with CUDA hidden, networking disabled and 1 thread each for Torch/OMP/MKL, add `--local` to the first `archive` command to check private supervision, PNGs, per-call logs, full FP32 grids, independent FP64 calculations and a replay with the original CPU weights. Replays cannot replace the original run. `python -X utf8 -B -m openskydive.effect_study.replay` checks the existing local replay in read-only mode. The sealed identifier is closed to new launches and new files. Public material includes code, model outputs, clocks and evidence digests. Images, grid files, weights, private paths and host logs stay local.

## Joining the archives

The [public verifier](../openskydive/effect_study/archive.py) checks the file digests before reading UTF-8 JSON lines in this order:

1. Header: `outer` summarizes supervision for synthetic tests, input preflight and formal inference. `launch/exit` are the formal parent's child records. `manifest` binds the source, protocol, historical data, requested images and environment. `complete` binds files and counts. `checks` contains the comparisons, numerical audit and a digest of the frozen statistics. UTC is for supervision only. It cannot replace the session clock.
2. `complete.images` Reader records. Each contains `rgb` and `grid` digests, `scores` and corresponding `cells`. The original RGB is 960×576×3 bytes. The grid is little-endian FP32 with shape `[1,30,18,30]`. Apply softmax over all 30 classes at each site. Then remove the background and take each class's maximum over 540 positions, retaining its first maximum. Sites start at 0; centers are `(32·column+16, 32·row+16)`.
3. One `action` and `offline` record per historical action, 1384 lines. `action.batch` identifies the original batch. `key` contains wave, layout, session, job, question within the job, and action within the query. The last three indices start at 0 in the evidence and 1 in the viewer. `action.action` indexes all session actions, counting the positions occupied by saves. `offline.identity` joins on batch, session and this index.

In the page archive, find `name` by `batch`, then match `run` by `key[2]`. `queries[2*key[3]+key[4]]` gives `q.start` and `first_action:action_end`. `outcomes[key[3]].queries[key[4]].events[key[5]]` records the page event for this action. Its `window` is the foreground as the event arrived. `visits` covers the whole query. A page turn and the open that follows it can share this list. Summing visit counts over actions would double count some visits.

## Frames and clocks

Times within each `action` are **integer nanoseconds on one session clock**. Convert the original page JSON from ms using decimal arithmetic. `issue` marks dispatch entry. `sent` marks its return, including processing and drawing in the test environment. `effect` is the original classification interval. `accepted` is the historical `check.at`. `before` is issue source B, `verified` is source V consumed by the original verifier and `images` contains X, deduplicated by `seq` within the action. Frame numbers start at 1.

|`groups`|Selection rule|
|---|---|
|`during`|`issue ≤ start < sent`, including returns after `sent`|
|`cross_issue`, `cross_sent`|Strictly spans the respective boundary, excluding endpoint ties|
|`first_during`|First start during dispatch|
|`last_complete`|Last start during dispatch with `end ≤ sent`|
|`last_return`|Last frame anywhere in the sequence with `end ≤ sent`, possibly before `issue`|
|`first_after`|First frame with `start ≥ sent`|

`tags` can overlap. `complete_during` includes every start during dispatch that completed by its return. `both_boundaries` spans both boundaries. `all_selected` is the union by action and frame number. `relation` compares full RGB digests. A change in the activity strip alone can change the image. `from_issue/from_sent` contain signed offsets for capture start, return and historical publication from the respective boundary. An unpublished image has `null` in the last position.

A missing `view` means no historical observation for that frame. For `view.cached`, `source`, `source_rgb`, `source_start` and `source_reader` refer to the underlying computation. The current frame's `reader` is empty. `entry_seq` and `entered` are the frame and time at encode entry. Inspect `published`, `closing`, `generation` and `signal_generation` for publication; `read`, `read_boundary` and `read_min_seq` for consumption; and `rejects` for rejected reads. A rejected cached observation does not count as consumed. An offline prediction cannot supply a missing historical read timestamp.

`timing_ms` uses three origins: `query_start`, `issue`, `sent`. `parts` gives the 12 consecutive intervals from issue to acceptance. `read` ends at return to the consumer. Each elapsed distribution reports total, measured, strictly <30 ms, minimum, maximum, P50 and P95. Interpolate at `(n−1)·p`. Add intervals only within an action. `paired_ms` takes P4−H per pair before computing the median. `counts_both_H_P4_neither` lists both, H only, P4 only, neither.

## Model controls

The order in `offline.calls` is `BV`, each `BX`, `BB`, `VV`, `VB`. `seq` gives the ordered pair of frame numbers. `locate` checks the target on the first image alone and falls back to the page button; it is `null` if both are missing. `logits` and `probabilities` follow `accept/wait/retry`. Online `original_probabilities` corresponds to `check.raw`. No online logits were recorded. `BV` and any `BX` sharing its frame numbers are evaluated separately.

A forward hook records `features`, the direct input of the first affine layer. Let `i` be the target index, A through L mapping to 0 through 11. Take scores `[i,i+13,25,26,27,28]` from each image in order, then add 3 indicators for `page/open/save`. `unique_pairs` counts ordered RGB digests, goal and action kind. `unique_affine_inputs` counts the bytes of all 15 little-endian FP32 values. Equal features can still yield different pointing locations because cells are used only for pointing. `same_action` requires both kind and coordinates to equal the original. `features.contrasts` names the first and second conditions in order; probability deltas are second minus first. `accepted_together` covers only the 4 fixed endpoint pairs per action.

`groups.*.frames` counts frames, `represented` counts actions with any frame, and `actions` includes missing selections. `steps` and `actions_reaching_step` successively require the same frame to match V pixels, return by `sent`, publish by `sent`, have current generation at publication, supply its own uncached computation and be read by the original verifier. The latter table then deduplicates by action. Its `verification_read` is the intersection of all preceding conditions. It does not count all original verification reads.

This standard-library example recounts during-dispatch selections and endpoint controls directly from action records without using the statistics file:

```python
import gzip, json
from collections import Counter

counts = Counter()
with gzip.open("research/online/effect01.jsonl.gz") as src:
    header = json.loads(next(src))
    for _ in range(header["complete"]["images"]):
        next(src)
    for line in src:
        item = json.loads(line)
        a = item["action"]
        group = (a["arm"], a["kind"])
        counts[group, "actions"] += 1
        xs = [f for f in a["images"] if a["issue"] <= f["start"] < a["sent"]]
        assert [f["seq"] for f in xs] == a["groups"]["during"]
        counts[group, "frames"] += len(xs)
        counts[group, "by_sent"] += any(
            f["rgb"] == a["verified"]["rgb"] and f["end"] <= a["sent"] for f in xs
        )
        for c in item["offline"]["calls"]:
            if c["pair"] != "BX":
                counts[group, c["pair"]] += c["verdict"] == "accept"
for group in (("H", "page"), ("P4", "page"), ("H", "open"), ("P4", "open")):
    print(
        group,
        [
            counts[group, k]
            for k in ("actions", "frames", "by_sent", "BV", "BB", "VV", "VB")
        ],
    )
```

## Checking the pooled representations

Use this example after checking the file digests. Identify each representation by its 29 little-endian FP32 scores and all selected cells. Check the smaller offline set first, then reconstruct the larger set from the uncached readings in each original session. Each page batch contains metadata, two sessions and the audit result in that order.

```python
import gzip, json, struct
from collections import Counter

def pooled(row):
    return struct.pack("<29f", *row["scores"]), tuple(row["cells"])

def count(rows):
    groups = Counter(key for grid, key in rows.values())
    print(len(rows), len({grid for grid, key in rows.values()}),
          len(groups), sorted(Counter(groups.values()).items()))

with gzip.open("research/online/effect01.jsonl.gz") as src:
    n = json.loads(next(src))["complete"]["images"]
    small = {}
    for _ in range(n):
        row = json.loads(next(src))
        small[row["rgb"]] = (row["grid"], pooled(row))
    assert len(small) == n
count(small)

large = {}
with gzip.open("research/online/reader-page.jsonl.gz") as src:
    next(src)
    for _ in range(24):
        grids = json.loads(next(src))["meta"]["postflight"]["grid_index"]
        for _ in range(2):
            s = json.loads(next(src))
            calls = (o for o in s["readings"] if o["reason"] != "cache")
            for o, g in zip(calls, grids[s["run"]], strict=True):
                f = s["captures"][o["source"] - 1]
                assert f["seq"] == o["source"] == o["seq"]
                pair = (g, pooled(o))
                assert large.setdefault(f["rgb"], pair) == pair
        next(src)
    assert not src.read()
assert small.items() <= large.items()
count(large)
```

To locate grid differences on the original host, select opens with accepted `BB` and deduplicate the ordered B and V `grid` digest pairs. Read `artifacts/paired/effect01/grids/<grid>.f32` after verifying its digest. With flat indices `i` starting at 0, compare the two files in groups of 4 bytes. The spatial cell is `i % 540`. Integer division by 30 gives its row. Intersect the set of changed cells with all pooled positions from both images. Public digests establish that the grids differ but cannot locate the changes.

## Local replay

Open `artifacts/paired/effect01-replay/index.html` or extract the adjacent `effect01.zip` into a new directory and open it offline. A filter keeps the pair if either arm qualifies. B and V stay fixed. Orange outlines mark historical input coordinates. Select X with the condition buttons or the frame selector for either arm. Synchronized playback aligns each `issue` to 0 and shows the latest image already returned among the selected frames, stopping each arm at its acceptance. The dashed marker indicates 30 ms. Use the buttons to seek to events. The tables retain the full history and offline results. Expand the intervals, actual inputs and raw outputs for inspection. Displaying these results offline does not imply they were available early in the original system.

Select “Report example · C at 30 ms” to inspect H frame 59 and P4 frame 56. Both images had already returned and been published. Both were stale at publication. Select “Read” in either arm to compare the verification sources, clocks and read status. The line under the larger image shows the signal at the playback time. The “Historical status” row gives the result over the full record.
