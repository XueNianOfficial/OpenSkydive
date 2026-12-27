# Relay · Checking the evidence on capture timing

[简体中文](CAPTURE_DEMAND_EVIDENCE.md) · English · [Findings](CAPTURE_DEMAND.en.md) · [Shared tables](CAPTURE_DEMAND_TABLES.md) · [Plan](CAPTURE_DEMAND_PROTOCOL.en.md) · [Original public archive](online/reader-page.jsonl.gz) · [Analysis](online/capture-demand.jsonl.gz)

## Start with one pair

The replay opens on pair 1: wave 1, layout 416332, `s034`, job 1, first resume. Both arms target H under `delay`. Times below are in ms, relative to each original query start. The two runs have independent clocks.

|Event|H · `rpage01`|P4 · `rpage02`|
|---|---:|---:|
|Previous source → straddler → initial source|30 → 31 → 32|31 → 32 → 33|
|Previous source returned|−15.4466|−9.4631|
|Interval ended|−3.4466|+0.0011|
|Initial query read entered|+0.0006|+0.0011|
|Straddler returned|+2.3660|+4.6079|
|Initial source capture started|+2.3816|+4.6295|
|First actual dispatch|+25.9145|+27.3943|
|Verified open acceptance|+79.4456|+69.7388|

H reached its 12 ms cap before initial read entry. On P4 that read alone ended the interval early. Both straddlers started inside their intervals and neither supplied the initial query read. Only P4 matched, while both dispatched in time. Expand the clocks for the original session timestamps in integer nanoseconds.

## Two checks at frame level

Select `V12` and `rpage01/s035`. The examples use session-relative nanoseconds, call indices starting at 0 and frame IDs starting at 1. Both examples were chosen retrospectively for inspection.

- **Same call.** Call 6 required a source newer than frame 22. Frame 23 returned at 544852800, still using cached source 22. Frame 24 started at 544872600, before the cache rejection at 545839300. Frame 24 returned at 563622100 with unchanged RGB. After fresh inference and publication, call 6 consumed it at 574510200. Waiting for the rejection to start capture would change this overlap.
- **Following call.** Call 9 was waiting when frame 30 returned at 659594900. Frame 31 started at 659613000, before call 9 returned at 671022600. Call 10 entered at 671247600 and frame 31 returned at 675087800 with changed RGB. Call 10 consumed it at 686541700. Retaining only the previously consumed frame would miss this change.

Select frame IDs to follow links between marks and covered frames. The left column shows marking conditions. The right shows subsequent encoding, cache provenance, publication, consumption and original model outputs. Capture bars represent times and IDs. The analysis archive excludes original images, weights, system identifiers and personal paths.

## How to check

[Marking](../openskydive/demand/timeline.py#L94-L117) precedes [source checks](../openskydive/demand/evidence.py#L167-L199) and [query alignment](../openskydive/demand/queries.py#L258-L373). `calls` contains the outer calls that eventually succeeded. `rejects` records rejection time, outer call index and rejected frame. The [original reader](../openskydive/paired/bridge.py#L92-L127) continues waiting inside the same call after rejecting an old source. [Action verification](../openskydive/online/actor.py#L340-L380) advances the minimum frame ID after a wait verdict. Marks leave these checks intact.

The supplemental ownership table can be reconstructed from the analysis archive alone. Within each session map consumed source IDs to calls, then look up the frame immediately following each mark. The snippet reports call index differences, change flags and counts per arm. It only describes existing records.

For the current call, find the unique entry in `rejects` by call index and marked frame ID, then check its index, the interval end and the next capture start. Run from the repository root with Python assertions enabled.

```python
import gzip, json
from collections import Counter
from hashlib import sha256
from pathlib import Path

raw = Path("research/online/capture-demand.jsonl.gz").read_bytes()
assert sha256(raw).hexdigest() == "c4e84e32489c4279901f507d13cfbcbd2f1276eb1d96c318d7b173080e0f445a"
totals = Counter()
for line in gzip.decompress(raw).splitlines()[1:]:
    s = json.loads(line)
    owner = {c["source"]: k for k, c in enumerate(s["calls"])}
    assert len(owner) == len(s["calls"])
    for key, m in s["windows"]["V12"]["marks"].items():
        i = int(key)
        j = i + 1
        if j in m["covered"] and j in owner:
            frame = s["frames"][j - 1]
            flags = frame["flags"]
            assert frame["seq"] == j and "check_source" in flags
            delta = owner[j] - m["call"]
            if delta == 0:
                matches = [
                    (k, at)
                    for k, (at, call, seq) in enumerate(s["rejects"])
                    if call == owner[j] and seq == i
                ]
                assert len(matches) == 1
                k, at = matches[0]
                assert m["causes"] == [["reject", k]]
                assert frame["start"] < at == m["u"]
            totals[s["arm"], delta, "changed" in flags] += 1
print(sorted(totals.items()))
```

A difference of 0 denotes the current call and 1 the following call. For all current-call cases, `causes` contains a single `reject` for the same call and marked frame. Each rejection occurred after its immediate successor started. This attribution is supplemental. A mark cannot anticipate which frame will be rejected or consumed.

## Checks and replay record

Plan `aad0b73ce327b54d72e277f3b7f1c125292061b3`, analysis implementation `254c4db97ac463ba51cb67eba381670ed657e088`. Following [approval](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8114610711) and [confirmation](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8114630041), six sequential supervised steps ran during 2026-12-27 07:16:06.933163–07:17:22.268077 UTC. All exited with status 0. The [actual exit](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8114673507) was recorded. All digests below use SHA-256.

|File|Bytes|Digest|
|---|---:|---|
|Original `reader-page.jsonl.gz`|10418894|`8ab7abd53565174033b478ae4c2422c1576959c2ffe452b0ffc9788ae4dd9cd7`|
|Analysis `capture-demand.jsonl.gz`|1793038|`c4e84e32489c4279901f507d13cfbcbd2f1276eb1d96c318d7b173080e0f445a`|
|Uncompressed analysis, 49 lines|12559889|`4ba89531c0ab07560c96b109b71c5e53b9eb8817867422b2a66ddbff30c5ab5a`|
|Local `capture-demand.html`|13701175|`b16dfed326d7a1cf631fd6819742b0bfc87947eb766514b9e6cf576b0a844d2e`|

1. Synthetic tests passed 119/119: timeline 12, provenance 39, queries 23, independent checks 19 and replay 26. These cases do not count toward the original experimental results.
2. The [projection](../openskydive/demand/archive.py) reads the original public archive, checking prior totals, pairing, first dispatch and 14 clock measures. Line 1 of the analysis is a summary. The remaining 48 lines each contain one session. The disclosure check covered 932 distinct strings and field names.
3. The [independent check](../openskydive/demand/reference.py) joins intervals directly, sweeps endpoints for unions and uses `Decimal` to compare stratified quantiles. It checks 48 sessions, 528 pairs, 6 conditions and frame links.
4. A read-only computation from the source reproduced the uncompressed result byte for byte.
5. After those 4 steps, only the replay's `SHA` was filled in. The [renderer](../openskydive/demand/replay.py) aligns both archives for 328 Reader score and cell vectors, 11647 recorded real forwards, 1384 navigation actions, 48 revisions, raw Delta logits, coordinates and Effect probabilities. It created an exclusive local HTML file.
6. The final check used offline headless Edge 159.0.4402.78 for 528 pairs, 152148 clock positions (including 1 ns before boundaries), 13875 frames, 672 frame filters and 90 pair filters. It checked both languages, 6 widths, reduced motion and 4 screenshots. There were no external page requests or page errors. HTML and screenshots stay local.

In a separate review checkout, Python 3.12 and its standard library can render a new file from the two public archives. The output path must be unused. For an existing file, `--verify` performs a read-only comparison. No browser control, models or original collection directory are required.

```console
python -m openskydive.demand.replay --output review.html
python -m openskydive.demand.replay --verify review.html
```
