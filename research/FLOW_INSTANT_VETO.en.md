# Flow · Can a dispatch-time veto protect an instant read?

[简体中文](FLOW_INSTANT_VETO.md) · [Frozen protocol](FLOW_INSTANT_VETO_PROTOCOL.md) · [Generator](../openskydive/flow/instant_veto_design.py) · [Scoring](../openskydive/flow/instant_veto.py) · [Archive](flow/instant_veto.json.gz)

**All four cells failed.** A transient reversal can cause a correct action to be vetoed. This replication stays experimental and changes no defaults.

## Why repeat the experiment

The [status study](FLOW_STATUS.en.md) did not pair the instant reader with a veto. In an exploratory replay of its already seen historical layouts under normal delivery with no losses, vetoing a later conflict blocked 4 of 22 mistakes and preserved 424 correct dispatches. A conflict may also end while the action is waiting, in which case the original point can be correct again.

The new generator and thresholds were committed first in `969b79d`. No model was trained. Each cadence draws 64 new layouts and clocks. An outer target and a revised inner target are restored at two consecutive pops. Capture gaps are 4/6/8 ms in the dense stratum and 8/12/16 ms in the sparse one. Drop either zero or one entire source after each return.

A closed-vocabulary reader detects A–D shapes and the visible stripe in 240 × 144 synthetic RGB. Both arms lock the first eligible fast read after a pop. Dispatch would occur 8 ms later. The veto rejects conflicting evidence from a newer source delivered by that tick inclusive, but permits dispatch without new evidence. No retries. World labels only inform rendering and scoring.

## Paired windows

Each cell covers 64 layouts × 2 returns × 8 visible interventions = 1,024 windows. Entries show instant → veto. Timely means a correct dispatch strictly before 30 ms from return. Abstentions include no proposal, preemption and veto. There are 128 additional hidden twin windows per cell. The 4,608 windows share 128 independent design draws.

|Cadence|First source lost|Timely|Correct|Wrong|Abstain|
|---|---:|---:|---:|---:|---:|
|dense|0|467 → 395|479 → 407|399 → 278|146 → 339|
|dense|1|369 → 288|441 → 357|369 → 223|214 → 444|
|sparse|0|367 → 349|413 → 395|443 → 403|168 → 226|
|sparse|1|137 → 125|546 → 528|158 → 129|320 → 367|

|Cadence / loss|Errors blocked|Correct blocked|Timely blocked|Blocked correct with identical prefix|Twin errors / 128|
|---|---:|---:|---:|---:|---:|
|dense/0|121|72|72|69|98|
|dense/1|146|84|81|81|122|
|sparse/0|40|18|18|18|113|
|sparse/1|29|18|12|18|128|

A veto only changes a dispatch into abstention. It cannot add new correct or wrong dispatches. Every cell violated the 99% retention and zero timely loss criteria. Sparse delivery with no drops also prevented only 40/443 errors, below the 10% threshold. All baseline abstentions were missing proposals. Preemptions were absent in this sample and covered separately in tests. Per-scene, pop-depth and paired differences are in `summary.table`.

## Why the pilot did not transfer

1. In dense layout 0 without drops, the first return was sampled at +2 ms and proposed at +9. The object moved at +4, the conflicting frame was captured at +8 and arrived at +13. A veto at +17 is helpful for the permanent move. If it returned at +15, the same veto loses a timely correct dispatch.
2. **Post-hoc diagnostic.** Replace only this return's bounce, blink or brief disappearance with a permanent move, disablement or disappearance respectively. Keep all earlier history. The identical-prefix column counts blocked correct windows where every delivered RGB digest matched through the dispatch tick. Reordering those observations alone cannot distinguish the two worlds. The remaining cases were dense layouts 35 with a drop and 53 without a drop, each with three transient conditions. Recovery was already observable but any conflict still vetoes.
3. The hidden twin is disabled without a visual cue. Its proposals match steady ones, so appearance cannot certify permission.

## Reproduce

Use Python 3.12 and the project dependencies in the research checkout. The archive includes per-source RGB digests, readouts indexed by digest, clocks and per-window outcomes. The hash below covers the decompressed payload.

```sh
python -B -m openskydive.flow.instant_veto --verify research/flow/instant_veto.json.gz
python -B -m pytest -q -W error tests/test_flow_instant_veto.py
```

SHA-256 `7e63ab26ac0844dfe57689126306f723b3781a11a7cbcf8473d5153a497fc2d7`
