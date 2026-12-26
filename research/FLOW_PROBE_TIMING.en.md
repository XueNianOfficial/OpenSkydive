# Flow · Late replies to on-demand checks

[中文](FLOW_PROBE_TIMING.md) · [Plan](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8096337781) · [Previous study](FLOW_TARGET_PROBE.en.md) · [Service replay](../openskydive/flow/probe_jitter.py) · [Single-target RGB reader](../openskydive/flow/probe_rgb.py) · [Replay records](flow/probe_jitter.json.gz) · [CPU measurements](flow/probe_rgb.json.gz)

**The initial request had no slack.** On the same development trajectories, delaying just the first reply from 4 ms to 4.001 ms increased empty dispatches from 51 to 137. Every initial reply crossed the same synthetic cutoff. Real service times remain unknown. A separate CPU experiment checks one object after RGB is in memory. The experiments do not provide end-to-end timing.

## Proposal to simulated dispatch

Seed 85457 supplied 1,152 windows with 152 missing proposals, 29 initial cancellations and 971 eligible proposals. The previous runs and all local/band bits matched across three training seeds. Count them once. Replay verifies every native and ask decision and outcome. This is a development sensitivity check. Defaults remain unchanged.

- direct dispatches the proposal. native monitors both original feeds. ask requests a bit 2 ms after proposal with 4 ms service. edge adds 1 µs to the first response alone. now requests immediately with 4 ms service. slow and slow_now use the respective offsets with 16 ms service throughout.
- jitter and jitter_now use the same two offsets. Each message takes a uniformly sampled integer duration from 2,000 through 6,000 µs. Each of 16 repetitions pairs service times by scene pair, resume time and request ordinal. Only the service times vary across repetitions. The table reports means for the jitter arms.
- The visual cutoff is 6 ms after proposal, with dispatch at 8 ms. A deferral triggers requests at 8, 16 and 24 ms until a candidate or interruption. Tied arrivals use the newest drawing, and commands have priority. A late first reply cannot support a retry because it was drawn before original dispatch. Outstanding later requests can veto a retry before its cutoff. The simulator recomputes each retry path.

| Arm | First reply used | Held | Correct | Timely | Empty | Saved | Lost | Utility |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| direct | — | 0 | 819 | 51 | 152 | 0 | 0 | 211 |
| native | — | 66 | 781 | 51 | 130 | 0 | 38 | 261 |
| ask | 971 | 137 | 847 | 50 | 51 | 33 | 5 | 643 |
| edge | 0 | 66 | 817 | 51 | 137 | 6 | 8 | 269 |
| now | 971 | 132 | 842 | 50 | 64 | 28 | 5 | 586 |
| slow / slow_now | 0 | 66 | 807 | 51 | 137 | 0 | 12 | 259 |
| jitter | 485.125 | 103.5625 | 832 | 50.625 | 92.875 | 20.25 | 7.25 | 460.5 |
| jitter_now | 971 | 132 | 842.125 | 50 | 63.8125 | 28.25 | 5.125 | 586.875 |

edge and native share all first checks but dispatch 49 and 6 retries respectively. With the first reply 1 µs late, the 66 initial deferrals include only 25 errors and 41 correct actions. Under jitter, requesting immediately reduced empty dispatches from 88–98 to 62–65. It used evidence 2 ms older and produced only 50 timely hits in every repeat, below 51 for direct. Timely means a correct simulated dispatch within 30 ms of first visibility. Utility is correct minus four times errors.

## Resident RGB to one visibility bit

The same 32 synthetic layouts, 16 local-lighting frames per layout and four objects per frame yield 2,048 single-target calls. The reader requires an observed all-visible reference. Each head trains on the opposite half of the layouts. First verify all 2,048 original bits at current detected locations. Then freeze the predicted locations from the reference. Each call uses one 96×96 patch and a sparse full-height band for contrast, illumination compensation and a paired classifier. The negative control shifts the current sample one column (32 pixels), leaving the reference fixed.

| Seed | Aligned correct | P50 ms | P95 ms | P99 ms | Max ms | Shifted correct | False visible | False absent |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 5191 | 2,048 | 0.358 | 0.596 | 0.712 | 1.015 | 1,876 | 28 | 144 |
| 5192 | 2,048 | 0.344 | 0.498 | 0.606 | 0.834 | 1,900 | 28 | 120 |
| 5193 | 2,048 | 0.344 | 0.495 | 0.615 | 1.3655 | 1,876 | 32 | 140 |

Timings are for aligned calls. The last two columns count shifted errors. The three seeds share the same images. Single-threaded CPU calls used one warm-up per fold and arm, alternating which position ran first. The archive retains all measured durations. The aligned path reproduced every archived prediction. A one-column displacement reduced accuracy to 91.60%–92.77%.

The timer starts with resident RGB and stops at a Boolean prediction. It excludes capture, transport, initial detection, queues, cross-thread delivery, GRU inference and actions. Concurrent host load makes the timings exploratory. The next step is to test reacquisition after motion and draw-to-delivery latency on an isolated scene.

The [motion study](FLOW_PROBE_MOTION.en.md) separates displacement, target identity and availability errors.

## Verification

```sh
python -m openskydive.flow.probe_jitter --verify research/flow/probe_jitter.json.gz
python -m openskydive.flow.probe_rgb --verify research/flow/probe_rgb.json.gz
python -m pytest -q tests/test_flow_target_probe.py tests/test_flow_probe_delays.py tests/test_flow_probe_rgb.py tests/test_flow_probe_jitter.py
```

Replay checks group totals and per-arm decision digests. RGB verification requires byte-identical synthetic rendering. It refits the heads, checks all predictions and recomputes percentiles from the archived nanosecond samples. Fresh timings can vary with load.
