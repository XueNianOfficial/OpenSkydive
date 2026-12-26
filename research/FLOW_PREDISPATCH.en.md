# Flow · Correcting actions before and after dispatch

[中文](FLOW_PREDISPATCH.md) · [Previous study](FLOW_CANCEL.en.md) · [Runner](../openskydive/flow/predispatch.py) · [Records](flow/predispatch.json.gz)

**A stale instruction, a vanished target and a click that has already taken effect require different evidence.** The executor can discard a revocable action when it sees a new command. It needs new target pixels to notice a disappearance and evidence of the outcome before retrying a toggle. All clocks are simulated. No screen capture, OS input or default policy change is involved.

## Last revocable epoch check

The [epoch replay](../openskydive/flow/predispatch_epoch.py) reconstructs all 96 prefixes × 10 scenes × 16 clocks from the forecast arm at `0aac502` before comparing to the archive. At the original dispatch times, we allow the executor to check the command version again. The original gate still sees all revisions through handoff immediately. After handoff, D includes notification delay and the final irrevocable tail. A revision wins a tie. The table assigns D to notification alone. Tests also cover feasible splits.

| D in ms | off | 0 | 1 | 2 | 3 | 4 | 7 | 8 | 16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Stale sends out of 1,536 | 288 | 0 | 0 | 96 | 96 | 192 | 192 | 288 | 288 |

The 288 errors are three clocks repeated 96 times each. Handoff at 162 ms and revision at 163 ms leave windows of 1, 3 or 7 ms until dispatch at 164, 166 or 170 ms. These are deterministic boundaries. All settings retain 1,478 stable hits and 1,478 late-disappearance misses, with 58 visual vetoes in each scene.

## Did the target surface change?

The [pixel replay](../openskydive/flow/predispatch_pixels.py) uses the separate live arm with dispatch fixed at 164 ms. After a full read at 160 ms, the optional 162 ms event is a fresh target crop, a pointer update, an old surface, an unrelated change or a timeout. The simulator supplies separate timestamps. A template reads a 17×17 crop and the main table uses a separate hotspot. Two scenes × five kinds × 16 clocks × 96 shared prefixes give 15,360 paired decisions. A pointer update can veto a move away from the target but never advances the target clock.

Only a fresh target read with 2 ms delivery, zero terminal delay and read-before-send ordering at 164 ms vetoes all 96 disappearances while retaining all 96 stable hits. The other 15 clocks show no improvement. Sampling one microsecond earlier sees the old target. One microsecond later misses the deadline. Sending first on ties also loses the benefit. An arrow drawn into RGB gives the same phase result here. Disappearance at 163 ms or a visually identical replacement remains unobservable. See the [previous movement study](FLOW_SERVO.en.md) for static localization.

Windows can report a pointer-only change on a successful frame acquisition. The synthetic target timestamp and a new frame within 2 ms are assumptions. [Frame information](https://learn.microsoft.com/en-us/windows/win32/api/dxgi1_2/ns-dxgi1_2-dxgi_outdupl_frame_info) · [Acquisition](https://learn.microsoft.com/en-us/windows/win32/api/dxgi1_2/nf-dxgi1_2-idxgioutputduplication-acquirenextframe)

## An earlier toggle may still take effect

The [in-flight study](../openskydive/flow/predispatch_inflight.py) requires A to end on while an independent B is sent. An earlier toggle has applied or been canceled. Paint lags of 8, 32 and 128 ms and trusted, duplicate or missing receipts give 18 cases. All policies see the same observation schedule. A trusted receipt only certifies settlement and presentation. The controller waits for a strictly newer observation to read A. New writes succeed instantly. Completion requires a decision and final ON. Latencies exclude held actions.

| Policy | A done | Double writes | A unresolved | A p50 / p95 ms | B sent | B p95 ms |
|---|---:|---:|---:|---:|---:|---:|
| Epoch alone | 9 | 9 | 0 | 0 / 0 | 18 | 0 |
| Wait 32 ms, no receipt | 15 | 3 | 0 | 32 / 32 | 18 | 0 |
| Wait 160 ms, no receipt | 18 | 0 | 0 | 160 / 160 | 18 | 0 |
| Global hold | 12 | 0 | 6 | 33 / 129 | 12 | 129 |
| Hold A only | 12 | 0 | 6 | 33 / 129 | 18 | 0 |

In a separate pair with identical observations until 160 ms, no receipt and either a write at 192 ms or permanent cancellation, the first three policies look correct in 2/2 cases at 160 ms but finish correct in only 1/2. Both holds leave A unresolved in both cases. Sending B immediately assumes no shared focus, shortcuts, modal state or layout. Ordinary input delivery does not certify presentation. [SendInput](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-sendinput) · [Cancellation vs terminal state](https://design.ros2.org/articles/actions.html)

## Reproduce

```sh
python -m openskydive.flow.predispatch --verify research/flow/predispatch.json.gz
python -m pytest -q tests/test_flow_predispatch.py tests/test_flow_predispatch_epoch.py tests/test_flow_predispatch_pixels.py tests/test_flow_predispatch_inflight.py
```

Use `--output` with a new path to regenerate. The archive contains per-clock codes, counts of updated region and pointer readings, phase controls and in-flight totals. H means hit, M miss, S stale send, R revision, V visual veto and U missing evidence. The three designs have different timing assumptions and should be reported separately.
