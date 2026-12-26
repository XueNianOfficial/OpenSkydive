# Flow · Can we cancel a proposed click in time?

[简体中文](FLOW_CANCEL.md) · [Previous retry](FLOW_REACQUIRE.en.md) · [Gate](../openskydive/flow/cancel_gate.py) · [Simulation](../openskydive/flow/cancel.py) · [Per-case results](flow/cancel.json.gz)

**At the original dispatch time, only three of sixteen clock pairs allow a fresh observation to affect the result.** Waiting catches a target already missing or displaced in the frame. It cannot reveal a disappearance after capture. A stop arriving after irreversible handoff can also leave an obsolete action in flight. These are synthetic counterexamples with simulated clocks, isolated from input devices, the desktop client and default policies.

## Two delays determine whether cancellation is possible

Freeze all 96 turn proposals after the least-squares correction in `1d7f2b2`. Frame 9 was captured at 144 ms. The click is proposed at 156 ms and scheduled for dispatch at 164 ms. The pointer remains fixed. Frame 10 is captured at 160 ms and ready to use L = 2, 4, 6 or 12 ms later. The irreversible interval after handoff is T = 0, 2, 4 or 8 ms. With handoff at 164 − T, the new frame must satisfy **L + T ≤ 4 ms**. Only (2,0), (2,2) and (4,0) meet that bound. Commands and frames arriving exactly at handoff are processed first.

- `sealed` locks immediately. `input` accepts command revisions up to handoff. `live` also checks timely frames and keeps the original decision if none arrives. `fresh` requires a new supporting frame.
- `wait` postpones handoff until both the original handoff time and the new observation, with timeout at 172 ms. No frame means abstention. Actual dispatch occurs T later. A target can move again after frame 10. If dispatch is at or after 176 ms, `forecast` uses frames 9 and 10 to predict frame 11. Neither policy moves the pointer again.
- The synthetic reader uses a known target color and a separate hotspot channel. Both axis errors must be at most two pixels. L includes reading by assumption. The simulation covers dispatch only, without completion, receipts or measured neural inference time. The one-shot gate requires a single event loop. The caller drains all events through the inclusive cutoff before invoking `finish()`. No cross-thread atomicity is assumed.

## Counts and costs

Each policy has 15,360 evaluations from 96 shared prefixes × 16 clocks × 10 perturbations. The six outcomes are exclusive. Dispatch on a superseded command counts as S even when visually correct. A command revision takes precedence over visual rejection. Equal weighting stresses failure modes without estimating real traffic.

| Policy | H hit | M miss | S stale dispatch | R revision blocked | V visual rejection | U unconfirmed |
|---|---:|---:|---:|---:|---:|---:|
| sealed | 4608 | 6144 | 4608 | 0 | 0 | 0 |
| input | 4608 | 6144 | 2688 | 1920 | 0 | 0 |
| live | 4032 | 5568 | 2592 | 1920 | 1248 | 0 |
| fresh | 288 | 288 | 96 | 1920 | 1248 | 11520 |
| wait | 1478 | 1594 | 288 | 4032 | 6432 | 1536 |
| forecast | 1478 | 1478 | 288 | 4032 | 6548 | 1536 |

**Each scene has 1,536 evaluations per policy.**

- `stable` continues the original motion. `live` hits all and `fresh` hits 288. `wait` hits 1,478 and misclicks 58 times after crossing into frame 11. `forecast` converts these 58 misses into abstentions without losing a hit. Of 1,478 dispatches, 288 are on time and the latest occur at 180 ms.
- `vanish` and `shift` remove the target or move it horizontally by 12 pixels at 160 ms. `live` catches 288 in each group. Both waiting policies reject all. `drop` also loses the disappearance frame. All `live` attempts miss and the last three policies abstain throughout.
- `hidden` removes the target at 162 ms. It has exactly the same visible history as `stable`, so the 1,478 forecast hits all become misses. `blur` erases only the observed marker. `rebound` removes the target at 160 ms and restores it at 162 ms. Both look like `vanish` to the controller, so waiting rejects every case even though the target is present by dispatch.
- `stop` cancels at 159 ms, `switch` replaces the request at 163 ms and `tie` combines disappearance at 160 ms with cancellation at 164 ms. `input` blocks 1,152, 384 and 384 respectively. `forecast` still dispatches 288 stale commands, all from switches after a 162 ms handoff. An additional millisecond sweep confirms that an otherwise accepted action cannot be stopped after handoff through dispatch. Delaying handoff shifts this interval. Reducing T directly narrows it.

## Replay

The archive groups by scene, L, T and policy. Each clock holds absolute microseconds for frame availability, cutoff and potential dispatch. Missing frames have null availability. Outcome strings follow the 96 original indices. No GPU or weights are required. A separate reconstruction from both prior archives matched the original movements and all 92,160 outcomes.

~~~sh
python -B -m openskydive.flow.cancel --verify research/flow/cancel.json.gz
python -B -m pytest -q tests/test_flow_cancel.py tests/test_flow_cancel_gate.py
~~~
