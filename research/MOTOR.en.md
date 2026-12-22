# Stage 10 · From Desktop Frames to Single-Step Actions

[简体中文](./MOTOR.md) | English · [Project Home](../README.en.md) · Action & Memory Replay (locally generated `artifacts/motor/live/index.html`) · Joint Weights (locally generated `artifacts/motor/joint.pt`) · [Source Code](../openskydive/motor/) · [Replay Audit](./motor_audit.json)

In the Cloud Harbor simulator, the policy receives one 1440 × 900 RGB screenshot and its own history at each step, returning a single click, key press, text input, wait, or stop action. The executor performs that action and captures a new screenshot. The model can revise its next step between any two inputs and never invokes the multi-step scripts from Stages 8 and 9. Text is entered one field at a time (such as a four-digit seal code), and keyboard shortcuts count as one action.

## Observable Memory Updates

In the split-warehouse resupply replay (locally generated `artifacts/motor/live/index.html`), the order seed is 31184 and the layout ID is 592703. The three write gates at the bottom show how strongly each object slot updates from the current observation: near 0% preserves prior content, while near 100% overwrites it from the current frame. They do not represent confidence in action success.

| Steps | Actions and Cross-Window Information |
| --- | --- |
| 1, 4 | Read order, switch to inventory, and type `OP-16` |
| 5, 8, 14, 17 | Select the batch with quantity 7, retry after timeout, then reserve 3 more |
| 23, 25, 29 | Search `YG-7736-R3`, write voucher into memory, close document, and enter `1065` |
| 35, 38 | Re-read order after reroute and search `YG-7736-R4` |
| 40, 44 | Overwrite old voucher memory with the new revision and enter `2359` |
| 52, 62 | Look up receipt `YG-7736-ACK` using the retained order ID, archive it, and stop |

## Results and Analysis

### Cross-Timestep Modules

[Round 1 raw data](./motor_results.json) covers 75 closed-loop runs. Each configuration runs three order/layout pairs across all four task types plus one extra reroute injected during standard transfer dispatch. Controllers are trained with identical demonstrations, training steps, and initialization seed. The three temporal ablations—removing the GRU, removing recurrent attention, and removing both—are each retrained from scratch. The object-memory ablation uses the full controller while restricting each object readout to the current frame.

| Configuration | Completed | Protocol |
| --- | ---: | --- |
| Full policy | 15 / 15 | GRU, two-round parameter-shared causal self-attention, three object slots |
| Without GRU | 15 / 15 | Keeps causal attention and object memory |
| Without recurrent attention | 15 / 15 | Keeps GRU and object memory |
| Without both | 1 / 15 | Gives action head only current visual features and previous action; keeps object slots |
| No retained object state | 0 / 15 | Re-estimates all three object values every frame |

Removing either temporal module alone did not reduce success rate, whereas removing both exposed the history dependency. These tests support retaining at least one temporal mechanism, but cannot yet confirm a benefit from running both together. Actions and object fields were trained separately; this round compares architectures only.

### Cross-Window Memory After Joint Fine-Tuning

[Round 2 raw data](./motor_joint.json) covers 40 closed-loop runs on two order/layout pairs not used in Round 1. The three ablations each force one object slot to output only its current-frame reading while keeping all other paths unchanged and without retraining. Results apply to this checkpoint and do not replace separately retrained controls.

| Configuration | Completed | Observation |
| --- | ---: | --- |
| Full policy after joint fine-tuning | 10 / 10 | 392 decisions, zero business-logic validation errors |
| Disable order retention | 5 / 10 | One layout still kept the order visible; the other failed to copy across windows reliably |
| Disable inventory retention | 10 / 10 | Inventory table remained visible during quantity entry |
| Disable voucher retention | 0 / 10 | Could not enter the seal code accurately after closing the voucher |

The full policy executed 184 clicks, 102 key presses, 54 text inputs, 42 waits, and 10 stops. All 6 reroutes intercepted stale requests; the 8 dispatch tasks each sent once, and the other 2 were recalls. The 10 runs include orders reused for extra reroutes and do not equal 10 independent orders. Because the two rounds differ in size and orders, success counts cannot be compared directly to infer gains from joint fine-tuning.

> [!NOTE]
> On a local RTX 5090, the full joint policy had a median decision latency of 70.17 ms (P95: 89.49 ms). Timing runs from receiving the RGB array to outputting an action, covering visual encoding, temporal policy, object read/write, and coordinate prediction when needed, while excluding browser screenshots, input events, and virtual waits. Measurements come from paired evaluation and should not be treated as real-world desktop response time.

### Inventory Occlusion

The [single-step control](./motor_occlusion.json) uses 8 quantity-entry points from development trajectories. Recomputing the current frame under identical history, both the original frame and a frame with the inventory table temporarily occluded are re-encoded and tested with the full policy versus a current-frame-inventory-only policy. Other object slots remain unchanged.

| Current Frame | Retained Inventory Memory | Current-Frame Inventory Only |
| --- | ---: | ---: |
| Table visible | 8 / 8 | 8 / 8 |
| Table occluded | 8 / 8 | 2 / 8 |

Occlusion lasts for only one decision point. This supports that inventory memory bridges brief invisibility, without covering prolonged occlusion or the entire application disappearing.

## Implementation Scope

- Uses the frozen local `Qwen3.5-4B` vision encoder and Stage 9 pointer network. The temporal policy outputs specific keys, two wait durations, target classes, or text output channels; the pointer head predicts coordinates from pixel score maps; inventory row and station selection come from memory readouts. There is no macro fallback across consecutive actions.
- Order, inventory, and voucher each have an independent learnable write gate that blends new observations with previous state. Joint optimization backpropagates action classification, character output, batch and station selection, and memory write losses into the temporal controller and visual field network, allowing downstream character errors to update earlier write gates. `Qwen3.5-4B` and the click pointer stay frozen in this round.
- Training uses 24 trajectories (936 steps) and development uses 8 trajectories (312 steps). An additional 420 field-image sets were collected; dropping the unstable first frame during window resizing leaves 360 training sets and 59 holdout sets. Round 1 had 4 filename errors in holdout text decoding; after adding randomized field combinations to training, all 59 holdout target texts and row selections were correct, with 1 remaining available-quantity readout error. Because this holdout split was used during debugging, independent closed-loop evaluation uses different orders.
- Demonstration collection and auxiliary label generation read page content, whereas the runtime policy reads only screenshots and its own state. Legacy glyph templates and per-character matching have been removed, while window icon registration, fixed panel crops, field classes, restricted character sets, four-station one-to-one matching, and low-score click blocking remain. The action space includes 850 ms and 1000 ms waits. This implementation is an end-to-end operation prototype scoped to Cloud Harbor; open web pages, arbitrary resolutions, free-form typing, dragging, and unseen tasks have not been tested.
- Variants sharing an identical action prefix share the same screenshot and frozen visual encoding while keeping independent memory and decisions. After the first action divergence, the evaluator replays the shared prefix on the same seed and then runs each variant on fresh screenshots. Success requires passing environment checks and stopping voluntarily within 72 decisions. All 115 trajectories across both rounds (including failed controls) were re-executed on an independent desktop with identical final score fields. Fixed-time simulator events and extra reroutes test visual error recovery; free-form Chinese instructions were not re-evaluated in this round.

## Running Locally

With joint weights, Qwen, icons, pointer weights, and Edge dependencies present, run a single task from the project root. Outputs are written to `artifacts/motor/runs`, and the command prints the local replay path.

```powershell
.\.venv\Scripts\python.exe -m openskydive.motor --task reroute --seed 68215 --layout 45081
```

Reproduce training and experiments in the order below (requires Stage 9 pointer weights and window icons). After re-extracting training features, joint training automatically refreshes the `inputs.pt` cache.

```powershell
.\.venv\Scripts\python.exe -m openskydive.motor.teach
.\.venv\Scripts\python.exe -m openskydive.motor.examples
.\.venv\Scripts\python.exe -m openskydive.motor.features
.\.venv\Scripts\python.exe -m openskydive.motor.pretrain
.\.venv\Scripts\python.exe -m openskydive.motor.train
.\.venv\Scripts\python.exe -m openskydive.motor.paired
.\.venv\Scripts\python.exe -m openskydive.motor.joint
.\.venv\Scripts\python.exe -m openskydive.motor.live
.\.venv\Scripts\python.exe -m openskydive.motor.probe
.\.venv\Scripts\python.exe -m openskydive.motor.audit
.\.venv\Scripts\python.exe -m openskydive.motor.replay
```
