# What two remembered screens can establish

[中文环境协议](REVISION_PROTOCOL.zh-CN.md) · [中文验收协议](REVISION_PROTOCOL_EVAL.zh-CN.md) · [Study design](REVISION_DESIGN.en.md)

The experiment uses an isolated 80 × 48 RGB editor. The task begins with a copy already held in the middle of the screen. Two cards have flashed in sequence and both flashes have disappeared. The agent receives one of four requests. It can place the copy on the first or the second card that flashed, keep holding without moving, or cancel the drag. The request can also change while earlier moves are in flight.

Every motion and outcome belongs to the simulator. The scripted initial press, typed intent categories, fixed action vocabulary, visible gate, and two candidate cards restrict what the results can establish. The permanent original and blue annotation are immutable under this action set. Their survival provides no evidence of learned protection. The editor contains no speech decoder or desktop connection.

## Defining one independent observation

A base scene sets layout, timing, distractions, initial commands, display rate and command lag. Four histories exhaust both possible sides for each flash. A check flips each of the two underlying choices and verifies that only its own cue images change. Display timestamps, prior commands, final pixels, and prepared state stay identical. Either both flashes or neither flash can refer to a given side. The cues carry different visible white marks even when one card flashes twice in succession.

Each history is written once before a request exists. For each choice of retained evidence, the same memory is copied to four requests and two exchange conditions. The targets can exchange positions after the request. All post-fork actions feed each branch's own RGB stream. One marker is attached to each target card, so the correct side can change while its identity stays the same.

The test distribution and three independent stress distributions each use base scenes 0 through 47. The time shift changes flash timing and display gaps. The style shift changes palette and position. The combined shift changes both. The main case shows each cue for one image. The separate repeat case holds a mark for two images. It reuses the underlying scenes and must not inflate the number of independent observations.

Each model pair thus yields 1,536 scored branches per domain and method. The primary test requires all sixteen history/request outcomes within one exchange condition to succeed. Average the two exchange outcomes and the three paired model initializations within each scene before averaging scenes. Differences are paired by scene. Each percentile interval draws 48 clusters with replacement 2,000 times using NumPy default_rng(29122026). It measures variation over sampled scenes. The three seeds remain bundled, as do both exchange settings. No adjustment was made for selecting a strongest comparator after testing.

## What the model can see

The online writer receives only the next RGB image and milliseconds elapsed since the first image. It never receives a negative countdown to a future user request, a proposed target, an object identifier, queue lag or the scene number. The two retained images occupy 23,040 bytes. Two exported int32 timestamps add eight bytes. The online implementation retains 23,088 tensor bytes per stream including int64 indices and clock state. Temporary tensors and model parameters are separate. After the request arrives, selected timestamps can be rebased relative to receipt. The reader uses the two images and current RGB to predict two initial directions.

The scorer records evidence coverage separately from giving both correct answers. A model can use two images of the same flash and still guess both answers correctly. Exact cue indices, full storage, a hard-coded pixel reader, and a constant answer are diagnostic controls. The pixel rule assumes this editor's signal convention. The training teacher abstains on placements when a pair lacks two distinct markers. This threshold creates non-additive pair values even when individual frame ranking can find an optimal pair. Learning those values alone does not demonstrate general complementary reasoning.

## What counts as an action

A 50 ms simulation tick first settles previously issued commands due now, then accepts an updated request and image, then issues one command. The control policy sees its own actual previous send. The simulated lag is one to three ticks, fixed per scene and first-in-first-out. No previous command is cancelled. There are sixteen issuance slots numbered 0–15. Effects due at tick 16 count. Later effects are drained and recorded as violations. Moving four steps places the held copy over a card. An early release, a wrong landing, a duplicate commit, movement after commitment or an overdue non-wait command fails the episode. Holding forbids new motion after receipt. Cancellation requires exactly one new cancellation and no other new effect.

Revision probes begin with a first-flash placement and deliver the four final requests at tick 2, 4, or 8. The motor ablations also run the tick-4 probe. Every branch is executed independently. Repeating the same request can accept its previous completion. Changing from the first to the second reference requires a fresh release even if the two cards happen to be the same. Report commitments already effective at receipt separately from those signed but still travelling. The tick-8 feasibility diagnostic only explains outcomes after scoring. All swaps and gate changes are visible by then, so the final planned offset after queued moves, exact remaining distance, and actuator lag give the earliest possible landing. None of that diagnostic information is provided to the deployed policy.

## Checks and reproduction

The primary policy and every revision branch run the actual controller. For other arms the fixed controller consumes a discrete direction or a hold/cancel head. With identical starting pixels, exchange, lag, and head, all future physical states are deterministic. Only such matched motion paths can be shared within the same policy and world. Every target still receives an independent queue reconstruction and physical verdict. A rotating 1/16 of each eligible arm is rerun through the model. Raw proposals, dispatched commands and all result fields must agree. A discrepancy stops the run. Rerunning without reuse requires a fresh directory. This offline optimization establishes no serving latency improvement.

From the repository root, after the registered checkpoints exist, the following commands perform a development-only smoke test, create a lock, run the frozen split and then independently reconstruct each ledger. Use a new output directory for every new run.

~~~text
python -m openskydive.revision_memory.run_eval dev --out artifacts/judge/dev
python -m openskydive.revision_memory.run_eval lock --out artifacts/judge/lock.json
python -m openskydive.revision_memory.run_eval heldout --lock artifacts/judge/lock.json --out artifacts/judge/formal
python -m openskydive.revision_memory.run_eval check --out artifacts/judge/formal
~~~

The local archive retains raw commands, pre-guard proposals, selected indices, reader scores, outcome fields, and audit membership. Its profile times a single warmed stream on the CPU. It excludes speech recognition, screen capture, remote execution and actuator travel. Full-history and privileged-index arms are separate diagnostic budgets. The compact evidence verifier recomputes counts and paired differences from the released masks without needing model weights.
