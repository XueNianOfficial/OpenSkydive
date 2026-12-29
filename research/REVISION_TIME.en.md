# T1 · Which card first lit up about a second ago?

[简体中文](REVISION_TIME.md) · [Guide](REVISION_MEMORY.en.md) · [Training plan](REVISION_TIME_GATE_REGISTER.zh-CN.md) · [Independent evaluation](REVISION_EVAL_T1.en.md)

**Keep the real timestamp of each retained frame and anchor the query to message arrival.** On 384 pairs of simulated drags with identical pixels and different intermediate timestamps, the learned selector completed both sides of 211 pairs. Direct nearest-frame selection achieved 155, uniform interpolation achieved zero, and anchoring to the model reply achieved 76. A constant 32 ms calibration matched the learned selector in a separate decision-only comparison.

## What enters the policy

Frozen M5 `full_aug` 79501 processes each of 24 RGB frames as it arrives and retains two before any query. At the fork it reads both directions using those frames and the current screen. The controller, full 731229, runs in 50 ms steps with live RGB, its initial reference, the actual command history and recurrent state. The fork sets time zero.

A complete Chinese sentence arrives at tick 2 or 4. One frozen local Qwen3.5-4B call receives only the context and sentence. It uses a single text forward pass, recording both the unrestricted first token and the scores for A–F. The six choices are first, second, hold, cancel, select by time and uncertain. The controller issues WAIT while semantics remain pending or unclear. Earlier commands can still take effect. Only a time request needs the temporal selector. No microphone or speech recognition is involved.

Define q as the message tick multiplied by 50 minus 1,000 ms. For each retained timestamp, subtract q and divide by 1,000 to get a signed offset in seconds. A shared 1→16→16→1 SiLU network without final bias scores each offset. Three 320-parameter models each apply a two-way softmax. Average their probabilities and break ties toward the first slot. Position, card identity, color and true onset are unavailable to this head. The teacher labels the event whose actual onset was closest to q.

## Training and a simpler explanation

Training uses 240 scenes × two opposite histories × two clocks × two receipt ticks, giving 1,920 examples. Each seed from 731351 to 731353 trains for 600 CPU steps with AdamW, batch 128, learning rate 0.01 and weight decay 0.01. We use the final update. On 32 development scenes the mean predicted both clocks correctly in 105/128 pairs. The three individual models scored 98, 100 and 105. Direct nearest achieved 98 and both the uniform and missing clocks scored zero.

After development, [one additional prespecified check](REVISION_TIME_OFFSET.md) swept integer offsets from −250 to 250 ms using only those 1,920 training cases. The rule maximizes correct single choices, then minimizes absolute and signed offset in that order. Moving q later by 32 ms was the unique best setting, with 1,774 training hits versus 1,720 for unshifted nearest. On held-out paired decisions the adjustment achieved 167/192 against 166/192 for the learned selector. The adjustment did not enter the timed control arms. Of 384 retained timestamps, 206 trailed the true onset. The median gap was 14.5 ms. This supports correcting late retention. The experiment does not establish that calibration requires a neural network. See [the third clock](REVISION_EVAL_T1B.en.md) and [onset propagation](REVISION_ONSET_REGISTER.zh-CN.md).

## Timing and four policies

Each message crosses two histories, two clocks, swap or no swap, and two receipt ticks. All policies share the same model reply and host-ready timestamp. The four policies use the learned score on observed times, direct nearest on those same times, an endpoint-interpolated clock passed to the learned scorer, and the same scorer with q shifted by the observed reply delay. The two 32-trajectory batches start two ticks apart. Both poll one common readiness boundary before processing serially within the tick. The 48 independent time-query scenes each contribute eight pairs. Only 3/48 messages succeeded on every branch.

The first attempt stopped before model loading with zero calls because the input package specified a different shared context. The original included reminders about two flashes and independent messages. The [transport record](revision_evidence/clock_transport/transport.json) documents a separate copy using the runner's locked short background about a copy already being dragged toward the first card with the button still held. The 96 message texts, IDs and order remained byte-identical. This second attempt was the only measured run. The effect of changing the shared context remains unknown.

The local RTX 5090 used PyTorch 2.12.1+cu132 and Transformers 5.27.1. The CPU loaded and warmed the visual, motor and time components first. A separate worker loaded local BF16 Qwen with SDPA, hub kernels disabled, no network and a 12 GiB allocator limit. Three language warmups preceded the 96 calls. Arrival to host-ready time was 161.89 ms median and 193.09 ms p95, excluding loading. Writing a batch of four complete 24-frame histories took 102.98 ms median. The longest foreground tick took 42.93 ms, with no missed 50 ms boundary. The 135.86 s run includes the language worker startup, model loading, warmup and shutdown. Cold start was not separately measured. These are batched measurements on generated frames.

## Reproduction

The first two commands use only the standard library to recompute the development pairs and audit the measured tables. Retraining requires the [vision](REVISION_MEMORY_TRAIN_ROBUST.en.md) and [control](REVISION_CONTROL.en.md) checkpoints at their documented locations. Use fresh output directories. The CPU mock always returns a time request after a nominal 145 ms delay. The formal run needs a local `models/Qwen3.5-4B` checkpoint and sufficient CUDA capacity. A fresh wall-clock run may yield different actions. Run from the project root.

```powershell
python -S -m openskydive.revision_memory.training_report
python -S -m openskydive.revision_memory.clock_audit_report
python -m openskydive.revision_memory.time_train --out artifacts/time/rebuild
python -m openskydive.revision_memory.time_run --mode mock --weights artifacts/time/rebuild --out artifacts/time/mock-new
python -m openskydive.revision_memory.time_run --mode lock --weights artifacts/time/rebuild --out artifacts/time/lock-new
python -m openskydive.revision_memory.time_run --mode formal --weights artifacts/time/rebuild --lock artifacts/time/lock-new/protocol.json --inputs research/revision_evidence/clock_transport/inputs.json --out artifacts/time/formal-new
```

See the original [training record](revision_evidence/clock_train/training.json) and [execution summary](revision_evidence/clock_train/summary.json). A new lock identifies a separate run.
