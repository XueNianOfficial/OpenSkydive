# Stage 15 · Duplex review and reproduction

[简体中文](./DUPLEX.md) | English · [Home](../README.en.md) · [Modules](../openskydive/duplex/)

The main branch includes independently tested scheduling, plan validation and offline scoring components. The default Relay entry point is unchanged. [Stage 14](./RELAY.en.md) remains the latest release evaluated end to end in an isolated browser.

## Review scope

The [checkpoint at 9d5f707](https://github.com/XueNianOfficial/OpenSkydive/blob/9d5f70753b5b83642c0891320e2fab1aed2de835/research/DUPLEX_STAGE15_CHECKPOINT_20261226.md) on `research/duplex-stage15-checkpoint-20261226` spans 106 commits since `d7e135e`, including overlapping Relay and Atlas work. We ran all 48 `test_duplex*.py` files in a separate unmodified checkout with CUDA disabled and Hugging Face offline. **934 tests passed and 27 failed.**

| Failures | Count | Decision |
|---|---:|---|
| Whole-run Windows Graphics Capture acquisition | 17 | Implementation differs from the frozen draft. Defer integration. |
| Capture diagnostics, timing, pulse and replay | 7 | Source digests differ from the expected versions. Defer integration. |
| Training and shard binding | 2 | Source or draft mismatch. Defer integration. |
| Stale frame regression | 1 | The test bypassed construction and lacked `seq`. Use the real constructor and retain time, sequence, source and generation checks. |

Multiple failures share a prerequisite. Frozen digests were left intact. This integration excludes the native client, capture and input drivers, datasets and weights.

## Changes

- [Streams](../openskydive/duplex/streams.py) and the [coordinator](../openskydive/duplex/runtime.py) accept injected adapters. A newer screenshot can carry an older prediction. Consumers check provenance and reject cached results after a producer fault or shutdown. An idle reader exits without waiting for an extra frame. The rate-limit regression waits for the last encoded frame instead of sleeping for a fixed interval.
- Extending preemption and repeated cancellation tests to the default mode exposed two failures. Both modes now request cancellation immediately and retain the model lock and busy flag until decoding ends. A non-cooperative decoder can delay the next request.
- Streaming remains the default. The optional [complete V3 route](../openskydive/duplex/v3_language_route.py) checks operations and literal bindings before releasing a plan. [Prefix preparation](../openskydive/duplex/plan_prep_v3.py), the [commit gate](../openskydive/duplex/plan_commit_gate.py) and [toggle validation](../openskydive/duplex/toggle_state_gate.py) are separately testable experiments. The default path does not enforce every experimental check. Structural validity cannot establish intent.
- The [timeline](../openskydive/duplex/evaluate.py) uses action receipts. The [paired scorer](../openskydive/duplex/paired_benchmark.py) evaluates supplied ledgers offline.

## Priority scheduling

The [paired probe](./duplex_priority.json) uses the asynchronous producer with CPU doubles, the same 58 frames and 10 changes per arm, a 4 ms simulated encoder and a 50 ms normal interval while language is busy. With `priority_vision=True`, predicted target changes can trigger earlier encoding at a minimum interval of 25 ms. A 100 ms watchdog checks changes elsewhere.

| Order | Arm | Detected | Encodes | Ready P50 / P95 in ms for detections |
|---|---|---:|---:|---:|
| AB | A baseline | 4/10 | 10 | 26.99 / 35.43 |
| AB | B priority | 10/10 | 17 | 4.70 / 21.92 |
| BA | A baseline | 6/10 | 11 | 34.34 / 51.26 |
| BA | B priority | 10/10 | 17 | 4.82 / 30.59 |

Priority scheduling reduced misses and increased encoder calls from 21 to 34. It remains opt-in. Percentiles exclude misses. These two repeats cannot establish model latency or desktop task success. A [separate freshness test](./duplex_vision.json) observed zero stale reads in 100 action boundaries during pacing and another 100 during encoding.

## Reproduce on main

Use the [installation steps](../docs/REPRODUCE.en.md) with a `main` checkout. These commands need no GPU, weights or desktop control.

```powershell
$py = ".\.venv\Scripts\python.exe"
$cases = (Get-ChildItem tests/test_duplex*.py).FullName
& $py -B -m pytest -q --tb=short $cases
& $py -B tools/duplex_stream_priority_probe.py --balanced
& $py -B tools/duplex_vision_ablation.py
```

All 302 Duplex tests passed in each of three consecutive runs. The full suite with local trained artifacts and `OPENSKYDIVE_CUDA_TEST=1` passed 421 tests, including 119 existing tests. Some existing tests skip on a clean install.
