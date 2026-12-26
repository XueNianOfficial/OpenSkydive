# Duplex visual scheduling · paired Relay trials

[简体中文](./PAIRED.md) | English · [Scheduler review](./DUPLEX.en.md) · [Relay release](./RELAY.en.md) · [Source](../openskydive/paired/)

## Intake · 2026-12-26

The isolated worktree starts at `ccc925a`, one handoff document ahead of `main` (`00083e9`). The other worktrees, uncommitted changes, local native client and published artifacts remain in place. All input is fictional and confined to the project's own headless Edge page. System desktop capture, OS input and native training remain paused.

- [Offline checks](./paired/admission.json): dependencies passed. All 738 indexed Qwen3.5-4B tensors were present. The SHA-256 of each full shard matched the local download metadata for revision `851bf6e8`. The report also fingerprints both Relay checkpoints. Recomputing the audit over the 178 released trials reproduced `relay_audit.json` exactly. Local `Relay-14.zip` SHA-256: `742470feea77a48c21a58052c43672729f4015b680ad336af3779ad6b91b99ff`.
- First suite: 420 passed, one Motor load failure due to a missing `artifacts/motor/icons.npz` in the isolated copy. Restoring that existing fixture gave 421 passes with CUDA enabled. Model weights and test expectations were unchanged.
- **CPU simulation**: [AB/BA repeat](./paired/cpu-priority.json) of the same 58 frames. Regular scheduling detected 5/10 in each order, priority 10/10. Total fake encoder calls were 22 and 34. The freshness report matched the [previous JSON](./duplex_vision.json) exactly: zero stale reads across 100 boundaries during pacing and another 100 during encoding. The 4 ms encoder is simulated.
- **Pre-change browser smoke with real models**: [eight traces](./paired/pre-change.json). RTX 5090 with frozen Qwen and CUDA Reader; CPU Effect and Receipt. Zero-based cases 8, 14, 22 and 25 ran once each. Original parallel and serial each finished 4/4, 2/4 strict, 2/2 revisions and zero newly issued obsolete actions. End-to-end P50/P95: 810.334/1261.589 and 716.293/1442.074 ms respectively. Case 8 recovered from misrouting and rejection; 22 corrected a truncated save. This small run establishes runnable controls.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -B tools/check_env.py
& $py -B -m openskydive.paired.evidence
& $py -B tools/duplex_stream_priority_probe.py --balanced
& $py -B tools/duplex_vision_ablation.py
```

See [setup](../docs/REPRODUCE.en.md). The full suite also needs prior training fixtures. The original partial evaluator replaces `artifacts/relay/relay_results.json`; we ran it once in a clean worktree and archived the result separately.
