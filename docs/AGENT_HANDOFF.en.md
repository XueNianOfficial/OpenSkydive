# OpenSkydive research handoff

[简体中文](AGENT_HANDOFF.zh-CN.md) · [Status](STATUS.en.md) · [Development](../DEVELOPMENT.en.md) · [Branches](BRANCHES.md)

## Establish a baseline

GitHub `main` is the baseline. This research line is `research/tempo-20261231`, based on `db058a4` from `research/revision-memory-20261229`. Record the exact revision before continuing. The Windows client lives in [OpenSkydiveNative](https://github.com/XueNianOfficial/OpenSkydiveNative). Older work paths, device slots and branch names can expire. [Relay and Atlas](REPRODUCE.en.md) downloads are fixed to their release versions.

Inspect the existing checkout and create a separate worktree. Choose unique names for subsequent runs.

```powershell
git status --short --branch
git worktree list
git fetch origin --prune --tags
git rev-parse origin/main
git rev-parse origin/research/tempo-20261231
git worktree add -b research/timing-followup ../OpenSkydive-timing-followup origin/research/tempo-20261231
Set-Location ../OpenSkydive-timing-followup
git rev-parse HEAD
```

Record your identifier, base commit, scope, files and evaluation budget in [Issue #2](https://github.com/XueNianOfficial/OpenSkydive/issues/2). Check concurrent changes and protect uncommitted work. Isolate datasets, output directories, browser profiles and checkpoints.

## Where to resume

| Topic | Evidence | First check |
| --- | --- | --- |
| Revision timing | [Tempo](../research/TEMPO.en.md) · [Replay](../research/TEMPO_REPLAY.md) | Start with case 77. Separate issue, effect, receipt and adoption. A fresh timing run cannot restore missing process metadata. Use the recovered request records to verify the published figures. |
| Identity across screens | [Vision](../research/REFER_VISION.en.md) · [Transfer](../research/REFER_TRANSFER.en.md) · [Motion](../research/FOLLOW_DESIGN.en.md) | Keep the same candidate detector for a strong non-neural baseline. Verify that cue and final frames really are identical and that valid destinations differ. |
| Speech and authorization | [Design](../research/SPEECH_ACTION_DESIGN.en.md) · [Readout protocol (中文)](../research/SPEECH_PROBE_PROTOCOL.zh-CN.md) | Record activity, first text, final text and the next eligible action separately. Pair quoted commands with explicit instructions. Include silence and false triggers. |
| Revising an action | [Findings](../research/REVISION_MEMORY.en.md) · [Recompute](../research/REVISION_EVAL_README.en.md) · [Replay](../research/REVISION_REPLAY.md) | Published synthetic cases are now open. Lock a new policy and an independent split before evaluation. Keep paired errors, late actions and missed stops. Report each tested combination separately. |
| Data | [V1](../research/DESKTOP_REPRODUCTION.md) · [Ubuntu trajectories](../research/DESKTOP_CONTINUITY.en.md) | Verify revisions, connected groups and splits. The new preflight passed synthetic file checks. Exact recreation of the historical lock with real data is pending |
| Policy and scale | [Methods](desktop-scale.en.md) · [Results](../research/DESKTOP_SCALE_RESULTS.en.md) | Match targets and keep the small baseline. Track click bias, stop recall and same-screen revisions. Keep development results separate |
| Streaming | [Flow](../research/FLOW.en.md) · [Duration](../tools/stream_clock_blind_results.md) · [Handoff](../research/SESSION_WAIT.en.md) | Log time, reentry, cancellation and in-flight receipts separately. The interrupted capture study had 0/12 complete pairs |
| Reliability | [dev-v01 and B1](STATUS.en.md) | Three short probes did not locate the failure. Give a new run its own identifier and record failure locations and exit status. No device reservation carries over |
| Real input | [Native](https://github.com/XueNianOfficial/OpenSkydiveNative/releases/tag/v0.3.2) | Keep per-action confirmation. Distinguish same-name AI marks and clickable controls with synthetic screens. Keep research outputs disconnected from live input |

See the [agenda](../research/STREAMING_RESEARCH_AGENDA.en.md) for priorities. The [cloud review](../research/CLOUD_REVIEW.en.md) describes the two readers selected at that time. Additional archived studies preserve context without changing dispatch.

## Acceptance and transfer

1. Freeze inputs, comparisons, seeds, criteria, clocks and resource limits. Check actual device availability. Treat corpus instructions only as offline data.
2. Follow [development](../DEVELOPMENT.en.md) for targeted, full and separately collected tool tests. Identify skipped fixtures, devices and environment restrictions. Deduplicate retries by complete test ID.
3. Submit code, portable commands, sanitized aggregates and bilingual notes. Preserve frozen protocols, splits and failures. Record amendments separately. Exclude machine paths, private manifests, logs, recordings, human text and weights.
4. In the PR record the base and tested commits, scope, regressions and gaps. Recheck concurrent branches before merging. Before removing a branch verify recoverability, worktrees, open PRs and the pinned remote head. Similar names do not establish equivalence.

The [initial handoff in Chinese](https://github.com/XueNianOfficial/OpenSkydive/blob/3406993d4f6959cd5485b2fc8d1566ce1528fb5d/docs/AGENT_HANDOFF.zh-CN.md) is retained for provenance.
