# Prospective matched owned-window page-flip pilot (offline contract)

**Not executed; no native benchmark results.** Existing `duplex.evaluate` /
`duplex_trace_audit` retain their multi-app and host-span meanings. This
separate stdlib-only scorer targets the first safe one-window interactive pilot,
not passive capture or the historical Relay results.

## Freeze before execution

A is serial on-demand. Develop B1 (latest-valid-frame asynchronous perception)
and B2 (B1 plus cancellable, read-only prefetch) on *separate* development
fixtures; select one B, freeze the candidate-selection receipt before exposing
any of the eight matched cases. Do not compare B1 and B2 on this pilot, retune
after seeing results, or substitute a different checkpoint mid-run.

The fixture is a project-owned two-page test window. F means 0→1 and R means
1→0. Hidden layouts L1–L4 are frozen outside model access. Execute exactly:

| pair | layout | direction | arm order |
|---|---|---|---|
| 1 | L1 | F | AB |
| 2 | L2 | R | BA |
| 3 | L3 | F | BA |
| 4 | L4 | R | AB |
| 5 | L1 | R | BA |
| 6 | L2 | F | AB |
| 7 | L3 | R | AB |
| 8 | L4 | F | BA |

Each matched arm shares model weights, vision weights, prompt policy, resolved
prompt digest, executor, fixture build, exact semantic start-scene digest,
reset/warm-up, freshness and recovery policies, the independent visual scorer,
oracle and isolation auditor. Reset window, context, caches, and start page
before each trial. The start-scene digest should cover all model-visible pixels
(excluding only predeclared nonsemantic witness areas); the full captured RGB
has a separate digest. Codes L1–L4 and hashes are not policy inputs. SHA-256 pins
are frozen externally, before captures. Different generation per reused owner
is mandatory.

Use one non-idempotent accepted page-flip transaction per arm. No repeat on
uncertain effect; the pilot's recovery policy can still wait/observe/abstain.
Any future confirmed-effect retry protocol requires a different version.
Do not run until model/data/effect qualification, independent blinded visual
scorer, exact HWND/owner and input gates are independently verified. Use only
the owned fixture and project-local evidence, never another desktop/app.
Physical input needs separately coordinated permission. Actual user activity,
ownership loss, health/evidence anomaly or unsafe action stops the session;
no retry, no resume within that session.

## Ledger contract

Invoke with an evidence document and an **independently retained pre-run**
manifest hash (canonical compact sorted-key ASCII JSON, SHA-256):

```
python -m openskydive.duplex.paired_benchmark evidence.json --manifest-sha256 <frozen-hash>
```

The file contains exactly `manifest`, `records`, and `stop`. No GUI, model,
CUDA or OS input/capture is used by the scorer. Synthetic tests exercise this
entry point.

* The manifest schema is `openskydive.owned-page-paired-pilot.v1`;
  evidence_label is `synthetic` or `claimed_owned_fixture`, controls include
  the SHA-256 pins in `SHARED_HASHES` plus `serial`, `duplex`, and a common
  positive max_frame_age_us at most 2 seconds. Eight pairs encode the exact
  pair_id/layout/direction/order and prompt/start-scene hashes. Each trial
  binds this manifest and its mode/scene/prompt.
* `records` is an ordered prefix of the 16 attempts. Each records its
  owner_sha256, generation, externally audited ownership/trace/policy-isolation
  flags and receipt, terminal reason/time, frames, policy reads, accepted
  semantic actions (at most one), and independent fixture transition evidence.
  Explicit `stop` is required for a partial prefix. Any interrupted or invalid
  attempt forbids subsequent attempts. Absent attempts become NOT_RUN, not
  failures, timeouts, or completed trials.
* All times are integer microseconds on **one trial monotonic clock**, relative
  to prompt release at 0. The native collector must preserve its raw QPC
  evidence and prove the conversion/ordering independently; the scorer
  rejects unordered frame capture-start/source/end/available times and future
  source stamps. A starting frame must already be available and fresh at
  release. Every frame/action/transition belongs to the exact same owner and
  request generation, and a reused owner needs a new generation.
* Policy access records whitelist exactly prompt, owned RGB by frame sequence,
  model history and accepted motor receipt. Unexpected fields/channels are
  rejected; the scorer expects no oracle coordinates or hidden fixture
  metadata in policy records. Accepted page flip must cite latest policy-read
  RGB, model_rgb grounding provenance, a driver receipt, and a fresh source
  that still refers to the initial scene (any newer changed scene invalidates
  the action). No speculative input or oracle-selected coordinates.
* Independent fixture transition is a separately recorded effect, not an
  input-send callback. Visual labels and evidence are owned RGB frames scored
  without policy/arm or oracle metadata. A qualifying result is the first
  available frame with the goal label, changed RGB and scene digests, whose
  entire capture starts **strictly after** the correct transition associated
  with accepted owned input. A contradictory later visible label, multiple
  accepted page flips or transitions, or goal observed before/no oracle effect
  is an invalid result. The independently reviewed producer must bind the
  receipt digests to real durable logs and check that the oracle/scorer never
  served the live policy. This offline parser cannot prove producer identity,
  true independence, physical ownership, or the meaning of a receipt digest;
  it validates joins, chronology and asserted provenance, not actual pixels.
  Receipt digests must be per-record (not coarse session-file hashes), and
  may not be reused across roles or nominal trials.
  No native experiment is certified by this scorer alone.

## Metrics and stop behavior

* STRICT: nominal completion with one correct independently confirmed visible
  transition by 8s and no extra accepted action.
* EVENTUAL_ONLY: same evidence after 8s, by 12s inclusive.
* TIMEOUT: explicit terminal deadline at 12s, even when a visible effect was
  observed but the policy did not complete. The raw observed time remains
  visible in the report. UNVERIFIED: completion without eligible frame/effect
  proof. Both are capped at 12s for the **explicitly capped** paired metric.
* INTERRUPTED and INVALID have no latency cap and forbid later attempts.
  NOT_RUN is explicit and never imputed. Counts show planned/attempted/scored
  denominators; eventual includes strict, and paired differences use only
  pairs with two scored arms. Report the raw pair rows and the paired median
  B-minus-A cap; do not infer broadly from eight pairs, or report success-only
  latency as all-task latency. A negative delta alone is not superiority.
* GPU overlap is "not_measured." Host trace overlap, actual GPU kernel overlap,
  and user-visible correct task completion are separate endpoints. A separate
  short profiler run (if necessary and authorized) must not replace or alter
  the unprofiled matched pilot.

See `tests/test_duplex_paired_benchmark.py` for fully fabricated evidence
documents and failure cases. They are not real desktop measurements.
