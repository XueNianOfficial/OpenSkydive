# Anonymous pulse exchange adapter (offline)

**Scope.** Issue #2 comment 8088481012 describes the unpublished pulse01/pulse02 paired.v1 logs as using windows.begin/ack/until, captures.start/end and readings.source/start/end on a shared perf_counter timeline (milliseconds); a last window can end with observation teardown. Those archives, their exact producer schema and mapping are not present in the verified public refs (checkpoint 9d5f707, relay integration ccc925a, memory e23c33b). That was the state of the original adapter investigation. The native paired archive reader now separately rechecks the public pulse01/02 records. This adapter remains a **normalized exchange contract**, not a guessed parser for pulse01/02, and does not compute new strict hit rates from those records. Their existing retrospective metrics should remain separate from a future preregistered tolerance experiment.

## Exporter handoff

Use [the JSON Schema](duplex_pulse_exchange_schema_v1.json) for the complete anonymous export shape. The adapter also checks facts not expressible by JSON Schema (exact file/contract pins, duplicate keys, ordering, session- and clock-consistent IDs, original source joins, and conversion uncertainty). A complete schema is a transport contract, not proof of actual event semantics or a completeness seal. Unknown evidence may be submitted as null or omitted: the adapter returns unknown with no score for the exchange, rather than silently dropping a row or counting a miss. Malformed evidence fails with a nonzero exit. No raw trajectories or images are required to publish.

| Normalized field | Producer meaning to authenticate before export |
|---|---|
| windows.begin | actual earliest stimulus issue/mutation |
| windows.ack | independently observed stimulus application/decode confirmation, not a sleep deadline / physical scan-out |
| windows.until | actual earliest next mutation, or actual observation end for the terminal window; end_kind explicitly distinguishes |
| captures.source/start/end | original immutable source identity and full pixel-acquisition interval, not republish time |
| readings.seq/source/start/end | consumption/inference identity, original source reference, actual calculation bounds |
| readings.ready | actual usable result availability in observer path, not presumed equal to inference completion |
| readings.observed_sha256 and annotation_sha256 | independently adjudicated semantic match including correct target position, and receipt binding that annotation to the source and reading; no image contents |
| clock_sha256 on row, window, capture, reading | same attested clock *and origin* for all events of an original session |
| origin_session_sha256, episode_sha256, window_index | stable original session, distinct per-window episode receipt, explicit window index; these must not be freshly relabeled per row |
| completeness_sha256 | independently authenticated evidence of retained observation opportunities, including misses |

The contract readiness=explicit requires distinct ready evidence. Only use readiness=end_attested if the independently reviewed producer mapping demonstrates readings.end is exactly result availability; it is not assumed merely because the field exists. If neither is authenticated, no strict rate. Export exact decimal text for millisecond timestamps (no binary float round-trip, no scientific notation); use a common attested origin earlier than all included measurements. Convert to integer microseconds by floor, preallocate at least an additional 1 us **per timestamp** in the externally pinned audit_manifest.timestamp_error_us above the producer clock error. The strict and exposure-difference margins are inherited from the previous window audit.

Every capture identity and read identity must be unique in its list, and a repeated identity across windows of the same original session may only refer to the exact original immutable times/content. Immutable source acquisition and reading start-through-ready intervals have separate window-membership evidence. If an interval lies unambiguously within one known measured window, its original identity must be retained in that row, not merely moved into another row of the same session. When an interval intersects a measured boundary, at least one plausible intersecting row must retain it. We use a two-stamp uncertainty margin (including conversion error) on exact decimal times; missing ownership or missing plausible membership returns unknown for the exchange, rather than redefining a missing hit. A source from before or between measured windows need not have an invented owner, and legitimate later immutable references/cache reads remain allowed. This consistency rule cannot establish completeness of evidence that was never exported. Multiple distinct readings may refer to the same original capture; the adapter's v1 frame ordinal is just a stable join key, not a new source capture. Original session IDs and window indices remain in source_joins. The v1 internal session key is the distinct episode receipt: **not** evidence that windows from one original session are independent observations. Report original session count, correlated-window reuse and descriptive matched window counts. Never interpret those counts as independent trial significance; balance/repeat at the session level for inferential comparisons.

## Pins and limits

Freeze the contract digest and its nested audit manifest (including nominal durations, AB/BA sequence and exposure tolerance) *before* running. Independently retain the exact completed export bytes' SHA-256 after recording; edits must not be blessed by computing a replacement pin. Producer, mapping, clock, annotations and completeness receipts are externally validated prerequisites; this CPU adapter checks identifiers, hashes and logical consistency only, not that evidence existed or was true. A run with a self-consistent forged certificate is not an authenticated experiment. The tool reports reported_only, never native validation. Historical logs with an after-the-fact tolerance remain retrospective, even if normalized with an after-the-fact contract. The synthetic fixture uses made-up pins as test values; it does not certify real observations. No private images, logs, paths or account information are included.

## Reproduction

```console
python -m pytest -q tests/test_duplex_transient_pulse_adapter.py tests/test_duplex_transient_window_audit.py tests/test_duplex_paired_benchmark.py
```

The fixture constructed in the adapter test file demonstrates four descriptive windows in two original sessions, including immutable source reuse and endpoint/precision counterexamples. It also covers missing proof/ready/annotation, cross-clock evidence, wrong semantic goal, inconsistent source/reading identities, changed external pins, duplicate JSON keys, interrupted runs and invalid partial order. A synthetic relocation of the measured B-window evidence into its later same-session row formerly changed B-only to neither under a recomputed hypothetical envelope pin. The adapter now returns unknown, and independently rejects reading-only relocation while retaining legitimate historical references and cache reads; a boundary-crossing acquisition cannot disappear into a wholly unrelated later window. No CUDA, model or desktop is opened.

Standalone synthetic example:

```console
python -m openskydive.duplex.transient_pulse_adapter research/duplex_pulse_exchange_example_v1.json --contract-sha256 b119ff609c672c2a04552949fdcacc56d0f2dcba326da05f4644ab2a57dd77cf --export-sha256 6b127c921b73263bc8ec5d7c522975d719e802f3b5b046b23a5061cc0e85d037
```

The exact example is LF-encoded; a line-ending conversion changes its byte digest. The result is reported_only, two original sessions, per-window descriptive counts B-only=1 and both=1. This is intentionally a toy demonstration and not a claim about any policy.
