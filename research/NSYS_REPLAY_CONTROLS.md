# Independent synthetic controls for graph replay identity

This is a public, reproducible CPU control suite for a proposed **optional post-hoc diagnostic**, not a new identity resolver. It contains no profiler export, raw kernel records from a real machine, captured pixels, weights or private input. The default importer is unchanged: duplicate scoped grid IDs are rejected.

## What is being checked

The synthetic SQLite export uses public field names and explicitly artificial kernel strings and launch dimensions. Qwen's three replay execution unions are [130,160), [230,260), [330,360) ns; Reader's three positive kernel intervals total 35 ns, intersecting those unions for 12, 8 and 5 ns, total 25 ns. The Qwen union is 90 ns. The touching-interval control has an observed zero with both roles present. All numbers are synthetic, not actual Nsight output.

The positive replay control intentionally repeats the same graph ID/node/grid pairs across three distinct successful correlated APIs on the same launch thread, with separate execution intervals. Another valid case adds a separate one-shot prefill executable next to the repeated step graph (Qwen union 97 ns, observed overlap still 25 ns). The suite independently challenges duplicate rows, same-launch duplicates, changed node/graph/signature, missing identity or signature, ambiguous/failed/out-of-window API, direct-grid collisions, missing nodes, execution collisions, same-stream overlap, wrong/unfinished markers, and uncertain graph-role attribution.

The optional replay path is **post-hoc partial evidence only**. Even when a constructed fixture otherwise attests complete coverage, it must not emit a formal intersection: the observed 25 ns or 0 ns is checked, while `kernel_intersection_ns` must remain `null` with `post_hoc_replay_grid_identity`. Unknown loss must also remain explicit. A formal synthetic 25/0 is expected only from the ordinary path with unique valid IDs and complete positive observations of both roles. A candidate that returns null for every case is not sufficient: invalid reused identities must be explicitly rejected, not silently admitted into the partial diagnostic.

## Independent whole-launch omission

One fixture retains **three successful graph-launch API rows** while deliberately omitting every child record of the second launch; this is constructed uncertainty, not a claim that any real run lost a whole launch. Its manifest has incomplete coverage and unknown loss. Only two child-bearing replays remain. If the opt-in implementation emits a diagnostic rather than rejecting, the observed overlap must be 17 ns and complete overlap null.

The replay diagnostic field named `successful_replays` is the count of observed child-bearing replays in this control, not a proof that all successful APIs have complete node coverage. The acceptance report explicitly records three fixture API launches, two reported child-bearing replays, one fixture unmatched API. Rejecting the entire case is also fail-closed. Do not infer an unmatched real launch unless the actual captured API/node linkage independently shows it; do not transform missing data into observed zero.

## Running the controls

Ordinary CPU CI needs only the public default importer:

```text
python -B -m pytest -q tests/test_duplex_nsys_replay_controls.py tests/test_duplex_nsys_overlap.py tests/test_duplex_nvtx_roles.py tests/test_duplex_device_overlap_audit.py
```

The full acceptance helper requires **explicitly supplied** normal and opt-in callables (taking synthetic SQLite bytes and manifest). It never imports or fetches a candidate at runtime on its own. Once the candidate is reviewed and present in an independent environment, for a candidate exposing the optional `replay_grids` argument:

```python
import sys
sys.path.insert(0, "tests")
from test_duplex_nsys_replay_controls import verify_opt_in
from openskydive.duplex.nsys_overlap import audit_sqlite

results = verify_opt_in(
    audit_sqlite,
    lambda raw, meta: audit_sqlite(raw, meta, replay_grids=True),
)
print(results)
```

This is not a default CI import of the unmerged opt-in implementation. The verifier keeps ordinary unique-ID controls on the default path, requires the default to reject all reused-grid scenarios, and checks the opt-in partial semantics separately. It includes harness counterexamples demonstrating that neither a fabricated complete value nor a permissive null-only resolver can pass.

The reviewed public candidate `e5e64bc9924575cd51a888a19b3f85b326bbc7a0` was separately loaded in memory and checked against its published source blob hashes. The 36-case acceptance run passed: nine ordinary controls, five valid replay diagnostics, twenty-one explicit identity/signature rejections, and the whole-launch omission partial case. No peer implementation was copied into this branch. This is synthetic behavioral evidence only, not independent confirmation of the reported raw device measurements. In particular, the real trace's reported loss/clock uncertainty still requires complete overlap to remain unknown, and traced versus untraced wall durations cannot certify a scheduling speedup.
