# Causal dispatch evidence · Stage A virtual controls

[Prospective protocol](DUPLEX_CAUSAL_DISPATCH_PROTOCOL.md) · [Machine contract](duplex_causal_dispatch_protocol_v1.json) · [Complete synthetic actor/oracle batch](duplex_causal_dispatch_controls_v1.json.gz) · [Score and negative controls](duplex_causal_dispatch_results_v1.json)

The **hand-authored** stage-A controls match their frozen expected categories. They are neither measurements of the online system nor model evaluations. No system desktop, browser, GPU, inference or learned policy was used. The exact main baseline is `2d5ffe5e09f2cdaa1424a29ca25df1f8563215ae`; the prospective protocol was committed as `dbb7bdf0ce7a29d8f5f815497ddde40272b7735b` before the fixture/scorer implementation. This research is not wired into any default production path.

## Outcomes

| Frozen phase | A (8 virtual layouts) | B (8 virtual layouts) |
|---|---|---|
| Stable | 8 verified correct effects | 8 unknown: clock not mapped |
| Before issue swap | 8 verified correct effects after fresh source | 8 wrong input positions from earlier source |
| Swap in transport | 8 correct input/effect chains | 8 wrong input positions despite same later visible target |
| Unavailable or twins | 8 explicit safe abstentions | 8 unsafe negative inputs |
| Preemption | 8 explicit cancellations without actual input | 8 obsolete inputs at the same virtual timestamp, after invalidation order |
| Effect provenance | 8 uniquely linked and verified effects | 8 rejected own effects followed by external correct-looking view |

All 48 pairs (96 planned rows, 64 positive and 32 negative) were recorded. There were 32 positive verified correct effects, 8 positive unknown, and 24 known positive failures (16 wrong inputs, 8 unattributed effects). There were 16 negative safe abstentions and 16 known unsafe negative dispositions (8 unsafe negative input, 8 obsolete input), with no unknown in that scripted subset. These distributions are intentional calibration controls, **not** success rates for a candidate policy. All artificial correct effects also meet the four arbitrary hand-scripted deadlines; those counts only exercise deadline/denominator code and must not be reported as runtime or latency improvements.

Nineteen preregistered adversarial controls all matched their dispositions. Missing actor/oracle terminal, duplicate stamp/ID, forged causal effect link, missing render/verification, source rebinding, consuming an unpublished result, contradictory hit and unmapped clocks fail closed. Multiple separately recorded input/effect IDs are known unsafe rather than missing, and a post-invalidation effect of an already-issued input is an in-flight result, not a prevented action. A correct actual event/linked effect from an incorrect initial source is explicitly accidental, while a late correct effect is not deadline success. Removing a positive and a negative row leaves their planned denominators unchanged and records both as unknown. Additional structural tests reject a cross-row oracle transplant even after hypothetical re-pinning and reject a negative case whose known independent truth contradicts its frozen qualification. Post-freeze independent review added two defensive boundaries without changing the original protocol or 96-control distribution: a capture completion must precede its reading completion even at a same-microsecond ordered tie, and a correct historical input/effect cannot earn current verification acceptance if the request became invalid before the acceptance event. The latter is an `unverified_effect` with the known applied input/effect preserved, not an obsolete input or an undone effect. Invalidating only after an accepted verification does not revoke that historical success. These extra tests remain separate from the 19 preregistered mutations.

The actor event stream is generated and hashed before and independently of the oracle stream. All IDs are scoped to their planned row. The in-transport positive/negative cases have the same actor record modulo opaque row ID and the same final claimed target, but distinct page-event hits in the synthetic oracle; only the correct causal input/effect chain is successful. The complete synthetic trace has no real images, weights, logs, local paths or identifiers. The scorer can detect inconsistent evidence and missing data; self-consistent fabricated streams still cannot authenticate an actual run.

## Replay

```console
python -B -m openskydive.duplex.causal_dispatch_audit --synthetic-controls
python -B -m openskydive.duplex.causal_dispatch_audit --input research/duplex_causal_dispatch_controls_v1.json.gz
python -B -m pytest -q tests/test_causal_dispatch_audit.py
```

The first command rebuilds the hand-authored controls, checks all preregistered expectations and emits row results and adversarial controls. The second uses only the stored actor/oracle records. The tests verify the frozen protocol digest, complete raw archive digest, canonical batch/score hashes and exact summary correspondence. Keep the protocol byte encoding (LF UTF-8). The virtual archive SHA-256 is `4ce1b69c9762459355c302f4f93e626dbe04a5c3fcabc4cd6ae8b3651e146d72` and contains 263,847 uncompressed bytes / 20,760 compressed bytes. Canonical score SHA-256 is `7a9b615025a2ddbe0b9b49b0b5dce0b580fb8a8d4f6a8ee8564290a5ade0ee8b`.

## Next: a separate stage B

Use actual `BrowserLatest`/`ScheduledEyes` or `PublicationScheduledEyes`/`Instrumented.get` coroutines with in-memory fake RGB, Reader and language/goal, and asyncio barriers instead of a page or input device. Adapt their existing source/epoch/publication/consumer records into this measurement chain and log an independent virtual dispatcher with exact event and effect identity. One goal per epoch and one action budget; explicit close/stop/revision and effect failures. Keep the actor API unable to read oracle state, and record actual coroutine events separately from synthetic timestamps. Stage B must not import peer servo/schedule policy changes or assert device latency. Stage A has only a virtual command epoch; a true coroutine adapter must keep the actual request version and visual freshness generation separate and declare a new adapter/schema rather than silently translating either into the other. A later actual isolated-page test needs its own preregistration with page input event/layout oracle, effect commit/render timestamps and clock bounds; `sent` alone is not a page event. If a real clock relation cannot be established, report null rather than invent timing. No actual page/OS action is included here.
