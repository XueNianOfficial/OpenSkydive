# Reader / Qwen: do not turn event elapsed time into kernel overlap

**Scope.** This is a read-only Python standard-library report for archived time metadata. It does not probe a desktop or GPU, launch CUDA, grant a scheduling slot, certify source provenance, or alter any runtime. Both the matched desktop scorer and its real-device conclusions remain unchanged. All calculations are on half-open intervals at the reported precision; normalize source decimal digits exactly to integer nanoseconds before union/intersection and never combine separate trials. Reject sub-nanosecond values or magnitudes beyond signed 64-bit bounds rather than rounding a Decimal into a fabricated timestamp.

## Three evidence levels

* In `openskydive.paired.v1` (`DeviceSpans.take` at 0854840), `start` and `submitted` are host perf-counter samples and `cuda_ms` is a difference between two CUDA events. The reporter can measure overlap of the **host submission brackets**, not the device start of either operation. Do not add `cuda_ms` to a host timestamp. Even nominally concurrent event brackets can enclose gaps.
* A contention recording with `t_abs` and `host_ms` supports **host call** coverage, not kernel coverage. Missing starts, unsynchronized clocks and missing phases are not evidence of zero. Board/SM utilization, free memory, and (unattributed) GPU work do not substitute for stage attribution or proof of idle. A call cap can leave the second stage unsampled for most of a long request.
* To test actual simultaneous execution, normalize **individual, attributed GPU kernel execution** intervals from an independently verified complete profiler export. Use the same device, process scope, timestamp domain and measurement window. A graph launch or NVTX range alone is not its child kernels. Correlate graph children if needed; unmapped in-scope work makes the complete conclusion unknown. This generic census does not certify its mapping. For a CPU-only import of a marked Nsight SQLite export, see [NSYS_OVERLAP.md](NSYS_OVERLAP.md). Model correctness, wall latency, task completion, prompt length, and kernel overlap are different quantities.

## CPU reproduction

Use a trusted pre-existing digest of the input, not one delivered by an untrusted data producer. Fixed01 and heldout01 hashes below were checked against the committed 0854840 summaries. No private files are included.

```text
python -m openskydive.duplex.device_overlap_audit paired <fixed01.jsonl.gz> --sha256 6eec507727524612f2e7697cb5d63c27fde12c433352ab081c26905e04cf8481
python -m openskydive.duplex.device_overlap_audit paired <heldout01.jsonl.gz> --sha256 2258c2a59ebc2fce4ce47b31da9f9b6aad5dda40f7d543fb7951ce2088b27786
python -m openskydive.duplex.device_overlap_audit contention <probe.json> --sha256 <pinned-digest>
python -m openskydive.duplex.device_overlap_audit kernels <normalized.json> --sha256 <pinned-digest>
python -m pytest -q tests/test_duplex_device_overlap_audit.py
```

Each compressed paired archive is read once, digest-checked, then parsed from the same bytes; the manifest's full trial order and required typed run/mode identity are checked; identity labels cannot contain paths or control text. The startup metadata and four warmup trials in each archive are outside the measured trial rows. This report does not re-audit action scores, pictures or trials for semantic correctness. Empty event records and trials with no device timings and no explicit abstention journal are rejected. A declared pre-model abstention requires matching failed requests and abstaining bindings, zero tokens/vision frames, and absent decode/read/action evidence. Keep those trials in order but count them separately rather than reporting zero overlap. A single missing stage is also separate. The full mode host-intersection field is null when any trial lacks both stages; the observed subset sum is labelled independently and null when no trial has both stages.

| Dataset | Serial | Parallel | Paced | Priority |
|---|---:|---:|---:|---:|
| fixed01: trials with positive host submission intersection | 0/112 | 112/112 | 112/112 | 112/112 |
| fixed01: sum of within-trial intersections, ms | 0 | 5601.768 | 1780.760 | 1810.521 |
| heldout01: trials with positive host submission intersection | 0/48 | 48/48 | 48/48 | 48/48 |

The real prior probe02 records 400 concurrent reader calls and 8 decoder calls, but lacks the per-call absolute starts: host coverage and kernel intersection are **unknown**. In the independently read timestamped probe03 (digest prefix `f3d940624997`), the reporter counts 3030/8 concurrent calls. All eight language **host calls** intersect at least one vision call. Unioned host overlap is 4701.612 ms of the 4741.417 ms language host union (99.16%); the missing 39.805 ms is not evidence of idle silicon. No common-clock device endpoints exist in these two reports. Descriptive nearest-rank device-event elapsed P95 for eight concurrent calls is 689.615 ms; at n=8 this is the largest sample, not an estimate of a population tail. Coverage cannot attribute the difference to compute contention. Only recorded warmups are excluded; warming a worker thread and whether a safety cap actually fired cannot be verified solely from the old input files.

## Normalized kernel census (experimental)

For a small executable example see `census()` in the focused tests. The root uses format `openskydive.kernel-census.v1` and `evidence_kind` either `synthetic_fixture` or `normalized_profiler_export`. Capture records device, clock, `scope_pids`, exact integer `start_ns/end_ns`, booleans `complete/call_cap_hit/warmup_excluded` and nonnegative integer `lost_records`. Correlation keys `(pid,context,correlation)` bind to `reader/qwen/other`; the upstream collector is responsible for unique context-scoped IDs over the measurement window. Each kernel has `record_type:kernel_execution`, `id,pid,device,context,stream,clock,correlation,start_ns,end_ns`.

The analyzer excludes other devices and processes explicitly; it rejects contradictory overlaps on the same execution stream, mixed in-scope clocks, non-kernel activity, ambiguous IDs, bad timestamps, and mixing booleans with integers. It clips to the declared window, unions overlapping kernels within a stage, then intersects the two unions. Empty direct kernel censuses are rejected. An empty imported SQLite measurement can retain diagnostics but cannot establish overlap. Missing stage/loss/unassigned in-scope kernels/call cap/unverified warmup/incomplete collection give a null complete result and, when both roles actually have positive intervals, a separately labelled intersection of the *observed* attributed kernels only. Complete exact zero is possible only under that contract, with both roles observed. A synthetic fixture never becomes real evidence; a normalized export is conditional on its external source and independent instrumentation coverage.
