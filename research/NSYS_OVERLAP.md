# Nsight Systems SQLite: CPU-only Reader / Qwen overlap bridge

This is a **short-trace, one-export, one-serialized-process, one CUDA device ordinal** importer. It complements the generic [device overlap auditor](DEVICE_OVERLAP_AUDIT.md). It does not invoke Nsight, CUDA, a model, a desktop, or any capture. The SQLite fixture tests are synthetic; no actual Nsight trace was collected or analyzed in this round.

The [later measured study](OVERLAP.en.md) retains the original rejection for duplicate scoped grid IDs. Its optional `--replay-grids` path checks the identities of synchronous homogeneous graph replays and always reports a partial diagnostic. The study also verifies the actual issuing threads, launch inventory and observed children separately. The default importer keeps its original grid uniqueness rule.

## Capture contract

1. Use a separate short profiling run, not a performance baseline. Enable CUDA API, concurrent kernel activity, and **CUDA Graph node-level** collection rather than graph-level envelopes. Verify the installed Nsight options. Run both workers' warmups and drain prior device work before opening the measurement range. Do not add a device-wide synchronization to every measured step. Preserve a matched unprofiled control to estimate profiler overhead; a kernel overlap profile is not itself an end-to-end throughput result.
2. Instrument a single closed NVTX push/pop range `openskydive.measure` to bound the whole measured window. The coordinator can own this range; it does not lend its role to other threads. On the actual CUDA API-issuing thread, add closed push/pop ranges `openskydive.reader`, `openskydive.qwen`, or `openskydive.other` for known unrelated work. Use the same declared NVTX domain. Begin before submission and end after submission. The device kernel may continue after the host range ends. Untagged launches and launch threads are unknown, not inferable from kernel names or nearest wall-clock markers.
3. For a verified homogeneous executable graph, use `openskydive.reader.graph`, `openskydive.qwen.graph`, or `openskydive.other.graph` solely around **graph replay API submission**. Independently confirm that the whole executable is single-role, including updates, auxiliary children and replay variants. Each child must have a positive graph node ID and a true correlation to a graph launch API fully contained in that role range. If the exporter only links the child to its creation API, if the graph mixes roles, or if correlation is missing, leave it unknown. General graph lineage/clone/update reconstruction is not implemented.
4. Export the closed report as checkpointed SQLite. Review profiler diagnostics, timing calibration, collection truncation, worker errors, call cap, and record loss independently. Missing diagnostics or a missing dropped-record count cannot establish lossless coverage. Keep the raw export locally; this tool only prints aggregate durations/counts and hashes, not raw names, traces, or device identity.

Use the exact `globalPid` from the kernel table, not Windows PID. The importer removes only the 24 thread bits from `globalTid`, preserving the hardware and VM identity. CUDA `deviceId` is process-relative, not board index. Use actual CUDA device mapping and UUID externally if identifying the physical device across captures. This tool does not align multiple reports/processes/clocks.

## Optional capture-only role helper (no runtime default change)

`openskydive.duplex.nvtx_roles.RoleMarkers` is an explicit push/pop adapter, not a capture launcher. Its default has no backend; production runtime does not import or call it. The capture owner can construct a single shared helper after deliberately selecting the real NVTX backend:

```python
from openskydive.duplex.nvtx_roles import RoleMarkers

marks = RoleMarkers(torch.cuda.nvtx.range_push, torch.cuda.nvtx.range_pop)
# Outside any graph capture, after both worker warmups and device drain:
with marks.measure():
    ...  # coordinator's one bounded window; join/drain workers before exit
```

The adapter uses exact labels consumed by the importer. It emits nothing outside its measurement window; different worker threads may have simultaneous role ranges. On each thread, role ranges must be separate, not nested, even when the labels are related. It detects repeated windows, invalid nested markers, wrong-thread closing, an unmarked host role still active when a window opens, and a coordinator closing while a role is still open. When NVTX returns native stack depths, mismatches and negative depths are also rejected. Backend failures are not silently swallowed. `balanced_window` checks only Python-side marker lifecycle, not workload success, loss accounting, GPU completion, or a homogeneous graph attestation.

For the `fec25de` public implementation, install the following capture-only calls **on the actual executing threads**; these are insertion points, not normal-runtime changes:

- Reader: wrap the synchronous call to `Vision.see` (for the paired run, the actual worker-side `RecordedVision.see` invocation). This covers the GPU input `.to`, Reader, `read_grid`, and output `.cpu` work in `relay/model.py`. A marker on the async `Instrumented.encode` caller alone cannot attribute the worker's CUDA launch.
- Native Qwen: wrap the synchronous native `generate_stream_json` path in an ordinary `marks.role("qwen")`. For the speed experiment, this is only the eager branch of `Decoders.generate_stream_json` in `fastdecode/live.py`. Do not wrap its graph branch in a broad ordinary role.
- Graph Qwen: in `GraphDecoder.generate_stream_json`, wrap `self.stage(tokens)` in an ordinary role (the stage includes graph-external prompt/padding/offset fills and copies). In `Forward.forward` select the label by the actual execution route; wrap only replay itself with a graph label:

  ```python
  if captured:
      with marks.role("qwen", graph=True):
          self.graph.replay()
      return self.result
  with marks.role("qwen"):
      return self.fn()
  ```

  The `Forward.capture` method directly executes `self.fn` during graph construction; do not mark that as replay. After each graph/eager forward, wrap `int(token[0, 0])` in an ordinary role if tracing external tensor operations/copies. The fixed-header route overrides `stage` and dispatches concrete `Forward` through `Routes`; the same selected boundaries cover it without an extra enclosing role. Cache restore inside the replay graph stays associated with its separately verified graph role.

The example intentionally introduces no CUDA synchronization, profiler launch, GPU work or default runtime changes. It must be integrated only into the independent capture harness; the real GPU trace owner still controls collection, drain, and diagnostics. The helper's tests use injected CPU callables and a fake per-thread marker stack, not NVTX or CUDA. A graph marker is **not itself a proof** that all child kernels are Qwen.


## Operator manifest

Replace the illustrative digest/serialized PID/device ordinal/domain with observed values, pinning both database and manifest hashes independently. Status flags are true/false/null, with null meaning unverified. Use `nsys_sqlite_export` only for an actual retained export, or `synthetic_fixture` for a constructed database.

```json
{
  "format": "openskydive.nsys-overlap.v1",
  "db_sha256": "<independently verified SHA-256 of closed SQLite export>",
  "evidence_kind": "nsys_sqlite_export",
  "run": "short01",
  "mode": "graph_stream",
  "capture": {
    "clock": "nsys-export-ns",
    "global_pid": 5217714176,
    "device_id": 0,
    "nvtx_domain_id": 0,
    "complete": null,
    "concurrent_kernel_activity": null,
    "graph_node_level": null,
    "warmup_drained": null,
    "call_cap_hit": null,
    "diagnostics_reviewed": null,
    "time_alignment_verified": null,
    "lost_records": null,
    "homogeneous_graph_launch_roles_verified": null
  }
}
```

The manifest must include explicit non-empty run/mode identifiers (ASCII letters, digits, underscore, hyphen, dot; no paths or control text). Bounds come from the export's unique measurement marker in the selected process/domain, not relative perf-counter timestamps from the existing paired logs. The serialized PID must have the low 24 bits zero. `complete:true` means the operator independently established that collection covered the entire measurement window and included the relevant kernel, API and marker records. `concurrent_kernel_activity:true` is not inferred from a kernel table name: serial CUPTI collection may change the measured scheduling. Set `lost_records:0` only when loss accounting is verified; otherwise null. Homogeneous graph verification applies only to explicitly tagged replay launches. These are attestations, not self-certification.

CPU reproduction:

```text
python -m openskydive.duplex.nsys_overlap <existing-trace.sqlite> <manifest.json> --manifest-sha256 <pinned-manifest-digest>
python -m pytest -q tests/test_duplex_nsys_overlap.py tests/test_duplex_device_overlap_audit.py
```

The command snapshots a maximum of 256 MiB of the existing SQLite database, checks the pinned digest on the same bytes it decodes, disallows write/journal sidecars at input, and queries only named tables, not exported views. File/schema errors expose controlled categories rather than local pathnames or invalid raw input. Nsight need not be on PATH for this offline analysis.

## Evidence and limitations

The importer reads the execution interval from `CUPTI_ACTIVITY_KIND_KERNEL` and attributes it using a unique successful CUDA API launch linked by correlation ID and exact closed same-thread NVTX ranges (classic event type 59). Registered strings use `StringIds`. Conflicting or partial role ranges prevent positive attribution. An attributed kernel's successful launch API and matching role marker must both lie within the unique half-open measurement window; a pre-window launch whose execution spills into the window contradicts the warmup-drained scope and is unknown, not a replay inferred from a warmup marker. Crossing role markers also invalidate the complete result. A fully recorded kernel with an in-window launch and a known tail beyond the right edge may be clipped to the bound. The selected serialized process and process-local GPU ordinal are checked before grouping by context/stream. Graph node IDs are required by the supported schema; optional graph/grid IDs are checked when provided. Unsupported schemas and duplicate or contradictory execution identities are rejected. Absent roles, unknown scope, missing timestamps, unassigned graph children, graph-level envelopes, loss, uncertain coverage and warmup/time alignment produce unknown complete overlap. A graph envelope can include idle gaps and is never counted as a kernel.

The generic census receives unique local measurement IDs only after validating the actual profiler correlations. Children sharing one launch remain separate observed execution records; union each role's half-open intervals clipped to the window before intersection. `observed_attributed_intersection_ns` is partial; `kernel_intersection_ns` is null if a complete conclusion cannot be established. If either role lacks positive observed intervals, even the partial intersection is null. Host NVTX marker intersection is labelled separately: it is marker coverage, not model-call duration, device utilization, queueing time, or kernel execution overlap. Copies, event brackets, graph envelopes and GPU metric samples are not kernel records.

Synthetic cases include 35 ns host-marker overlap with either 20 ns or 0 ns actual attributed kernel intersection. Two overlapping graph children with the same verified launch are unioned (35 ns rather than 60 ns) before taking overlap. Dropping role verification or substituting graph-level envelopes makes the complete result unknown. Tests also check high-bit process identity, ordinals, malformed ranges, API correlation collisions, failed launches, clock/record-loss uncertainty and hash bindings. These cases prove only the behavior of the offline importer, not GPU behavior.

## Primary references and local schema check

The installed Nsight Systems 2026.5.2 bundled Analysis Guide and report SQL were checked read-only. Its documented CUDA launch/kernel join uses the full process mask; kernel fields include graphNodeId/graphId and execution timestamps, API fields include returnValue, and NVTX fields include eventType, text/textId. The local CUDA 13.5 CUPTI callback headers confirmed versioned and per-thread-default-stream launch spellings. No profiler process or GPU workload was started.

- [NVIDIA Nsight Systems Post-Collection Analysis Guide](https://docs.nvidia.com/nsight-systems/AnalysisGuide/) (SQLite field definitions, process IDs, CUDA/API/NVTX relationships)
- [NVIDIA CUPTI Activity API usage](https://docs.nvidia.com/cupti/main/main.html) (serial vs concurrent kernel activity, graph node vs graph-level collection)
