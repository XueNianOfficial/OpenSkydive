# Reader and Qwen on the same device timeline

[简体中文](OVERLAP.md) | English · [Preregistration](OVERLAP_PROTOCOL.en.md) · [Collector and replay](../openskydive/overlap/) · [Attribution](NSYS_OVERLAP.md) · [Decoding study](FASTDECODE.en.md)

**Both exports contain simultaneous Reader and language kernel execution. The full intersection is unknown.** The registered importer rejected the graph trace. A separate post hoc replay check found 4.379775 ms of overlap in the attributable records. Native decoding showed 0.224830 ms. Both reports warned of possible CUDA and NVTX event loss. The traced native window took 379.5755 ms longer than its control. These measurements do not support changing the scheduler or extrapolating overlap to unprofiled runs.

## Workload and controls

Following `9c61613`, each cell used a fresh process, two warmups and one measurement. RTX 5090, driver 621.47, Torch 2.12.1+cu132, Transformers 5.27.1, Nsight Systems 2026.5.2. Relay `Vision.see` received only pixels from 16 prerendered synthetic RGB frames, `sample(78301…78316)`. A second persistent thread ran frozen Qwen3.5-4B with BF16 SDPA and greedy decoding. The 165 input IDs included “打开搜索，然后进入邮件” (open Search, then Mail). Dual graphs used a private stream and a width-192 cache; native decoding used the default stream. Both workers and the coordinator started at one barrier. Timing stopped after both returned and the device drained. No desktop capture, page, dispatch or action verification was involved.

Times are in ms. Reader P50/P95 cover the 16 frames of one run. First ID runs from language entry through the check following retrieval of the first ID. The full window starts at barrier release. Host submission overlap uses only host brackets in module hooks.

| Process | Mode | Trace | Window | Reader P50/P95 | Reader span | First ID | Language | Host submission overlap |
|---|---|---|---:|---:|---:|---:|---:|---:|
| window01 | Graph | No | 57.7789 | 2.165/3.038 | 36.4149 | 25.0515 | 57.6566 | 1.706 |
| window05 | Graph | Yes | 60.3785 | 2.745/3.586 | 45.7859 | 25.4842 | 60.2603 | 4.361 |
| window06 | Native | Yes | 586.4259 | 3.722/5.435 | 62.3093 | 225.0338 | 586.3094 | 46.566 |
| window07 | Native | No | 206.8504 | 1.552/2.375 | 26.1621 | 78.4198 | 206.7212 | 17.848 |

| Process | Load and setup | Warmup windows 1/2 | Reader stream P50/P95 | Language stream events including EOS |
|---|---:|---:|---:|---:|
| window01 | 18776.9676 | 287.0585/57.6789 | 1.586/2.332 | 23.9355, 10.5234, 10.3206, 10.3623 |
| window05 | 19052.3163 | 327.9788/62.0217 | 1.991/2.812 | 24.1054, 11.2930, 11.2948, 10.9798 |
| window06 | 15398.6325 | 2927.8252/594.6606 | 2.785/4.349 | 223.8026, 120.7789, 119.2963, 120.1374 |
| window07 | 15743.6372 | 2314.5962/185.9979 | 0.994/1.899 | 77.8931, 38.4799, 40.1030, 48.7972 |

Traced minus control: +2.5996 ms (+4.50%) for the graph window and +379.5755 ms (+183.50%) for native. First ID increased by 0.4327 and 146.6140 ms respectively. Only graph first IDs beat 30 ms; 0/4 full replies did. Different launch paths, streams and a single measurement per cell prevent separation of tracing effects from host load and run order. Stream events include waiting and cannot locate simultaneous kernels.

All four measurements and ten warmups across five processes returned `搜索|邮件`, IDs `[98287, 91, 100853, 248046]`. The original tokenizer reproduced the mapping. All 224 sets of scores and cell indices were identical for corresponding frames. There were only 16 distinct images. A post hoc check of 13 launcher classes including page turn found 112/112 visible buttons with score ≥0.5 and cell center within 16 pixels on each axis. No absent class crossed threshold. Editor semantics were outside scope. All processes passed continuous idle admission; `window07` waited 186.49 seconds. No measurement triggered pressure checks. A short run may have only the preceding sample at the 200 ms board cadence.

## Failure, retry and scope

1. `window01` and `window02` used `48d0d52`. `window02` completed graph warmups in 336.3149/61.2008 ms, then failed entering measurement. The launcher raised `RuntimeError: window02: incomplete run; preserve local logs`, exit 1. Its export has one zero-length `openskydive.measure` and no kernel table. The measurement is missing. The original logs lack a complete inner traceback.
2. An independent CPU probe returned `-1` for two pushes and two pops with injection. SQLite contained two nested, closed type-59 ranges on one thread; CUDA remained uninitialized. Without injection the return was `-2`. Local probe SQLite SHA-256: `b31c1268b90ae233bd052ef224d49e72ebc8081b2aa96d53c7128ac96688d1a5`. In `983e0a9` the experiment backend alone treats consistent `-1` as unavailable depth. It retains native returns for comparison with the export per thread and rejects `-2` or mixed conventions. The shared `RoleMarkers` and control computation are unchanged. `window05/06/07` used the revised collector.
3. Only CUDA/NVTX from the target process tree was traced. `cudaProfilerApi` gated node-level capture. Each export matched the actual process, threads and CUDA device mapping. Local UUIDs confirmed the same physical GPU. Three threads handled coordination, vision and language. The 26/18 closed ranges matched actual push/pop sequences per thread. Attribution requires full serialized process identity, device, a unique successful API correlation, and a closed range containing that API on its issuing thread. Each intersection uses one export clock. No reports or host clocks were spliced together.
4. The original graph audit reported `duplicate scoped grid ID`. Each of 2,705 step-graph `gridId` values appeared three times under distinct `cudaGraphLaunch` calls. Strict rejection is preserved. The post hoc [`--replay-grids`](../openskydive/duplex/nsys_replay.py) option checks context, graph, node, stream, role, kernel name index and launch dimensions. Each launch must succeed independently, have the same node set, and finish execution before the next submission on the same thread. Duplicates within a launch, conflicts with direct calls, missing nodes and ambiguous graph roles fail. This option always limits the result to a partial measurement.

### Intervals within each export (ns)

| Process | NVTX window | Host role overlap | Reader kernels / union | Qwen kernels / union | Observed kernel overlap | Complete |
|---|---:|---:|---:|---:|---:|---|
| window05 | 60518963 | 44837701 | 704 / 5138614 | 12197 / 52089397 | 4379775* | `null` |
| window06 | 586565035 | 61936210 | 704 / 3416102 | 12620 / 47358727 | 224830 | `null` |

`*` Post hoc diagnostic. All 16 Reader calls in each trace had 44 kernels each. The four graph submissions had 4080, 2705, 2705 and 2705 distinct child executions. Their overlaps with Reader were 2265899, 1096760, 1017116 and 0 ns. Dropping the two staging kernels left the intersection unchanged. Staging alone yielded 0 ns. Native decoding had one language range. All 12901/13324 recorded kernels were assigned. Three computations agreed: intersecting the two role unions, sweeping endpoints independently under the same attribution, and a separate SQL join by invocation with pairwise sums after proving disjointness within each role. The 32 bars per series show only aggregate time fractions.

Even with all exported kernels assigned, each target reported `Not all CUDA events might have been collected.` and `Not all NVTX events might have been collected.`. Hardware tracing was enabled and some API calls could be skipped. Loss counts, call cap, concurrent activity coverage and time alignment could not be verified. The generic `conditions_missing` entry `call_cap_hit` conservatively maps an unknown cap. The reviewed field is `null`; no confirmed cap hit was found. Both verdicts remain `inconclusive`.

## Process and export checks for subsequent collections

These checks follow the frozen `overlap01` study. The revised launcher has yet to collect a new profile. Previously, an outer successful exit and `measure.json` could allow offline collection despite a missing SQLite export. Historical profiles lack an independent child exit receipt. Historical replay now admits only the four complete host records by their pinned content digests; the two profiles also require their original SQLite and `.nsys-rep` digests. No receipts were backfilled. `window02` remains a separate failure.

The new launcher requires one physical board, respects existing visibility limits and restricts the workload to the UUID of physical board 0. After idle admission and before loading models it checks the UUID of CUDA ordinal 0. Each trace must then identify that device and worker process. Worker and NVTX identities use native OS thread IDs. A separate Python parent waits for workload termination. After drain and cleanup the workload records a private session token, process ID and hashes of five host files. Collection requires two integer zero exits, no error record and an intact completion receipt. Traced runs also require the profiler file header, a closed SQLite export without sidecars, an integrity check, target kernels and matching closed markers. A lone `measure.json` cannot establish completion. Studies cannot mix historical and supervised processes.

Host exports check fields and frozen model, environment and source inventories, reject unknown fields and duplicate keys, and require local tokenizer verification of the text. Session tokens, process IDs, UUIDs and original profiler outputs stay local. `python -B -m pytest -q tests/test_overlap_completion.py` exercises failures using simulated processes and minimal SQLite fixtures. File checks cannot establish lossless capture. The general `graph_launches_with_attributed_children` count covers launches with attributable child kernels. API calls without recorded children cannot be recovered from this count.

After merging `944fa7d`, new runs pin the actual 102-file inventory (the previous 99 and three listwise modules). Historical traces and `pulse03` retain their respective collection inventories. Sealing a new trace requires nonempty raw NVTX returns and a complete three-thread stack check. At least one valid kernel must match the full serialized process ID from the measurement marker, match the device and have positive overlap with the measurement window. Matching only the low PID bits, touching an endpoint or observing only out-of-window kernels is insufficient. Before exporting a new four-process study, the collector privately compares the physical UUIDs bound to all four completion receipts. The historical controls lack this evidence and retain their original results.

### Independent graph API count

The historical `successful_replays` field counts launches with attributable child kernels. A [supplementary check](../openskydive/overlap/launches.py) runs the original importer first, then independently scans successful graph launch API rows in the target process and measurement window. Runtime and Driver rows are counted separately and can describe the same launch. A child needs the matching device and full process identity, positive window overlap, unique correlation and valid role. Separate counts cover missing correlation, ambiguous correlation, no valid in-scope child and unattributed children. An unmatched API row could reflect device scope, missing records or an API that produced no corresponding kernel. The original archive and default importer remain unchanged.

| Source | Successful API rows | Launches with attributed children | Unmatched rows | Observed intersection ns | Complete intersection |
|---|---:|---:|---:|---:|---|
| `window05` original | 4 | 4 | 0 | 4379775 | `null` |
| `window06` original | 0 | 0 | 0 | 224830 | `null` |
| `89985d7` synthetic omission | 3 | 2 | 1 | 17 | `null` |

The last row comes from [independent synthetic SQLite controls](https://github.com/XueNianOfficial/OpenSkydive/blob/89985d72de7b2f98602fbfc6025605a2d19fb787/research/NSYS_REPLAY_CONTROLS.md). Explicitly supplying both importers passed all 36 cases: 9 ordinary controls, 5 replay diagnostics, 21 identity or signature rejections and 1 whole-launch omission. Removing every child of the second launch reduced the observed intersection from 25 to 17 ns; the supplementary count retained all three APIs. Neither real export showed such an unmatched row. Simultaneous omission of an API and its children remains possible. Complete coverage is still unknown.

## Verification and replay

[Four raw host runs](overlap/overlap01.json.gz) · [Host summary](overlap/overlap01.json) · [Failed process and warmups](overlap/overlap01-incomplete.json.gz) · [Device aggregates](overlap/overlap01-device.json) · [Invocations and staging ablation](overlap/overlap01-invocations.json)

```console
python -B -m openskydive.overlap.study
python -B -m openskydive.overlap.replay overlap01
python -B -m openskydive.overlap.study --local --tokens
python -B -m openskydive.overlap.launches --local
```

The first two commands use the public files and project dependencies. The first checks pinned digests, host evidence, bins and invocation totals. The second rerenders the seeds, verifies each RGB hash and builds `artifacts/paired/overlap01/index.html`. The last two require the private originals. The third reimports both SQLite exports and checks the failed attempt, images, prompts and output IDs. The fourth counts graph launch API rows independently. Public aggregates cannot reconstruct individual kernel timelines. Raw reports, SQLite files, hardware identifiers, process logs and weights remain local.
