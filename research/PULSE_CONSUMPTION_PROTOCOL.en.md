# Transient frames: preregistering publication through live localization

[简体中文](PULSE_CONSUMPTION_PROTOCOL.md) · English · [Passive baseline](PULSE_PUBLICATION.en.md) · [External exchange requirements](DUPLEX_PULSE_EXCHANGE.md)

Frozen after `44201291cbc89530898bf2aae4c3c9dc24382f56`, before writing the new adapter or collecting requests. `pulse03` had no consumer during stimulation. `pulse04` asks whether prioritizing the target while Qwen decodes increases the number of windows with **a real downstream read and correct localization before the next change**. Secondary comparisons estimate how adding an observer, then retrieval and localization, affects publication. The synthetic scenes are known and reused.

## Scope and order

Keep the local BF16 Qwen3.5-4B, CUDA Reader, first goal, `wall` timer, background change, two visual modes and publication v2 from `pulse03`. Freeze `paired/{pulse,bridge,record,publication_audit}.py`, `duplex/streams.py` and `relay/model.py` byte for byte at the revision above. Reuse the renderer, `COMMAND`, `hold`, `measure`, models, events and capture source. Use the owned headless Edge page only. No inputs, native client, real desktop or additional capture sources. One thread each for Torch, OMP and MKL. Coordinate use of one GPU, requiring utilization ≤15% and at least 20480 MiB free for 30 consecutive seconds before loading. Once resident, check for at least 12288 MiB free and temperature <85°C before every request. Record hardware, clock readings, sources, weights and process receipts; verify device UUID and process identity privately.

One new process including startup evidence. Warm up once per role in P, O, C order, layout 7650, 40 ms paced; retain and exclude these from scoring. Follow the rows below, AB then BA. Each letter denotes one pair, paced then priority for AB and the reverse for BA. Eight alternating windows per new request, 72 formal decodes, 576 windows, 48 pairs per role and nominal duration. No extra re-encoding. The frozen order is a compact UTF-8 JSON array of `[seed,ms,0 or 1,role,mode]`, AB=0, BA=1, modes `paced` / `priority`, SHA-256 `876fbf123b1500f2fdfbd62d468424a7d7e534efd1d55afc12489048392c2c01`.

| Layout | ms | AB | BA |
|---:|---:|---|---|
| 7650 | 40 | POC | COP |
| 7650 | 75 | PCO | CPO |
| 7654 | 40 | OCP | PCO |
| 7654 | 75 | OPC | POC |
| 7658 | 40 | CPO | OPC |
| 7658 | 75 | COP | OCP |

## Three roles

One initial `eyes.get(0)` per request. Start tracking new publications after setting demand from Qwen's actual first goal A. Do not replay the value already available at activation. All roles record publication counts at activation and stop, measurement cutoff, the first synchronous wake after closing, drain completion and final generation. Do not yield between stop and context exit or process pending notifications past cutoff. Retain in-flight shutdown discards. Downstream code receives no window times or states, layout, centers or templates.

* **P**: passive path with lifetime records and no subscriber.
* **O**: after recording an actual publication, notify an independent event-loop task. Record only the latest identity, source, generation and observation time. No model retrieval or localization.
* **C**: same notification and wake as O. Then call the real `DuplexEyes.get(after=0, seq=cursor, require_fresh=True)` using the last delivered frame sequence as cursor, and apply the existing `locate` to the returned `view` with the actual language goal. Record read start and end, returned identity, original encoding source, score, action kind and coordinates or lookup failure, and decision end. Localization proposals only, without authorization, dispatch or action verification.

O and C sample the latest value at wake. Account for coalesced publications and the pending tail at stop. C reads only when a newer value with a valid source is available, bypassing the experiment wrapper that would call `request_fresh` when a cached source does not exceed the cursor. The cursor limits delivered frames. Cached results retain their original encoding time. All roles forbid refresh requests, generation changes or modifications to visual scheduling. A read cannot cross another publication or shutdown. Keep faults, conflicting sources, missing evidence, boundary violations and partial batches separate with originals and exit status. Never rerun based on score, exposure gaps or load.

## Fixed scoring

1. Use `[ack, until)` on one host clock, from host acknowledgment after page decode to the instant before the next change request or the eighth cutoff. Keep the original strict completion and publication definitions. Independently check both 56×56 pixel sites: both must support the same state with mean absolute error per channel ≤8 and a lead ≥10. Record unknowns separately and exclude them from new strict hits. Diagnostic `visible` allows capture start before `ack` but still requires capture end in the window.
2. Score `strict_consumed` only in C. The original non-cache source must start and return in the window. Both source and delivered pixels must match the state. The original Reader must score Search ≥0.5 with cell center within 16 pixels on both axes. Both source and delivery must be valid publications, outside closing and at generation 0. The downstream task must actually get that latest prediction. Count a hit only upon completion of `locate` returning `open` at the correct coordinates. Publication, observation, read completion and decision completion each require `t + 0.000001 ms < until`. Count the first eligible event per window. Report O observation, C read completion and C localization completion separately. All three are inapplicable in P.
3. The primary contrast is paced versus priority strict consumption in C for 48 pairs each at 40 and 75 ms. Report first eligible latency P50/P95 from `ack`, counts strictly below 30 ms over all windows, actual exposure, full decode coverage and differences by layout and AB/BA. Separately count all C localizations completed in a window that disagree with its target, including crossings and old sources. These proposals have no input authority. Separate misses at capture, encoding, prediction, publication, observation, retrieval and localization.
4. Match layout, nominal duration, AB/BA and window index. Compare paced and priority publications within each role. Compare O−P, C−O and C−P strict publications within each mode. Report contingency tables, encoding calls and latency. Pair differences only when both events occurred. Repeat on original pairs with absolute actual exposure difference ≤1.5 ms at recorded precision. Never rematch or discard misses. Windows share decodes and layouts; statistics are descriptive.
5. If C priority increases 40 ms strict consumption, gains on at least 2/3 layouts and produces no more discordant proposals in the windows, prioritize it for a separate bounded re-encoding experiment. Otherwise keep both controls. Leave defaults unchanged and preregister actual re-encoding separately. Retain raw outputs, complete timing, replay and redacted public archives. External clock, completeness and annotation attestation are still unavailable for anonymous exchange; no certification claim follows.
