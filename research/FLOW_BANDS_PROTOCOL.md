# Flow · Can a fast visual check safely reuse parts of earlier recognition?

Cloud CPU protocol, base `4d881a084ef0ed4e32d9c63e902e798f4c32c89d`.
The [previous study](FLOW_STATUS.en.md) found that a fresh status-aware
read alone was more timely than requiring an older slow anchor. Here the
question is narrower. Can identical parts of a newly delivered RGB source
reuse prior recognition, while preserving **all** detections made by the
fresh reader? This is local preregistration before measuring any timing.
No new claims about model inference, hardware dispatch or completion.

## Images and clocks

- Pair the 32 historical layouts with 32 fresh layouts. New layout i uses
  Random(172000000+i), four draws without replacement from the Cartesian
  product of x=(150,180,210), y=(25,69,116), x outer, jitter x then y by
  uniform integers in [−4,4] on each point before sampling. Reject repeated
  full configurations from either earlier study. Use source_scene.clock
  with index 52000+i. For each of the two returns draw duration from
  (12,20,32,40,56) then time to move in [8,36], with Random(831000+i).
- Inherit all nine scenes, the 240×144 uint8 RGB raster, nested tasks,
  undirected return commands and scoring from source_status. The masked
  stripe is RGB (100,100,100). Hold out the visually identical hidden
  disablement (twin) from the eight visible conditions. Each split and
  transport has 512 visible and 64 twin windows per image condition.
- Cross ordinary delivery with zero losses and combined replay + delay
  with one loss at each return (source_status_scene.schedule). Fast reads
  only, including their fixed simulated marker overhead. No slow callback
  goes to any method. Count all fast deliveries. Before reading pixels,
  discard any source no newer than the last seen, then discard any older
  than 32 ms by capture start. Record these reasons separately. An expired
  source still advances the high water mark. No duplicate feeds the cache.
- At every capture use one of three backgrounds. Quiet leaves RGB alone.
  Ticker sets rows 2:6 and columns 2:8 to RGB (source mod 251, 92, 108).
  Wide sets the same block on every 24-row band. Neither intersects
  a tile or creates an A–D glyph. Source is the original zero-based ID.
  No putative dirty region, command, clock or label is given to a reader.
  No external image files or connected displays.

## Four reader arms

1. Dense evaluates source_scene.read(rgb, "fast") and the existing
   same-source 22-pixel status check each call. Frame reuses those hits
   only on exact full-image byte equality to the previous accepted image.
2. Halo groups proposed tile top-lefts by six consecutive horizontal
   bands, 24 rows each. Compare exact full-width RGB bytes including
   one row above and 18 rows below the assigned band, clipped. Recompute
   hits only for changed bands on the current image. Full scan on first
   source and on all six bands changing. No hash-based admission.
3. Core refreshes using the same support, but invalidates only when the
   24 interior rows change. This deliberately incomplete dependency check
   is a negative control. All caches are cold at each trajectory start,
   update on each accepted image, and can span interruptions.
4. Feed hits with **the current validated source and capture start** into
   independent copies of the fresh memory. Same pixels still come from
   distinct deliveries. Cache reuse is not evidence of independent
   semantic agreement. Keep full hit order, including duplicates, and
   record band refresh masks. Stream proposals include timestamp, binding,
   coordinates and supporting source. Report first right/wrong/none and
   virtual dispatch right/wrong/cancel/timely (<30 ms from return).
   Lock the first proposal. The queue is still 8 simulated ms. A command
   at the dispatch tick wins. There is no actual input.

## Prespecified correctness and timing

- Dense, frame and halo must match exactly on every hit sequence, emitted
  proposal and window score in all 64 × 9 × 2 × 3 trajectories. Check
  the two synthetic background perturbations preserve dense decisions.
  Tabulate every core disagreement, including non-target changes.
  Keep failures. Separate split, disturbance and transport. No tuning.
- Use indices 0–7 of each split for actual single-thread Python CPU timing.
  Include all eight visible conditions and both transports, exclude twins.
  Prepare images, packet selection and command schedules outside clocks.
  Warm each arm once on the ordinary ticker steady trajectory of index 31
  historical. Use a new reader and policy per timed trajectory and arm.
  Interleave four balanced orders on each trajectory with A dense,
  B frame, C halo, D core. Orders are ABDC, BCAD, CDBA and DACB.
  Iterate index, split old then new, scene in source_status_scene order,
  transport ordinary then impaired, background quiet then ticker then wide.
  Keep cold first calls and all outliers. No competing research loads
  during timing, single-thread math libraries. Use perf_counter_ns and
  log the integer deltas for the reader call and the subsequent command,
  frame and memory update separately. Sequential CPU replay excludes
  preparation, capture, event scheduling, network, dispatch and verification.
- Summarize each accepted source by its median of four measurements.
  Report across those medians the median and linear-interpolated 95th
  percentile for the reader and total step. For each paired trajectory,
  take the median over its accepted sources of candidate minus reference
  total time, then the median across trajectories. Main comparison uses
  ticker. Require halo to reduce the latter statistic strictly versus
  both frame and dense, and have no worse total P95 than either, in each
  layout stratum and transport, alongside zero semantic differences.
  Report both quiet and wide even if slower. No threshold based on
  wall-clock time is used to score the simulated decisions.
- Treat repeated clocks, trajectories, methods, controls and timing
  repetitions as paired. Verification regenerates exact semantic records
  and independently recalculates the timing summary from recorded samples.
  No reproducibility of the wall-clock measurements themselves is assumed.
  No change to defaults or authority to act follows from the outcome.
