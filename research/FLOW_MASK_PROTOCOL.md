# Flow · Visual evidence between changes in shape

Local follow-up to [the band study](FLOW_BANDS.en.md), based on
`8b8548b2fcd47c9bb6329b636c1e14ad3a4ccf93`. Previously halo reuse
helped a small changing region but checking and rereading every band cost
more than dense recognition when all bands changed. This pre-measurement
protocol asks whether preserving the detector's full set of candidates
can avoid that case when RGB changes do not change apparent shape.
The detector is known. No claim about an arbitrary learned encoder.

## Design, frozen before measurement

1. Reuse the 32 historical positions. Generate disjoint fresh layouts from
   Random(190000000+i) on the x-outer grid x=(151,181,211), y=(27,70,115),
   jitter each point independently by two randint(−4,4) calls then sample
   four without replacement. Check disjoint full layouts with all three
   earlier source studies. Use source_scene.clock(77000+i) and two pairs
   of effect durations (choice of 12,20,32,40,56) then move times
   (randint(8,36)) from Random(921000+i). Reuse the paired clocks across
   old/new. Keep all nine scenes, two returns per interrupted stream,
   grey 100, previous SHA-pinned historical Reader bank and eight visible
   plus one separate twin control. The memory sees only released commands
   and fast observations. No ACK, intervention, time plan or score.
2. Inherit ordinary and impaired delivery, high water mark, 32 ms admission,
   fresh policy, first proposal and 8 ms virtual queue from the band study.
   Count strict <30 ms correct virtual dispatch from the return. Record
   correct, wrong and absent first choices, cancellations and binding.
   Inputs are full 240×144 uint8 RGB. A repeated delivery is not a
   new observation. Never use target or command labels to read an image.
3. Cross four non-task disturbances. Quiet is unchanged. Wash changes
   every pixel of the original background RGB (53,69,89) to
   (32+(37s mod 165), 70+(11s mod 40), 100+(s mod 80)), s the source ID.
   All red values stay below the detector threshold. Edge adds to wash
   six isolated pixels at x=2, y=2+24b, b=0..5, alternating red 220/221
   by source parity, green 95, blue 112. They can change the mask without
   completing a tile. Mixed uses a repeating 28-source cycle of four
   seven-source runs, quiet, wash, edge and a blue-only change to every
   pixel of the quiet frame by XOR with 1+(s mod 254). The latter changes
   raw marker bytes but does not affect the reader. Use original s before
   losses. Check all four disturbances preserve dense observations.
4. Compare dense as before, halo as before, and four modes that first
   compare immutable full RGB bytes with the last accepted source.
   Bytes runs the reference when different. Shape caches **unfiltered**
   candidate hits on exact equality of the full R>220 binary array and
   reevaluates all candidates' 22-pixel status tests when bytes differ.
   Stripe additionally reuses the previous status result when all raw
   RGB marker patches compare equal. Both do full recognition on cold
   start or changed binary mask. Approved is an unsafe control that only
   retains currently enabled hits after a full scan or recheck, losing the
   ability to notice a re-enabled or newly ambiguous hit. Cold per
   trajectory. No input labels or hashes used in cache admission.
5. Primary correctness requires ordered hits, complete proposals and
   lock/dispatch scores identical to dense for bytes, halo, shape and
   stripe across all 64 layouts × 9 scenes × 2 transports × 4 backgrounds.
   Separately count enabled-only failures and record first examples.
   Preserve negative findings. Compare all sources at their original
   simulated times, irrespective of observed CPU times.
6. Use actual CPU clocks on eight disjoint **timing indices** 8..15 of
   each split, eight visible scenes in original order, ordinary then
   impaired, quiet/wash/edge/mixed, in that nested order (index outer,
   split old then new). Balance A bytes, B halo, C shape, D stripe in
   ABCD alphabet positions ordered ABDC, BCAD, CDBA, DACB. Warm each
   once on old/31/steady/ordinary/wash. One thread, no other scheduled
   cloud experiments during collection. Keep cold first calls and all
   outliers. Per-source integer perf_counter_ns deltas separately measure
   read and subsequent command/frame/memory update as before, summing
   before taking medians. All timed results must match untimed input,
   hits, decisions and reevaluation paths.
7. Use medians of four measurements per accepted source. Report pooled
   P50 and linearly interpolated P95. For the main paired comparison,
   stripe minus each of bytes and halo, take the median source difference
   within each trajectory, then median across 64 trajectories per group.
   Require each paired difference strictly below zero and no worse total
   P95 than either reference for all four wash groups, and complete
   correctness as above. Quiet, edge and mixed remain visible. Compare
   shape as an additional ablation. Shared inputs and repeats are paired.
   No acquisition timing, model inference, browser action, actual queue,
   completion, GPU use or change to defaults.
