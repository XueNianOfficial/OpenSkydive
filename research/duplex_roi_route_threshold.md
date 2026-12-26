# Route-consistent priority ROI scheduling (CPU fixture)

Base: 46d7d8e on the public Relay research integration ccc925a. Public
Relay `View.locate` uses 0.50 and Duplex `ViewPrediction.locate` uses 0.45.
This comparison deliberately does not claim the unprovided B-group bridge
was tested. The fixture adapts only the semantic vocabulary from the real
Relay View into the existing real DuplexEyes producer; the action route is
still the public Relay locator. The reference runs the native real Duplex
ViewPrediction through the same producer and action route normalization.

With target score 0.47 or 0.49 and page score 0.90, the Relay locator
selects page_flip. A tiny page-only RGB change (page score 0.90 to 0.91)
passes below the global delta threshold. The old priority path hard-coded
0.45, selected the direct target ROI, and published the second screenshot
with an old source_seq=1 prediction. Both cases fail before this patch.

The candidate follows the prior visual prediction's actual route and
coordinates if a locator is available. It still rejects nonfinite scores
or invalid points and leaves action thresholds and dispatch untouched.
The direct route (native Duplex target 0.47 and Relay target 0.50) keeps
the cache on page-only changes. Adapters without a route discriminator may
check both qualified ROIs; any extra encodes remain within existing opt-in
priority pacing bounds. No route/invalid points rely on global gate and
watchdog. All defaults still leave priority disabled.

The fixture uses a minimal CPU adapter, fake Reader (scores generated from
a pixel), synthetic arrays, real public locator methods and the real
async producer. It does not test B's unpublished bridge, a trained model,
CUDA contention/latency, or the desktop. Added latency/encoder load for any
legacy dual-ROI fallback is not measured here. This is a scheduling-only
repair, not a guarantee of detector accuracy or a modification of any
motor dispatch guard.

Reproduce: `python -m pytest -q tests/test_duplex_roi_route_threshold.py
tests/test_duplex_stream_priority.py tests/test_duplex_vision_scheduling.py
tests/test_relay_shutdown.py tests/test_relay_upstream_liveness.py
tests/test_relay.py tests/test_studio.py` (on one line).