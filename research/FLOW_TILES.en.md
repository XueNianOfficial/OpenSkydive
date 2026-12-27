# Flow · Reusing tile detections across frames

[简体中文](FLOW_TILES.md) | English · [Implementation](../openskydive/flow/tile_reader.py) · [Tests](../tests/test_flow_tile_reader.py)

A disabled icon can become usable without changing its outline. Caching only the last enabled hits misses this transition. Two readers from the [cloud study](https://github.com/XueNianOfficial/OpenSkydive/blob/5bba254408b33879c3f7c98caa59f66366604afa/research/FLOW_MASK.en.md) are available for the 240 × 144 synthetic RGB detector with four glyphs A–D. Neither reader dispatches actions or changes Relay defaults.

| Reader | Reuse condition |
|---|---|
| `read_full` | Stateless full scan for comparison |
| `BandReader` | Each group of 24 starting rows depends on one extra preceding row and 18 following rows. Update groups with changed dependencies and preserve raster order. |
| `StripeReader` | Compare the exact red > 220 mask. Retain duplicate and disabled candidates and compare each ordered 22-pixel status strip before reusing enabled hits. |

Use one instance per stream and submit each current frame. Equivalent output preserves the reference detector's errors as well. Frame age, command validity, ambiguity and actual input remain the caller's responsibility.

```python
from openskydive.flow.tile_reader import StripeReader, read_full

reader = StripeReader()
for rgb in frames:  # H×W×3 uint8, one synthetic stream
    assert reader.read(rgb) == read_full(rgb)
```

## Verification

On main, run `python -m pytest -q tests/test_flow_tile_reader.py`. The suite covers single-pixel edits at each boundary, duplicates, re-enabling, reused buffers and interrupted reads. A failed update retains the preceding complete snapshot.

In a separate checkout of the [full offline study](https://github.com/XueNianOfficial/OpenSkydive/blob/5bba254408b33879c3f7c98caa59f66366604afa/openskydive/flow/tile_parity.py), run `python -B -m openskydive.flow.tile_parity`. It checks the RGB digests, delivery order, ordered hits, proposals and recorded reuse decisions for 3,456 band and 4,608 mask trajectories. Readers share the same input, so replays do not increase the independent sample count.

[Band reuse](https://github.com/XueNianOfficial/OpenSkydive/blob/5bba254408b33879c3f7c98caa59f66366604afa/research/FLOW_BANDS.en.md) helped localized changes. [Stripe reuse](https://github.com/XueNianOfficial/OpenSkydive/blob/5bba254408b33879c3f7c98caa59f66366604afa/research/FLOW_MASK.en.md) helped color changes that preserved shape. Frequent threshold crossings can erase the gain. The original measurements cover in-memory reading and memory decisions only. They exclude capture, live model inference, dispatch and completion. The port is checked for output parity.
