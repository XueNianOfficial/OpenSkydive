"""Decide when to act on an object match using only the observed prefix."""

import numpy as np


def _validate(values):
    if not ((values >= 0) & (values <= 1)).all():
        raise ValueError("expected finite values in [0,1]")


def select(probabilities, rule, images=None):
    """Return the first qualifying (frame, slot) per episode or (-1, -1).

    Probabilities are float32 [episodes, frames, slots] in arrival order.
    The identity rule also takes aligned float32 8x8 grayscale icons. Slots
    are screen positions and may refer to different objects in each frame.
    Both confirmation rules return the *second* observation of a pair.
    """
    if rule not in ("first", "margin", "confirm", "identity"):
        raise ValueError("unknown retrieval rule")
    if not isinstance(probabilities, np.ndarray) or (
        probabilities.ndim != 3 or probabilities.dtype != np.float32
    ):
        raise ValueError("expected float32 [episodes, frames, slots]")
    batch, length, count = probabilities.shape
    if rule == "identity" and (
        not isinstance(images, np.ndarray)
        or images.shape != (*probabilities.shape, 8, 8)
        or images.dtype != np.float32
    ):
        raise ValueError("expected aligned float32 images with 8x8 icons")
    result = np.full((batch, 2), -1, dtype=np.int64)
    if not count:
        return result
    previous = np.full(batch, -1, dtype=np.int64)
    if rule == "identity":
        prior_icons = np.zeros((batch, 8, 8), dtype=bool)

    for frame in range(length):
        # Do not even validate the suffix of a completed episode.
        active = np.flatnonzero(result[:, 0] < 0)
        if not len(active):
            break
        scores = probabilities[active, frame]
        _validate(scores)
        slot = scores.argmax(axis=1)
        best = scores[np.arange(len(active)), slot]
        eligible = best >= 0.5
        if rule != "first" and count > 1:
            second = np.partition(scores, -2, axis=1)[:, -2]
            # Form the inclusive threshold in the scores' native precision.
            eligible &= best >= second + np.float32(0.2)

        if rule == "confirm":
            fire = eligible & (previous[active] == slot)
        elif rule == "identity":
            icons = images[active, frame, slot]
            _validate(icons)
            bits = icons >= 0.5
            changes = np.count_nonzero(bits != prior_icons[active], axis=(1, 2))
            fire = eligible & (previous[active] >= 0) & (changes <= 8)
            prior_icons[active] = bits
        else:
            fire = eligible
        previous[active] = np.where(eligible, slot, -1)
        result[active[fire], 0] = frame
        result[active[fire], 1] = slot[fire]
    return result
