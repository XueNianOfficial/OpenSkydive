"""Anonymous V-Mem questions and evaluator-side grayscale matching. No file reads."""
from __future__ import annotations

import cv2
import numpy as np

from .memory_video import BINS, HEIGHT, WIDTH, RADIUS

P = 32
GOOD = (P*6)**2
ABSENT = (P*14)**2
DELTA = 4
ORIGINS = tuple((i*WIDTH, j*HEIGHT) for j in range(2) for i in range(4))
AGES = ("early", "middle", "late")
METRICS = ("questions", "source_kept", "coverage", "hit", "without_coverage", "without_hit",
           "searched", "without_searched")


def draw_questions(history, rng):
    for age, (lo, hi) in zip(AGES, ((0, 8), (8, 16), (16, 23))):
        for t in rng.choice(np.arange(lo, hi), 2, replace=False):
            block = int(rng.integers(BINS))
            x0, y0 = ORIGINS[block]
            question = None
            for _ in range(8):
                x = x0+int(rng.integers(WIDTH-P+1))
                y = y0+int(rng.integers(HEIGHT-P+1))
                image = history[t, y:y+P, x:x+P]
                if image.std() >= 12 and np.ptp(np.percentile(image, [5, 95])) >= 32:
                    question = int(t), block, x, y, image.copy()
                    break
            yield age, question


def distorted(image):
    blurred = cv2.resize(image, (28, 28), interpolation=cv2.INTER_AREA)
    restored = cv2.resize(blurred, (P, P), interpolation=cv2.INTER_LINEAR)
    return np.rint(.94*restored+7).astype(np.uint8)


def exists(squared, image, target, cutoff, x0=0, y0=0):
    low = float(squared.min())
    if low < cutoff-128:
        return True
    if low > cutoff+128:
        return False
    for y, x in zip(*np.nonzero(squared <= cutoff+128)):
        crop = image[y0+y:y0+y+P, x0+x:x0+x+P]
        if cv2.norm(crop, target, cv2.NORM_L2SQR) <= cutoff:
            return True
    return False


def adjudicate(history, source):
    """Stratification uses all visible images, outside the policy and outside retrieval."""
    t, block, x, y, needle = source
    bx, by = ORIGINS[block]
    l, r = max(bx, x-DELTA), min(x+DELTA, bx+WIDTH-P)+1
    u, d = max(by, y-DELTA), min(y+DELTA, by+HEIGHT-P)+1
    allowed = np.zeros((RADIUS, BINS), bool)
    ambiguous = False
    for i, frame in enumerate(history):
        error = cv2.matchTemplate(frame, needle, cv2.TM_SQDIFF)
        if i == RADIUS-1:
            if exists(error, frame, needle, GOOD):
                latest = "visible"
            elif exists(error, frame, needle, ABSENT-1):
                latest = "uncertain"
            else:
                latest = "absent"
        allowed[i, block] = exists(error[u:d, l:r], frame, needle, GOOD, l, u)
        if not ambiguous:
            error[max(0, y-DELTA):y+DELTA+1, max(0, x-DELTA):x+DELTA+1] = np.inf
            ambiguous = exists(error, frame, needle, GOOD)
    assert allowed[t, block]
    return latest, "ambiguous" if ambiguous else "unique", allowed


def independent_scores(history, needle):
    values = np.empty((RADIUS, BINS), np.float32)
    locations = np.empty((RADIUS, BINS, 2), np.int16)
    for t, frame in enumerate(history):
        for k, (left, top) in enumerate(ORIGINS):
            block = frame[top:top+HEIGHT, left:left+WIDTH]
            ncc = cv2.matchTemplate(block, needle, cv2.TM_CCOEFF_NORMED)
            _, score, _, point = cv2.minMaxLoc(ncc)
            values[t, k] = score
            locations[t, k] = point[0]+left, point[1]+top
    assert np.isfinite(values).all()
    return values, locations


def best(mask, scores, locations):
    candidate = np.where(mask, scores, -np.inf)[::-1]
    k = int(candidate.argmax())
    i, j = RADIUS-1-k//BINS, k % BINS
    if not mask[i, j]:
        raise ValueError("No evidence in selection")
    x, y = locations[i, j]
    return i, j, int(x), int(y)


def success(history, source, pos):
    i, _, x, y = pos
    _, _, x0, y0, needle = source
    if abs(x-x0) > DELTA or abs(y-y0) > DELTA:
        return False
    return cv2.norm(history[i, y:y+P, x:x+P], needle, cv2.NORM_L2SQR) <= GOOD


def measure(history, question, eligible, mask, scores):
    t, cell, _, _, _ = question
    without = mask.copy()
    without[t] = False
    hit = success(history, question, best(mask, *scores))
    alternative = success(history, question, best(without, *scores))
    covered = np.any(eligible & mask)
    other = np.any(eligible & without)
    assert mask[t, cell] <= covered and hit <= covered and alternative <= other <= covered
    return np.array((1, mask[t, cell], covered, hit, other, alternative,
                     mask.sum(), without.sum()), np.int64)
