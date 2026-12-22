"""Small screenshot-only copy mechanism for the fixed Edge font and desktop theme."""

import numpy as np

from .vision import Panels, Unreadable

SKUS = ("TC-24", "OP-16", "DS-08", "PW-32")


def ink(img):
    mask = img[:, :, 0] < 155
    y, x = np.nonzero(mask)
    if not len(x):
        raise Unreadable("empty text")
    out = np.zeros((32, 80), np.float32)
    if np.ptp(y) >= 32 or np.ptp(x) >= 80:
        raise Unreadable("invalid text area")
    out[y - y.min(), x - x.min()] = 1.0
    return out


class Reader(Panels):
    def __init__(self):
        super().__init__()
        self.glyphs = {}
        for name in ("order", "sku", "qty", "rev", "avail", "station", "code"):
            for pos, (l, r) in enumerate(self.columns(name)):
                self.glyphs[name, pos] = np.stack(
                    [ink(im[:, l:r]) for im in self.templates[name]]
                )

    @staticmethod
    def columns(name):
        if name == "order":
            return [(28, 37), (37, 47), (47, 56), (56, 66)]
        if name == "code":
            return [(i, i + 21) for i in (0, 22, 45, 67)]
        if name == "qty":
            return [(35, 55)]
        return [(0, 70)]

    def match(self, name, img, pos=0):
        candidate = ink(img)
        refs = self.glyphs[name, pos]
        diff = np.minimum.reduce(
            [abs(refs - np.roll(candidate, d, axis=1)).sum((1, 2)) for d in (-1, 0, 1)]
        ) / (refs.sum((1, 2)) + candidate.sum())
        if diff.min() > 0.34:
            raise Unreadable(f"unclear {name} {diff.min():.3f}")
        return int(diff.argmin())

    def digits(self, name, img):
        return "".join(
            str(self.match(name, img[:, l:r], i))
            for i, (l, r) in enumerate(self.columns(name))
        )

    def brief(self, frame, quantity):
        x, y = self.locate(frame, "mail")
        a = frame[y : y + 665, x : x + 470]
        rows = np.flatnonzero(np.all(a[:, 40] == [243, 246, 250], axis=-1))
        if len(rows) < 60:
            raise Unreadable("message occluded")
        top = int(rows[0]) + 43
        line = a[top : top + 21]
        order = "YG-" + self.digits("order", line[:, 45:115])
        sku = SKUS[self.match("sku", line[:, 189:245])]
        rev = self.match("rev", line[:, 311:340])
        qty = (
            6 + self.match("qty", a[top + 113 : top + 136, 94:114])
            if quantity
            else None
        )
        return order, sku, f"R{rev}", qty

    def lot(self, frame, qty):
        x, y = self.locate(frame, "stock")
        a = frame[y : y + 630, x : x + 855]
        lots = []
        for row, cy in enumerate((281, 345, 410, 474)):
            if a[cy, 726, 0] > 235:
                continue
            band = a[cy - 14 : cy + 14]
            n = self.match("avail", band[:, 436:458])
            held = self.match("avail", band[:, 578:600])
            qty -= held
            lots.append((n, cy))
        if not lots or qty <= 0 or max(lots)[0] == 0:
            raise Unreadable("no matching inventory")
        n, cy = max(lots)
        return x, y, cy, min(qty, n)

    def document(self, frame):
        code = self.digits("code", frame[524:563, 506:600])
        site = self.match("station", frame[455:486, 589:651])
        return code, site
