"""DOM labels are generated only for supervised data and offline hit testing."""

import json

from PIL import Image

from ..desktop.env import Desktop
from ..desktop.evaluate import Reference
from . import OUT

SEEDS = [
    (4217, 123),
    (4218, 9304),
    (32009, 16543),
    (60712, 83006),
    (21970, 188901),
    (19281, 57602),
    (21945, 73),
    (9741, 53282),
    (12302, 9521),
    (30145, 76005),
    (10245, 23099),
    (43506, 4097),
]
CHECK = [(5213, 11910), (76512, 25521), (5231, 4880)]


class Labels(Reference):
    def __init__(self, env, directory):
        super().__init__(env)
        self.folder = directory
        self.folder.mkdir(parents=True, exist_ok=True)
        self.samples = []
        self.seen = set()

    def record(self, kind):
        if kind == "dock":
            region = self.page.locator("#dock").bounding_box()
            x, y = round(region["x"]) - 50, 785
            w, h = 650, 115
            roles = {
                k: f"#dock [data-action=open-{k}]"
                for k in ("mail", "stock", "files", "desk")
            }
        elif kind == "modal":
            x, y, w, h = 400, 240, 640, 460
            roles = {"primary": "#veil .primary", "folder": "#veil select"}
        else:
            root = f'[data-app="{kind}"]'
            box = self.page.locator(root).bounding_box()
            x, y, w, h = map(round, box.values())
            if kind == "stock":
                roles = {
                    "search": "[data-field=search]",
                    "quantity": "[data-field=quantity]",
                    "reserve": "[data-action=reserve]",
                    "release": "[data-action=ask-release]",
                    "lot": "#lots tr[data-action]",
                }
            elif kind == "files":
                roles = {
                    "search": "[data-field=fileSearch]",
                    "read": "#files .link",
                    "row": "#files tr[data-action]",
                    "archive": "[data-action=ask-archive]",
                }
            else:
                roles = {f"site{i}": f"[data-action=site-{i}]" for i in range(4)}
                roles["code"] = "[data-field=code]"
        targets = {}
        for role, q in roles.items():
            for el in self.page.locator(q).all():
                if el.is_disabled():
                    continue
                b = el.bounding_box()
                left, top, width, height = (
                    round(b["x"] - x),
                    round(b["y"] - y),
                    round(b["width"]),
                    round(b["height"]),
                )
                if top + height > h or (
                    role in ("lot", "row", "read") and top + height > h - 81
                ):
                    continue
                if role == "row":
                    width = 220
                if role == "lot":
                    width = 130
                if role in ("search", "code", "folder"):
                    width = 106
                if role in ("mail", "stock", "files", "desk"):
                    width = 64
                cx, cy = x + left + width // 2, y + top + height // 2
                if not el.evaluate(
                    "(e,p)=>e.contains(document.elementFromPoint(...p))", [cx, cy]
                ):
                    continue
                targets.setdefault(role, []).append([left, top, width, height])
        if not targets:
            return
        name = f"{len(self.samples):04d}.png"
        im = Image.fromarray(self.env.screen())
        im.crop((x, y, x + w, y + h)).save(self.folder / name, compress_level=1)
        self.samples.append({"name": name, "kind": kind, "targets": targets})

    def click(self, query):
        if "#dock" in query:
            if query not in self.seen:
                self.seen.add(query)
                self.record("dock")
        elif "#veil" in query or "folder" in query:
            if "dismiss" not in query:
                self.record("modal")
        elif "site-" in query or 'field="code"' in query:
            self.record("desk")
        elif any(
            k in query for k in ("search", "quantity", "lot-", "reserve", "ask-release")
        ):
            self.record("stock")
        elif any(k in query for k in ("fileSearch", "read-", "file-", "ask-archive")):
            self.record("files")
        super().click(query)

    def document(self, order, rev, recall=False):
        self.app("files")
        self.field("fileSearch", order + "-" + rev)
        self.button("read-" + order + "-" + rev)
        code = self.page.locator("#veil .code").inner_text()
        self.button("open-desk" if recall else "attach", "#veil")
        return code

    def archive(self, key, folder):
        self.app("files")
        self.field("fileSearch", key)
        super().archive(key, folder)


def main():
    with Desktop() as env:
        for part, seeds in [("train", SEEDS), ("check", CHECK)]:
            ref = Labels(env, OUT / part)
            for i, (seed, layout) in enumerate(seeds):
                for task in ("split", "recall"):
                    env.reset(task, seed, layout=layout)
                    ref.seen.clear()
                    ref.finish()
                    (ref.folder / "labels.json").write_text(json.dumps(ref.samples))
                    print(part, seed, task, len(ref.samples), flush=True)


if __name__ == "__main__":
    main()
