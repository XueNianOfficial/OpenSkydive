"""Training only. Record the screen BEFORE every individual action."""

import base64
import json

from ..desktop.env import TASKS, Desktop
from ..desktop.evaluate import Reference
from . import ACTIONS, OUT

TRAIN = (
    (4217, 123),
    (4218, 9304),
    (32009, 16543),
    (60712, 83006),
    (21970, 188901),
    (19281, 57602),
)
DEV = ((9057, 5420), (66901, 23907))


class Capture(Desktop):
    def begin(self, task, seed, layout, part):
        self.reset(task, seed, layout=layout)
        self.rows = []
        self.path = OUT / part / f"{task}-{seed}"
        self.path.mkdir(parents=True, exist_ok=True)
        self.cdp = self._page.context.new_cdp_session(self._page)

    def record(self, label, value=None):
        assert label in ACTIONS, label
        data = self.cdp.send(
            "Page.captureScreenshot", {"format": "png", "optimizeForSpeed": True}
        )
        (self.path / f"{len(self.rows):03d}.png").write_bytes(
            base64.b64decode(data["data"])
        )
        self.rows.append([label, value])

    def click(self, xy):
        self.record(self.role, xy)
        super().click(xy)

    def key(self, key):
        self.record("key." + key)
        super().key(key)

    def type_text(self, text):
        field = {
            "stock_search": "sku",
            "quantity": "amount",
            "code": "seal",
            "file_search": "receipt" if text.endswith("ACK") else "document",
        }[self.role]
        self.record("type." + field, text)
        super().type_text(text)

    def wait(self, ms):
        for i in range(2 if ms == 2000 else 1):
            n = 1000 if ms == 2000 else 850
            self.record(f"wait.{n}")
            super().wait(n)
            if not self.score()["pending"]:
                break


class Teacher(Reference):
    def app(self, key):
        if not self.env.rows and key == "mail":
            return
        super().app(key)

    def button(self, key, root=""):
        if key == "dismiss":
            self.env.key("Escape")
        else:
            super().button(key, root)

    def click(self, query):
        name = query.split('="')[-1].split('"')[0]
        if "#dock" in query:
            role = name.removeprefix("open-")
        elif "#veil" in query:
            role = "primary"
        elif name.startswith(("site-", "read-", "lot-", "file-")):
            role = name.split("-")[0].replace("file", "row")
        else:
            role = {
                "search": "stock_search",
                "fileSearch": "file_search",
                "ask-release": "release",
                "ask-archive": "archive",
            }.get(name, name)
        self.env.role = role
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
        self.button("file-" + key)
        self.button("ask-archive")
        self.click('[data-field="folder"]')
        for k in ["Home"] + ["ArrowDown"] * folder + ["Enter"]:
            self.env.key(k)
        self.button("confirm", "#veil")
        self.env.wait(850)


def main():
    with Capture() as env:
        for part, cases in (("train", TRAIN), ("dev", DEV)):
            for seed, layout in cases:
                for task in TASKS:
                    path = OUT / part / f"{task}-{seed}" / "actions.json"
                    if path.exists():
                        continue
                    env.begin(task, seed, layout, part)
                    Teacher(env).finish()
                    env.record("stop")
                    env.cdp.detach()
                    path.write_text(json.dumps(env.rows))
                    print(part, seed, task, len(env.rows), flush=True)


if __name__ == "__main__":
    main()
