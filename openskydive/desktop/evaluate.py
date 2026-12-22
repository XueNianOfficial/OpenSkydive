"""Privileged UI fixture for reachability tests. This is NOT a learned policy."""

import json
import re
from pathlib import Path

from .env import TASKS, Desktop

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts" / "desktop"


class Reference:
    """Read visible labels via DOM for collecting demonstrations only.
    Every mutation goes through the same coordinate/keyboard interface as replay.
    """

    def __init__(self, env):
        self.env = env
        self.page = env._page

    def click(self, query):
        el = self.page.locator(query)
        box = el.bounding_box()
        xy = [round(box[k] + box[d] / 2) for k, d in (("x", "width"), ("y", "height"))]
        if not el.evaluate("(e,[x,y])=>e.contains(document.elementFromPoint(x,y))", xy):
            raise AssertionError(f"Target covered: {query} at {xy}")
        self.env.click(xy)

    def button(self, key, root=""):
        self.click(f'{root} [data-action="{key}"]'.strip())

    def app(self, key):
        self.button("open-" + key, "#dock")

    def field(self, name, value):
        self.click(f'[data-field="{name}"]')
        self.env.key("Control+a")
        self.env.type_text(str(value))

    def brief(self):
        self.app("mail")
        order, sku, rev = self.page.locator(".fact b").all_text_contents()
        letter = self.page.locator(".letter").inner_text()
        station = next(
            (
                i
                for i, s in enumerate(["北岸站", "东港站", "松林站", "南湾站"])
                if s in letter
            ),
            None,
        )
        return order, sku, rev, station

    def reserve(self, sku, qty, *, retry=True):
        self.app("stock")
        self.field("search", sku)
        while qty:
            lots = []
            for row in self.page.locator("#lots tr").all():
                values = row.locator("td").all_text_contents()
                if values[-1] == "可用":
                    lots.append((int(values[3]), values[0]))
            n, lot = max(lots)
            n = min(n, qty)
            self.button("lot-" + lot)
            self.field("quantity", n)
            self.env.key("Enter")
            self.env.wait(850)
            if self.page.locator(".dialog").count():
                if not retry:
                    return False
                self.button("dismiss", "#veil")
                self.button("reserve")
                self.env.wait(850)
            qty -= n
        return True

    def document(self, order, rev, recall=False):
        self.app("files")
        self.field("fileSearch", order)
        self.button("read-" + order + "-" + rev)
        code = self.page.locator("#veil .code").inner_text()
        self.button("open-desk" if recall else "attach", "#veil")
        return code

    def dispatch(self, site, code, recall=False):
        if not recall:
            self.button(f"site-{site}")
        self.field("code", code)
        self.env.key("Enter")
        self.button("confirm", "#veil")

    def archive(self, key, folder):
        self.app("files")
        self.button("file-" + key)
        self.button("ask-archive")
        self.click('[data-field="folder"]')
        self.env.key("Home")
        for _ in range(folder):
            self.env.key("ArrowDown")
        self.env.key("Enter")
        self.button("confirm", "#veil")
        self.env.wait(850)

    def finish(self):
        env = self.env
        order, sku, rev, site = self.brief()
        if env.task == "recall":
            code = self.document(order, rev, True)
            self.dispatch(site, code, True)
            env.wait(850)
            self.app("stock")
            self.button("ask-release")
            self.button("confirm", "#veil")
            env.wait(850)
            self.archive(order + "-" + rev, 1)
        else:
            letter = self.page.locator(".letter").inner_text()
            qty = int(re.search(r"(\d+) 件", letter)[1])
            self.reserve(sku, qty)
            self.dispatch(site, self.document(order, rev))
            env.wait(2000)
            if env.task in ("reroute", "split"):
                self.button("dismiss", "#veil")
                order, _, rev, site = self.brief()
                self.dispatch(site, self.document(order, rev))
                env.wait(2000)
            if env.task == "split":
                self.archive(order + "-ACK", 2)
        if not env.score()["success"]:
            raise AssertionError(
                (
                    env.task,
                    env.seed,
                    env.score(),
                    self.page.locator("#toast").inner_text(),
                )
            )
        return env.score()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    results = []
    with Desktop() as env:
        ref = Reference(env)
        for task in TASKS:
            seeds = (4217, 4218, 5312, 8001)
            for seed, other in zip(seeds, seeds[1:] + seeds[:1]):
                env.reset(task, seed)
                try:
                    result = ref.finish()
                except Exception:
                    (OUT / "failure.png").write_bytes(env.png())
                    raise
                trace = {"task": task, "seed": seed, "actions": env.actions.copy()}
                if seed == 4217:
                    env.save(OUT / f"{task}.json")
                replay = env.replay(trace)
                if replay != result:
                    raise AssertionError((task, seed, replay, result))
                frozen = env.replay({**trace, "seed": other})
                results.append(
                    {
                        **result,
                        "actions": len(trace["actions"]),
                        "replay": replay == result,
                        "other_seed": other,
                        "fixed_script_success": frozen["success"],
                    }
                )
                print(
                    task,
                    seed,
                    len(trace["actions"]),
                    result["success"],
                    "fixed",
                    frozen["success"],
                    flush=True,
                )
    (ROOT / "research" / "desktop_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    main()
