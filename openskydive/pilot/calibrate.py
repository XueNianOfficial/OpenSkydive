"""Build a tiny printed-font reference sheet and four title-bar icons locally."""

import io

import numpy as np
from PIL import Image

from ..desktop.env import Desktop
from ..desktop.evaluate import Reference
from . import OUT

STATIONS = ("北岸站", "东港站", "松林站", "南湾站")
SKUS = ("TC-24", "OP-16", "DS-08", "PW-32")


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    data = {}
    with Desktop() as env:
        env.reset("split", 4217)
        ref = Reference(env)
        for name in ("mail", "desk", "stock", "files"):
            ref.app(name)
            rect = ref.page.locator(f'[data-app="{name}"]').bounding_box()
            x, y = int(rect["x"]) + 20, int(rect["y"]) + 13
            data[name] = env.screen()[y : y + 28, x : x + 29].copy()
        page = env._browser.new_page(viewport={"width": 1200, "height": 1100})
        body = "<style>body{margin:0;color:#182b41;font-family:'Segoe UI','Microsoft YaHei',sans-serif}div{position:absolute;height:50px;width:180px}</style>"
        groups = [
            (
                "order",
                "font:600 17px Consolas",
                ["YG-" + str(i) * 4 for i in range(10)],
            ),
            ("sku", "font:600 17px Consolas", SKUS),
            ("rev", "font:600 17px Consolas", [f"R{i}" for i in range(10)]),
            ("qty", "font-size:16px", [f"预留 {i} 件" for i in range(6, 12)]),
            ("avail", "font-size:15px", [str(i) for i in range(19)]),
            ("station", "font-size:17px;color:#475c75", STATIONS),
            (
                "code",
                "font:700 30px Consolas;letter-spacing:6px;color:#1b4eaf",
                [str(i) * 4 for i in range(10)],
            ),
        ]
        for col, (_, style, values) in enumerate(groups):
            for row, value in enumerate(values):
                body += f"<div style='left:{col * 165}px;top:{row * 52}px;{style}'>{value}</div>"
        page.set_content(body)
        img = np.array(Image.open(io.BytesIO(page.screenshot())).convert("RGB"))
        for col, (name, _, values) in enumerate(groups):
            data[name] = np.stack(
                [
                    img[52 * i : 52 * i + 46, 165 * col : 165 * col + 145]
                    for i in range(len(values))
                ]
            )
    np.savez_compressed(OUT / "font.npz", **data)


if __name__ == "__main__":
    main()
