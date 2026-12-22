"""Compile the same source files into one offline desktop."""

from pathlib import Path

HERE = Path(__file__).resolve().parent
PAGE = HERE.parents[1] / "research" / "harbor.html"


def build():
    html = (HERE / "shell.html").read_text(encoding="utf8")

    def read(name):
        return (HERE / name).read_text(encoding="utf8")

    ui = read("ui.js") + "\n" + read("control.js")
    html = html.replace("/*WORLD*/", read("world.js")).replace("/*UI*/", ui)
    PAGE.write_text(html, encoding="utf8")
    return PAGE


if __name__ == "__main__":
    print(build())
