"""Persistent JSON Lines service. No network, microphone or desktop I/O."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .probe_runtime import PATHS, online
from .train_data import OUT, serialize


def serve(model, lines, stream):
    def write(value):
        stream.write(serialize(value))
        stream.flush()

    write({"kind": "ready", "route": model.path, "info": model.info})
    for line in lines:
        request = json.loads(line)
        if request == {"kind": "close"}:
            write({"kind": "closed", "engine": model.net.stats()})
            return
        if request == {"kind": "reset"}:
            model.reset()
            write({"kind": "reset"})
            continue
        if request == {"kind": "guard"}:
            model.guard()
            write({"kind": "ok"})
            continue
        if set(request) != {"id", "text"} or not isinstance(request["text"], (str, type(None))):
            raise ValueError("Expected one opaque identifier and a text hypothesis")
        output = model.run(request["text"])
        write({"kind": "result", "id": request["id"], **output})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--path", choices=PATHS, default="native")
    parser.add_argument("--directory", type=Path, default=OUT)
    args = parser.parse_args()
    sys.stdin.reconfigure(encoding="utf8")
    sys.stdout.reconfigure(encoding="utf8", newline="\n")
    model = online(args.model, args.path, directory=args.directory)
    serve(model, sys.stdin, sys.stdout)


if __name__ == "__main__":
    main()
