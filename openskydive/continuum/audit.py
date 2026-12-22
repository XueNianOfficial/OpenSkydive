"""Test retrieval on exactly the recorded RGB inputs. This is not a closed-loop metric."""

import json

from ..pilot.vision import Unreadable
from .agent import WRITERS, Agent, Engine
from .evaluate import OUT, ROOT, TEST, read_frame


def main():
    engine = Engine()
    results = []
    for path in sorted((OUT / "live").glob(f"*-{TEST[0][0]}-hybrid/episode.json")):
        row = json.loads(path.read_text())
        for cap in (1, 24):
            model = Agent(engine, capacity=cap)
            failures = []
            reads = correct = 0
            for i, r in enumerate(row["trace"]):
                try:
                    cmd = model.act(read_frame(path.parent, i))
                except Unreadable as err:
                    failures.append([i, str(err)])
                    break
                if r["op"] in (*WRITERS, "lot", "site"):
                    reads += 1
                    correct += int(cmd == r["action"])
                    if cmd != r["action"]:
                        failures.append([i, r["op"], cmd, r["action"]])
            results.append(
                {
                    "capacity": cap,
                    "task": row["task"],
                    "reads": reads,
                    "matching": correct,
                    "errors": failures,
                }
            )
    if len(results) != 10:
        raise ValueError("Run the full evaluation first")
    for cap in (1, 24):
        rows = [r for r in results if r["capacity"] == cap]
        print(cap, sum(r["matching"] for r in rows), sum(r["reads"] for r in rows))
    (ROOT / "research" / "continuum_retention.json").write_text(
        json.dumps(results, indent=2)
    )


if __name__ == "__main__":
    main()
