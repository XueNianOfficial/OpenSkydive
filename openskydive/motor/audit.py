"""Check that the paired branches can be replayed as independent action traces."""

import json

from ..desktop.env import Desktop
from . import ROOT


def main():
    results = []
    with Desktop() as env:
        for name in ("motor_results", "motor_joint"):
            rows = json.loads((ROOT / f"research/{name}.json").read_text())["episodes"]
            for row in rows:
                score = env.replay(
                    {
                        "task": row["scenario"],
                        "seed": row["seed"],
                        "layout": row["layout"],
                        "actions": row["actions"],
                    }
                )
                ok = all(row[key] == value for key, value in score.items())
                if row["complete"]:
                    cmds = [a for a in row["actions"] if a[0] != "signal"]
                    ok = (
                        ok
                        and cmds == [t["action"] for t in row["trace"][:-1]]
                        and row["trace"][-1]["action"] == ["stop"]
                    )
                results.append(
                    {
                        "source": name,
                        "seed": row["seed"],
                        "task": row["scenario"],
                        "variant": row["variant"],
                        "external": row["external"],
                        "match": ok,
                    }
                )
            print(
                name,
                len(rows),
                sum(not row["match"] for row in results),
                "mismatches so far",
                flush=True,
            )
    (ROOT / "research" / "motor_audit.json").write_text(json.dumps(results, indent=2))
    if not all(row["match"] for row in results):
        raise ValueError("Trace mismatch")


if __name__ == "__main__":
    main()
