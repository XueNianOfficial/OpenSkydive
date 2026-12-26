"""Language-only experiments on spent, frozen navigation fixtures. No executor."""

import json
import random
from collections import Counter
from dataclasses import dataclass

from ..duplex import APP_CODES
from ..duplex.contextual_navigation_v3 import NavigationRevisionContext
from ..paired import ROOT
from ..paired.evidence import digest, require

SEED = 6496
ARMS = ("chinese", "symbolic", "complete", "contextual")
LATIN = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))
RESEARCH = ROOT / "research"
FIXTURES = {
    "spent64": (
        "duplex_navigation_blind64_spent.txt",
        "62942f56ac2652468f2b47d4000e571d8b63c9ba3095abd71543680be0486325",
    ),
    "revision56": (
        "duplex_navigation_revision_holdout.json",
        "e35e240d322808c0a5068079d804f76f044c1da0b9a83e79ad5d50cdce16ddd1",
    ),
}
LABELS = {
    "spent64": {
        "explicit": 27,
        "ambiguous": 16,
        "outside": 12,
        "unresolved_context": 9,
    },
    "revision56": {"explicit": 24, "ambiguous": 19, "outside": 13},
}
PROTOCOL = "944da7d66568c76e6c34f0151cf79f51314b96cc"
SCOPE = "historical_chinese_navigation_live_greedy_cuda_no_actions"
SUITE = "navigation-spent-v1"
SHARDS = {
    "model.safetensors-00001-of-00002.safetensors": "26a93f066e1916adb13453dae5a0c707c0fbc71299ed98779571a907b8e74c61",
    "model.safetensors-00002-of-00002.safetensors": "cb544bd9bfae93dc59b0f22b292f5933573854a7f9b97835c67060d7d910e188",
}
TOKENIZER = {
    "tokenizer.json": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    "chat_template.jinja": "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715",
}
FROZEN = {
    "contextual_navigation_v3.py": "c878787cbde06757aec2781402acf15da373d1a1c5373c9a8bb38e5f69b070ca",
    "revision_navigation_v3.py": "d34eccd93fd9ea5e61c84b872961d37ffbb7111d9060088979617ee3605a3bb4",
    "plan_ir_v3.py": "645dd374f891069cbe89af1dffa5a39bfc53e3a30fd8405a9247cb340372bead",
    "v3_language_route.py": "0beb111a93a7f70171e30f901f11fb089a772be0bd838c9a01d84b2bd80b7836",
}
SOURCES = {
    **{"openskydive/duplex/" + k: v for k, v in FROZEN.items()},
    "openskydive/duplex/streams.py": "6a031ed5db712bb8c90f27e5a6aa154b381d09c0e6c42b994f0fea80934d17b2",
    "openskydive/duplex/__init__.py": "b641963f8dc18dbefb6c0ac6b5036800b80b711b37078413f260759c5feed309",
    "openskydive/atlas/semantic.py": "e03ace17f909a4c1962521943e949d55ebcb5c3ba6712aa943aba42a3120b6e7",
    "openskydive/atlas/actions.py": "a75b2870ee20ba49c10915bbd50bab3f87033d30a5ff5925c8e222c3b7a65a4c",
}
DOCS = {
    "NAVIGATION_PROTOCOL.md": "d9238c8dae596e40bf7d49007c6f628b364a01589b80219afaae93fdbf19d60c",
    "NAVIGATION_PROTOCOL.en.md": "3a7d30f7b2f64e75316ddd7d3d6fe03ce551062b862ecfb1b40b4959c60b9ab1",
}


@dataclass(frozen=True)
class Source:
    text: str
    context: NavigationRevisionContext | None = None


@dataclass(frozen=True)
class Example:
    source: Source
    label: str
    expected: tuple[str, ...]


WARM = Source("打开邮件，然后打开日历")


def context(value):
    if not value:
        return None
    now, old, *fields = value.split(",")
    return NavigationRevisionContext(now, old, *(json.loads(s) for s in fields))


def examples(cohort):
    filename, sha = FIXTURES[cohort]
    path = RESEARCH / filename
    require(digest(path) == sha, "historical fixture changed")
    if cohort == "spent64":
        rows = {}
        for line in path.read_text(encoding="utf8").splitlines():
            key, text, ctx, label, want = line.split("|")
            rows[key] = Example(
                Source(text, context(ctx)),
                label,
                tuple(want.split(",")) if want else (),
            )
    else:
        rows = {
            item["id"]: Example(
                Source(item["text"]), item["label"], tuple(item.get("expect", ()))
            )
            for item in json.loads(path.read_bytes())["holdout"]
        }
    prefix = "H" if cohort == "spent64" else "h"
    require(
        list(rows) == [f"{prefix}{n:02d}" for n in range(1, len(rows) + 1)]
        and Counter(e.label for e in rows.values()) == LABELS[cohort]
        and all(
            bool(e.expected) == (e.label == "explicit")
            and set(e.expected).issubset(APP_CODES)
            for e in rows.values()
        ),
        "bad references",
    )
    return rows


def plan():
    """Return only source identities to the runner. Never serialize answers as input."""
    order = []
    for cohort in FIXTURES:
        keys = list(examples(cohort))
        random.Random(SEED).shuffle(keys)
        for i, key in enumerate(keys):
            for j in LATIN[i % len(LATIN)]:
                order.append(
                    {
                        "run": f"n{len(order) + 1:04d}",
                        "cohort": cohort,
                        "id": key,
                        "arm": ARMS[j],
                    }
                )
    return order


def inputs():
    return {
        (c, key): example.source
        for c in FIXTURES
        for key, example in examples(c).items()
    }


def check_code():
    for path, sha in SOURCES.items():
        require(digest(ROOT / path) == sha, f"changed frozen route: {path}")
    for path, sha in DOCS.items():
        require(digest(RESEARCH / path) == sha, f"changed preregistration: {path}")


def check_manifest(manifest):
    require(
        manifest["scope"] == SCOPE
        and manifest["suite"] == SUITE
        and manifest["order_seed"] == SEED
        and manifest["order"] == plan()
        and all(manifest["sources"].get(k) == v for k, v in SOURCES.items()),
        "wrong frozen navigation design",
    )
    require(
        {file: entry["sha256"] for file, entry in manifest["shards"].items()} == SHARDS
        and all(manifest["sha256"].get(k) == v for k, v in TOKENIZER.items()),
        "wrong frozen model or tokenizer",
    )
