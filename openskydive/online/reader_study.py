"""Recompute all six live scheduling permutations and their supervised evidence."""

import argparse
from collections import defaultdict

import torch

from ..paired.evidence import digest, load, require, run_path
from ..recall.verified import ONLINE_PUBLICATION
from .affinity import INVENTORY, declaration, verify_affinity
from .archive import ARCHIVE, archived
from .models import cpu_models
from .placement import verify_placement
from .publication_study import MODELS, fingerprint, placement, verify_envelope
from .reader_metrics import ISSUE, compare, deadlines, decision, describe
from .reader_plan import BASE, DESIGN, FROZEN, ORDERS, PROTOCOL, SEQUENCES, git_digests
from .run import consumer_contract
from .score import timing
from .supervise import arguments

COLLECTOR = "3fe78a8bb0caa1845afc64718d240a51bd3cc96a"
SOURCES = "3f71ad856f21273d5571f434c66ccf089482eeaab5813660ad12494a0996d037"
PROOF = ARCHIVE / "reader-processes.json"
STUDY = ARCHIVE / "reader-study.json"
PROOF_DIGEST = "04591728229a7c3f754de22a8b9835d8240cd61db4f78d63378ed43dcbed072d"
STUDY_DIGEST = "a81266d912c15b9498b8d3e58cadc924d650a52cdd10295a7f89ba54a8ef6a65"
IMPORTS = "ad4ece8fb2000da2dd5f9f16ebbddfe6f94b60befe58616c79737f07c73d2fd1"


def local_proof():
    """Read trusted local launch records and byte digests, without console output."""
    series = run_path("trace-raw-rclass")
    proof = {key: load(series / (key + ".json")) for key in ("preflight", "complete")}
    proof["processes"] = {}
    proof["archives"] = {}
    for name in DESIGN:
        folder = run_path("trace-raw-" + name)
        receipt = {key: load(folder / (key + ".json")) for key in ("launch", "exit")}
        raw = {f.name: digest(f) for f in run_path(name).glob("*.json")}
        require(raw == receipt["exit"]["files"], "local output changed since exit")
        proof["processes"][name] = receipt
        proof["archives"][name] = {
            suffix: digest(ARCHIVE / (name + suffix))
            for suffix in (".jsonl.gz", ".json")
        }
    return proof


def verify_plan(proof):
    require(
        set(proof) == {"preflight", "complete", "processes", "archives"}
        and list(proof["processes"]) == list(proof["archives"]) == list(DESIGN)
        and proof["complete"] == {"head": COLLECTOR, "batches": list(DESIGN)},
        "missing or reordered scheduling batches",
    )
    pre = proof["preflight"]
    require(
        set(pre) == {"protocol", "head", "sources", "source_count", "models", "probe"}
        and pre["protocol"] == PROTOCOL
        and pre["head"] == COLLECTOR
        and pre["sources"] == SOURCES
        and type(pre["source_count"]) is int
        and pre["source_count"] == 172
        and pre["models"] == MODELS
        and list(pre["probe"]) == list("AHL"),
        "wrong scheduling preflight",
    )
    for arm, probe in pre["probe"].items():
        target = declaration(arm)["requested"]
        require(
            set(probe) == {"endpoints", "active", "restored", "restored_after_error"}
            and fingerprint(probe["active"]) == fingerprint(target)
            and fingerprint(probe["restored"])
            == fingerprint(probe["restored_after_error"])
            == fingerprint([16, 16]),
            "incomplete affinity preflight",
        )
        e = probe["endpoints"]
        require(
            set(e) == {"before_class", "after_class", "same_processor"},
            "incomplete probe endpoints",
        )
        verify_placement({"reader_placement": INVENTORY}, [{"start": 0, "end": 0, **e}])
        require(
            target[e["before_class"]] and target[e["after_class"]],
            "probe outside requested set",
        )


def verify_selection(name, meta, rows, receipt, prior=None):
    arm, offset = DESIGN[name]
    m, p = meta["manifest"], meta["postflight"]
    contract = consumer_contract(m)
    require(
        m.get("offset") == offset
        and type(m["offset"]) is int
        and m.get("pairs") == 1
        and type(m["pairs"]) is int
        and m.get("comparison") is True
        and m.get("close_in_reader") is False
        and m.get("python") == "3.12.13"
        and m.get("edge") == "159.0.4402.78"
        and m.get("packages")
        == {"torch": "2.12.1+cu132", "playwright": "1.66.1", "numpy": "2.5.5"}
        and contract is not None
        and contract["format"] == ONLINE_PUBLICATION
        and fingerprint(m.get("reader_placement")) == fingerprint(INVENTORY)
        and fingerprint(m.get("reader_affinity")) == fingerprint(declaration(arm))
        and fingerprint(m.get("models")) == MODELS
        and fingerprint(m.get("order")) == ORDERS[offset]
        and fingerprint(m.get("sources")) == SOURCES,
        "unregistered Reader batch, models or sources",
    )
    imported = p.get("imported_sources")
    require(
        type(imported) is list
        and fingerprint(imported) == IMPORTS
        and imported == sorted(set(imported))
        and set(imported) <= m["sources"].keys()
        and type(p["sessions"]) is int
        and p["sessions"] == len(rows) == 2
        and p["torch_cuda_initialized"] is False,
        "incomplete CPU postflight",
    )
    for r in rows:
        verify_affinity(m, r)
    return verify_envelope(
        meta,
        rows,
        receipt,
        prior,
        collector=COLLECTOR,
        args=arguments(name, offset, True, False, reader_schedule=arm),
        schema=ONLINE_PUBLICATION,
        probe=False,
    )


def batches(proof, models=None, *, git=False):
    verify_plan(proof)
    result = {}
    prior = None
    for name in DESIGN:
        require(
            proof["archives"][name]
            == {
                suffix: digest(ARCHIVE / (name + suffix))
                for suffix in (".jsonl.gz", ".json")
            },
            "scheduling archive changed",
        )
        meta, rows, _ = archived(name, models)
        prior = verify_selection(name, meta, rows, proof["processes"][name], prior)
        if git and not result:
            inventory = meta["manifest"]["sources"]
            require(
                git_digests(COLLECTOR, inventory) == inventory
                and git_digests(BASE, [f"openskydive/{p}.py" for p in FROZEN]).items()
                <= inventory.items(),
                "historical source mismatch",
            )
        result[name] = rows
    return result


def summarize(records):
    require(list(records) == list(DESIGN), "missing or reordered scheduling records")
    by_offset = defaultdict(dict)
    for name, (arm, offset) in DESIGN.items():
        group = records[name]
        require(
            fingerprint([r["schedule"] for r in group]) == ORDERS[offset],
            "missing or mismatched sessions",
        )
        by_offset[offset][arm] = group
    pooled = {
        arm: [r for layout in by_offset.values() for r in layout[arm]] for arm in "AHL"
    }
    arms = {arm: describe(rows) for arm, rows in pooled.items()}
    layouts = [
        {
            "offset": offset,
            "order": sequence,
            **{f"H-{c}": compare(layout, c) for c in "LA"},
        }
        for (offset, layout), sequence in zip(by_offset.items(), SEQUENCES, strict=True)
    ]
    return {
        "protocol": PROTOCOL,
        "collector": COLLECTOR,
        "proof_sha256": digest(PROOF),
        "arms": arms,
        "paired": {f"H-{c}": compare(pooled, c) for c in "LA"},
        "by_layout": layouts,
        "decision": decision(arms, layouts),
        "sessions": [
            {
                "batch": name,
                "arm": DESIGN[name][0],
                "run": r["run"],
                "ms": timing([r]),
                "placement": placement([r]),
            }
            for name, group in records.items()
            for r in group
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--local",
        action="store_true",
        help="Check 18 private process receipts and raw JSON",
    )
    parser.add_argument(
        "--git",
        action="store_true",
        help="Compare runtime sources with both historical revisions",
    )
    parser.add_argument(
        "--weights",
        action="store_true",
        help="Replay shadow policy logits with local weights",
    )
    args = parser.parse_args()
    require(
        digest(PROOF) == PROOF_DIGEST and digest(STUDY) == STUDY_DIGEST,
        "changed scheduling evidence",
    )
    proof = load(PROOF)
    if args.local:
        require(
            fingerprint(proof) == fingerprint(local_proof()),
            "private scheduling evidence changed",
        )
    torch.set_num_threads(1)
    records = batches(proof, cpu_models() if args.weights else None, git=args.git)
    result = summarize(records)
    require(
        fingerprint(result) == fingerprint(load(STUDY)), "scheduling summary changed"
    )
    for arm, details in result["arms"].items():
        print(
            arm,
            details["clicks"],
            "/",
            details["queries"],
            "correct;",
            details["ms"][ISSUE],
        )
        rows = [
            r
            for name, group in records.items()
            if DESIGN[name][0] == arm
            for r in group
        ]
        print("  Post hoc: <30 ms from first request", deadlines(rows))
    for pair, d in result["paired"].items():
        print(
            pair,
            d["deadline_and_correct"],
            d["paired"][ISSUE]["median_H_minus_control_ms"],
            "ms",
        )
    print(result["decision"])


if __name__ == "__main__":
    main()
