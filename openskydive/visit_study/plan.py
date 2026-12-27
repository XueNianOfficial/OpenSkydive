"""Fixed order and identities. No page or checkpoint access here."""

from random import Random

from ..overlap.disclosure import fingerprint
from ..paired.evidence import require
from ..relay import APPS

NAME = "visit01"
FORMAT = "openskydive.visit_identity.v1"
SEEDS = (682901, 682906, 682908, 682910, 682911, 682913)
WORDS = ("AA", "AI", "II", "IA")
ORDER = "ddd903c4cd2427a9f07e57bb3a333843b0194919a1a3a9eeb339fb5d36022274"
OBSERVER = "21bd8fc18b235bebf09edc70d2e63f7548423c772d7d16a0e6fbaa5d78a853e1"
OPTIONS = {"format": "jpeg", "quality": 92, "optimizeForSpeed": True}
SECOND = 1_000_000_000
DEADLINE = 30_000_000


def order():
    selected = tuple(
        s
        for s in range(SEEDS[0], SEEDS[-1] + 1)
        if {"B", "C"} <= set(Random(s).sample(APPS, len(APPS))[:6])
    )
    require(selected == SEEDS, "layout generator changed")
    first = []
    for i, seed in enumerate(selected):
        flipped = i % 2 == 1
        for j, goal in enumerate("CB" if flipped else "BC"):
            shift = (2 * i + j) % len(WORDS)
            for word in WORDS[shift:] + WORDS[:shift]:
                first.append((seed, flipped, goal, word))
    schedule = [
        {
            "episode": index + 1,
            "wave": 1 + index // len(first),
            "seed": seed,
            "flipped": flipped,
            "goal": goal,
            "word": word,
        }
        for index, (seed, flipped, goal, word) in enumerate(first + first[::-1])
    ]
    require(fingerprint(schedule) == ORDER, "different experimental order")
    return schedule


def frame_seq(episode, request, role):
    require(
        type(episode) is int
        and 1 <= episode <= 96
        and type(request) is int
        and request in (1, 2)
        and role in ("B", "V"),
        "unknown episode, request or frame role",
    )
    return 4 * (episode - 1) + 2 * (request - 1) + (1 if role == "B" else 2)


def fault(letter):
    require(letter in ("A", "I"), "unknown control")
    return {"open": "silent"} if letter == "I" else {}
