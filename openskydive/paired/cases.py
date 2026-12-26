"""Predefined trials, with longer commands and fresh layouts scored separately."""

import random
from dataclasses import asdict

from ..fastdecode.live import LIVE_ARMS, PREFIX_ARMS
from ..relay.evaluate import CASES, Case
from .bridge import ARMS
from .protocol import PROTOCOLS, TASKS

ORDER_SEED = 271828

# Fixed before fitting or simulating on these layouts. Literal notes stay data.
HELD_OUT = (
    Case("先打开回收站，再看邮件，随后去云盘、搜索、日历，最后回主页", "LDIAEB"),
    Case(
        "打开相机两次，再打开收藏，接着去下载，最后打开相机，记录「复看 08」",
        "FFCHF",
        "复看 08",
    ),
    Case(
        "先进入搜索，再去锁定，然后打开播放，再去喜欢，最后去云盘",
        "AJGKI",
        fault=(("open", "silent"),),
    ),
    Case(
        "先看邮件，再去日历，接着回主页，最后打开下载，记录「别打开收藏」",
        "DEBH",
        "别打开收藏",
        (("save", "corrupt"),),
    ),
    Case(
        "打开日历、邮件、云盘、收藏、播放、喜欢、搜索和相机，按这个顺序各去一次",
        "EDICGKAF",
    ),
    Case("先去相机，再去邮件，算了，刚才的都作废，只打开搜索然后回主页", "AB"),
    Case(
        "先打开回收站，再去主页，接着查看日历，然后打开下载",
        "LHF",
        revision="改成先打开下载，然后打开相机",
    ),
    Case("按顺序去邮件、相机、日历、搜索、收藏，记录「不应留下」", "D", revision="停"),
    Case(
        "先去主页，打开喜欢，再回主页，然后去收藏，记录「修订 A」",
        "BKBC",
        "修订 A",
        (("open", "wrong"), ("save", "refuse")),
    ),
    Case(
        "先搜索，再去云盘，最后打开回收站，保存便签「初稿」",
        "KDH",
        "留档 B",
        revision="改为先打开喜欢，再去邮件，最后打开下载，记录「留档 B」",
        early=True,
    ),
    Case(
        "先去锁定，然后打开邮件，再进入收藏，最后返回锁定",
        "JDCJ",
        fault=(("open", "delay"),),
    ),
    Case(
        "别打开云盘，先看搜索再打开喜欢，之后去邮件，最后去日历，记录「周二 09:15」",
        "AKDE",
        "周二 09:15",
        ((">", "refuse"), ("save", "delay")),
    ),
)
PILOT = (8, 14, 22, 25)
SUITES = {
    "pilot": PILOT,
    "fixed": tuple(range(len(CASES))),
    "heldout": tuple(range(100, 100 + len(HELD_OUT))),
    "protocol": tuple(range(200, 200 + len(TASKS))),
}
for base in ("pilot", "fixed", "heldout"):
    SUITES["speed-" + base] = SUITES[base]
    SUITES["speed-header-" + base] = SUITES[base]


def arms_for(suite):
    if suite.startswith("speed-header-"):
        return PREFIX_ARMS
    if suite.startswith("speed-"):
        return LIVE_ARMS
    return PROTOCOLS if suite == "protocol" else ARMS


def spec(index):
    if index in SUITES["fixed"]:
        return CASES[index], 43170 + index * 47, bool(index % 2)
    if index in SUITES["heldout"]:
        return HELD_OUT[index - 100], 84391 + (index - 100) * 83, bool(index % 2)
    if index in SUITES["protocol"]:
        return TASKS[index - 200], 92371 + (index - 200) * 67, bool(index % 2)
    raise ValueError("case outside the fixed suites")


def design(suite, rounds, arms=None):
    """Rotate positions and carry-over in complete four-round blocks."""
    if arms is None:
        arms = arms_for(suite)
    if rounds < 1 or not arms or len(set(arms)) != len(arms):
        raise ValueError("expected positive rounds and distinct arms")
    rng = random.Random(ORDER_SEED)
    tasks = list(SUITES[suite])
    offsets = list(range(len(tasks)))
    rng.shuffle(offsets)
    offset = dict(zip(tasks, offsets, strict=True))
    order = []
    for repeat in range(rounds):
        if not suite.endswith("pilot"):
            rng.shuffle(tasks)
        for i in tasks:
            case, seed, flipped = spec(i)
            pattern = (0, 1, 3, 2) if len(arms) == 4 else range(len(arms))
            for step in pattern:
                arm = arms[(step + offset[i] + repeat) % len(arms)]
                order.append(
                    {
                        "run": f"r{repeat + 1:02d}-c{i:03d}-{arm}",
                        "round": repeat + 1,
                        "case": i,
                        "mode": arm,
                        "seed": seed,
                        "flipped": flipped,
                        "task": asdict(case),
                    }
                )
    return order
