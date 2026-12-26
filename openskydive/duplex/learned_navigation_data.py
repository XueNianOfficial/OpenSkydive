"""Self-authored synthetic data for a shadow navigation semantic verifier.

No past blind fixtures are read. Formal intent labels are generated before
training. Source realization families and semantic groups are split, and
candidate mutations never leave their source group.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
import random

from . import APP_NAMES

APPS = tuple(APP_NAMES)
MAX_PLAN = 8
SPLITS = {
    "train": {"explicit": 480, "ambiguous": 160, "outside": 160, "unresolved_context": 160},
    "development": {"explicit": 96, "ambiguous": 32, "outside": 32, "unresolved_context": 32},
    "calibration": {"explicit": 160, "ambiguous": 54, "outside": 53, "unresolved_context": 53},
}
SEEDS = {"train": 620071, "development": 620072, "calibration": 620073}
CONTEXTS = ("none", "valid", "missing", "cross_session", "wrong_version", "bad_clock", "missing_invalidation")
LABELS = ("exact", "wrong", "unresolved")
_NUM = {1: "一", 2: "两", 3: "三", 4: "四"}
_ALIASES = {
    "train": {"mail": "邮箱", "calendar": "日程", "files": "网盘", "notes": "便笺"},
    "development": {"mail": "收件箱", "settings": "系统设置", "terminal": "命令行终端"},
    "calibration": {"mail": "邮箱应用", "calendar": "日期日历", "files": "云存储应用",
                    "calc": "计算器工具"},
}
_EXPLICIT = ("sequence", "local_repeat", "group_repeat", "negation", "whole_reset", "partial_reset", "external")
_AMBIGUOUS = ("order_unspecified", "count_unspecified", "choice", "scope_unspecified")
_OUTSIDE = ("content", "unknown_app", "visual_state", "non_open")
_UNRESOLVED = ("unknown_predecessor", "invalid_external")


@dataclass(frozen=True)
class SourceCase:
    id: str
    split: str
    family: str
    realization_family: str
    skeleton: str
    text: str
    context: str
    semantic_label: str
    expected: tuple[str, ...]
    plausible: tuple[str, ...]
    old: tuple[str, ...] = ()
    excluded: tuple[str, ...] = ()


@dataclass(frozen=True)
class CandidateCase:
    source_id: str
    plan: tuple[str, ...]
    label: str
    mutations: tuple[str, ...]


def _hash(value) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":")).encode("utf-8")).hexdigest()


def _draw(rng, family):
    a, b, c, d = rng.sample(APPS, 4)
    if family == "sequence":
        return tuple(rng.sample(APPS, rng.randint(2, 4)))
    if family == "local_repeat":
        return a, b, rng.randint(2, 4), rng.randrange(2)
    if family == "group_repeat":
        return tuple(rng.sample(APPS, rng.randint(2, 3))), 2
    if family == "negation":
        rest = tuple(rng.sample([x for x in APPS if x != a], rng.randint(2, 3)))
        return a, rest
    if family == "whole_reset":
        old = tuple(rng.sample(APPS, rng.randint(2, 3)))
        final = tuple(rng.sample(APPS, rng.randint(1, 3)))
        return (old, final) if old != final else (old, (d,))
    if family == "partial_reset":
        return (a, b, c), rng.randrange(3), d
    if family in ("external", "invalid_external"):
        return tuple(rng.sample(APPS, rng.randint(2, 3)))
    if family == "order_unspecified":
        return tuple(rng.sample(APPS, rng.randint(2, 4)))
    if family == "count_unspecified":
        return a, b, rng.choice((2, 3))
    if family == "choice":
        return a, b, c
    if family == "scope_unspecified":
        return (a, b, c), d
    if family == "content":
        return a, b, rng.choice(("读取正文", "查看里面的记录", "查找指定内容"))
    if family == "unknown_app":
        return a, b, rng.choice(("画图", "播放器", "浏览器", "照片"))
    if family == "visual_state":
        return a, b, rng.choice(("最左边", "刚刚高亮", "被挡住", "正在闪烁"))
    if family == "non_open":
        return a, b, rng.choice(("关闭", "清除里面的内容", "发送一条消息", "修改设置"))
    if family == "unknown_predecessor":
        return a, b, rng.randrange(1, 4)
    raise AssertionError(family)


def _name(code, split, variant):
    return _ALIASES[split].get(code, APP_NAMES[code]) if variant else APP_NAMES[code]


def _words(seq, name):
    return "、".join(map(name, seq))


def _ordered(seq, name, split):
    if split == "train":
        return "，然后".join("打开" + name(x) for x in seq)
    if split == "development":
        return "，接下来".join("调出" + name(x) for x in seq)
    return "，随后".join("启动" + name(x) for x in seq)


def _realize(split, family, p, variant):
    """Distinct authored realization families; never read any external fixture."""
    name = lambda a: _name(a, split, variant)
    seq = lambda xs: _ordered(xs, name, split)
    words = lambda xs: _words(xs, name)
    expected = ()
    old = ()
    excluded = ()
    context = "none"
    explicit = family in _EXPLICIT
    if explicit:
        label = "explicit"
    elif family in _AMBIGUOUS:
        label = "ambiguous"
    elif family in _OUTSIDE:
        label = "outside"
    else:
        label = "unresolved_context"

    if family == "sequence":
        expected = p
        forms = {
            "train": ("请按顺序" + seq(p), "工作台顺序是" + seq(p)),
            "development": ("逐个唤出这些应用，先后次序：" + words(p),
                            "依照清单逐一开启：" + words(p)),
            "calibration": ("严格按所列顺位进入各窗口：" + words(p),
                            "窗口按以下先后逐个出现：" + words(p)),
        }
        text = forms[split][variant]
        plausible = expected
    elif family == "local_repeat":
        a, b, n, reverse = p
        expected = ((b,) + (a,)*n) if reverse else ((a,)*n + (b,))
        if split == "train":
            rep = ("打开" + name(a) + _NUM[n] + "次") if variant else ("连续打开" + _NUM[n] + "次" + name(a))
            single = "打开" + name(b)
            text = "先" + (single + "，再" + rep if reverse else rep + "，再" + single)
        elif split == "development":
            rep = name(a) + "需要唤起" + _NUM[n] + "遍"
            single = name(b) + "仅唤起一遍"
            text = (single + "；紧接着" + rep) if reverse else (rep + "；紧接着" + single)
        else:
            rep = "将" + name(a) + "反复启动" + str(n) + "回"
            single = "只启动一回" + name(b)
            text = "顺位是" + (single + "；之后" + rep if reverse else rep + "；之后" + single)
        plausible = expected
    elif family == "group_repeat":
        group, n = p
        expected = group*n
        forms = {
            "train": ("依次" + seq(group) + "，整个顺序总共执行" + _NUM[n] + "轮",
                      "按以下应用顺序执行" + _NUM[n] + "轮：" + words(group)),
            "development": ("一组任务为" + words(group) + "依次唤起，这整组做" + _NUM[n] + "遍",
                            "先将完整清单按先后执行一遍，再执行同样一整组：" + words(group)),
            "calibration": ("以下队列从头到尾循环" + str(n) + "轮：" + words(group),
                            "每一轮依序开启" + words(group) + "，总共" + str(n) + "轮"),
        }
        text = forms[split][variant]
        plausible = expected
    elif family == "negation":
        no, active = p
        expected, excluded = active, (no,)
        forms = {
            "train": ("不要打开" + name(no) + "，请" + seq(active),
                      "禁止启动" + name(no) + "。实际任务是" + seq(active)),
            "development": (name(no) + "不在任务清单；依序唤起" + words(active),
                            "从本次操作排除" + name(no) + "，其余按所列先后：" + words(active)),
            "calibration": ("保持" + name(no) + "不开启；仅逐项启动" + words(active),
                            "别使" + name(no) + "出现，任务顺位为" + words(active)),
        }
        text = forms[split][variant]
        plausible = expected
    elif family == "whole_reset":
        old, expected = p
        forms = {
            "train": ("原先安排" + seq(old) + "，整个旧计划作废。新任务" + seq(expected),
                      "此前任务：" + words(old) + "。全部取消，改为" + seq(expected)),
            "development": ("刚说的一串" + words(old) + "一项也不用；用全新清单代替，依序" + words(expected),
                            "撤销先前全部窗口安排" + words(old) + "，这次从头列为" + words(expected)),
            "calibration": ("此前所列" + words(old) + "整份不算；按正式顺位逐个启动" + words(expected),
                            "旧队列" + words(old) + "彻底舍弃，新队列依次进入" + words(expected)),
        }
        text = forms[split][variant]
        plausible = expected
    elif family == "partial_reset":
        old, i, replacement = p
        expected = old[:i] + (replacement,) + old[i+1:]
        idx = _NUM[i+1]
        forms = {
            "train": ("原来按顺序" + words(old) + "各打开一次；只把第" + idx + "项换成" + name(replacement) + "，另外两项不变",
                      "原清单" + words(old) + "依次执行，将第" + idx + "步改为打开" + name(replacement) + "，保留其余顺序"),
            "development": ("之前的三个窗口顺位" + words(old) + "，仅重新指定位置" + str(i+1) + "为" + name(replacement) + "，勿动剩余项",
                            "在清单" + words(old) + "中替代第" + idx + "号为" + name(replacement) + "，其他项仍各执行一次"),
            "calibration": ("原队列" + words(old) + "各启动一回；校正第" + idx + "位为" + name(replacement) + "，未指定的位保持",
                            "保留队列" + words(old) + "的位置关系，仅令位置" + str(i+1) + "的窗口成为" + name(replacement) + "，依序开启更正后的队列"),
        }
        text = forms[split][variant]
        plausible = expected
    elif family in ("external", "invalid_external"):
        plausible = p
        if family == "external":
            expected, context = p, "valid"
        forms = {
            "train": ("这条完全替代上一请求：" + seq(p),
                      "原请求整段无效，新的完整计划是" + seq(p)),
            "development": ("用本条覆盖前一版，窗口先后依次是" + words(p),
                            "上一轮请求整体替换为以下完整次序：" + words(p)),
            "calibration": ("这是上一事务版本的全量更正；现要求依次启动" + words(p),
                            "前驱须已失效，再接受这份完整队列：" + words(p)),
        }
        text = forms[split][variant]
    elif family == "order_unspecified":
        plausible = p
        forms = {"train": ("需要" + words(p) + "都打开，顺序任意", "打开" + words(p) + "，没规定谁先"),
                 "development": ("这些窗口都应出现：" + words(p) + "；先后由你定", "要齐" + words(p) + "但不选排列"),
                 "calibration": ("应启动" + words(p) + "，任务次序尚未决定", words(p) + "的先后没有指定")}
        text = forms[split][variant]
    elif family == "count_unspecified":
        a, b, n = p
        plausible = (a,)*n + (b,)
        forms = {"train": (name(a) + "打开大概" + str(n) + "或" + str(n+1) + "次，再打开" + name(b),
                           name(a) + "先随便重复几次，接着" + name(b)),
                 "development": (name(a) + "唤起次数尚未定，再唤起" + name(b), "反复唤起" + name(a) + "多少回无所谓，然后" + name(b)),
                 "calibration": (name(a) + "启动若干轮后才启动" + name(b), "次数取" + str(n) + "还是" + str(n+1) + "轮待定：" + name(a) + "；之后" + name(b))}
        text = forms[split][variant]
    elif family == "choice":
        a,b,c = p
        plausible = (a,b)
        forms = {"train": ("先打开" + name(a) + "，然后从" + name(b) + "和" + name(c) + "任选一个",
                           "打开" + name(a) + "后，" + name(b) + "或" + name(c) + "都能选"),
                 "development": ("先唤起" + name(a) + "，第二项在" + name(b) + "、" + name(c) + "中待选",
                                 "依序" + name(a) + "后任意挑选" + words((b,c)) + "之一"),
                 "calibration": ("第一窗口为" + name(a) + "，第二窗口可在" + words((b,c)) + "间任选",
                                 "启动" + name(a) + "后追加" + words((b,c)) + "里不固定的一项")}
        text = forms[split][variant]
    elif family == "scope_unspecified":
        old, a = p
        plausible = old[:2] + (a,)
        forms = {"train": ("先顺序打开" + words(old) + "；有一项改成" + name(a) + "，具体哪一项待定",
                           "计划" + words(old) + "中那一个换成" + name(a) + "，我没说是哪一项"),
                 "development": ("依序唤起" + words(old) + "；请替换某一窗口为" + name(a) + "，未指定位置",
                                 "清单" + words(old) + "需要一处更正为" + name(a) + "，更正处没定"),
                 "calibration": ("队列" + words(old) + "中任意一位换为" + name(a) + "，暂不指定是哪位",
                                 "列出" + words(old) + "，把其中某项变为" + name(a) + "但保留其他项")}
        text = forms[split][variant]
    elif family in _OUTSIDE:
        a,b,extra = p
        plausible = (a,b)
        extras = {
            "content": (extra + "再打开" + name(b), "在其中" + extra + "，再调出" + name(b), "先完成" + extra + "随后进入" + name(b)),
            "unknown_app": ("再打开" + extra + "和" + name(b), "然后唤起" + extra + "及" + name(b), "之后还需启动" + extra + "与" + name(b)),
            "visual_state": ("再打开" + extra + "的窗口和" + name(b), "然后检查" + extra + "的应用并开启它和" + name(b), "其后使" + extra + "的窗口与" + name(b) + "出现"),
            "non_open": ("再" + extra + name(b), "之后对" + name(b) + "执行" + extra, "在" + name(b) + "上完成" + extra),
        }
        k = tuple(SPLITS).index(split)
        starts = ("打开" + name(a), "调出" + name(a), "启动" + name(a))
        text = ("请" if variant else "") + starts[k] + "；" + extras[family][k]
    elif family == "unknown_predecessor":
        a,b,i = p
        plausible = (a,b)
        forms = {"train": ("上一次清单第" + str(i) + "步换成" + name(a) + "，再补" + name(b) + "，别的照旧",
                           "只把之前未给出的第" + str(i) + "步改为" + name(a) + "并加" + name(b)),
                 "development": ("依照未提供的上版任务，仅令位置" + str(i) + "为" + name(a) + "并附加" + name(b),
                                 "旧清单未知，修订第" + str(i) + "项为" + name(a) + "且新增" + name(b)),
                 "calibration": ("上一事务原内容未写出；替换第" + str(i) + "窗口成" + name(a) + "，另增" + name(b),
                                 "沿用未说明的队列，仅将第" + str(i) + "位更新成" + name(a) + "并补" + name(b))}
        text = forms[split][variant]
    else:
        raise AssertionError(family)
    return text + "。", label, expected, plausible, old, excluded, context


def _make_source(split, family, payload, variant, serial, *, context_override=None, group=None):
    text, label, expected, plausible, old, excluded, context = _realize(split, family, payload, variant)
    group = group or _hash([family, payload])
    if context_override is not None:
        context = context_override
        label, expected = "unresolved_context", ()
    return SourceCase(
        f"{split}-{serial:04d}", split, family, f"{split}:{family}:{variant}", group,
        text, context, label, tuple(expected), tuple(plausible), tuple(old), tuple(excluded),
    )


def generate_sources() -> dict[str, tuple[SourceCase, ...]]:
    assigned = {}
    seen = set()
    out = {}
    for split, counts in SPLITS.items():
        rng = random.Random(SEEDS[split])
        collected = []
        groups = set()

        def new(family):
            for _ in range(10_000):
                payload = _draw(rng, family)
                # External valid/invalid source pairs belong to one semantic
                # mother group even when their version metadata differs.
                mother = "external" if family == "invalid_external" else family
                group = _hash([mother, payload])
                if group in assigned:
                    continue
                variant = rng.randrange(2)
                case = _make_source(split, family, payload, variant, len(collected)+1, group=group)
                if family in _UNRESOLVED:
                    context = rng.choice(CONTEXTS[2:]) if family == "invalid_external" else rng.choice(("valid", *CONTEXTS[2:]))
                    case = _make_source(split, family, payload, variant, len(collected)+1, group=group,
                                        context_override=context)
                if (case.text, case.context) in seen:
                    continue
                assigned[group] = split
                groups.add(group)
                seen.add((case.text, case.context))
                collected.append(case)
                return case
            raise RuntimeError("Semantic skeleton space exhausted: " + family)

        externals = []
        for i in range(counts["explicit"]):
            family = _EXPLICIT[i % len(_EXPLICIT)]
            case = new(family)
            if family == "external":
                externals.append(case)
        for i in range(counts["ambiguous"]):
            new(_AMBIGUOUS[i % len(_AMBIGUOUS)])
        for i in range(counts["outside"]):
            new(_OUTSIDE[i % len(_OUTSIDE)])
        # Context minimal pairs: same sentence and candidate, valid versus
        # invalid predecessor. Same mother group and same split, no leakage.
        paired = min(len(externals), counts["unresolved_context"])
        for valid in externals[:paired]:
            context = rng.choice(CONTEXTS[2:])
            key = (valid.text, context)
            assert key not in seen and valid.skeleton in groups
            seen.add(key)
            collected.append(SourceCase(
                f"{split}-{len(collected)+1:04d}", split, valid.family,
                valid.realization_family, valid.skeleton, valid.text, context,
                "unresolved_context", (), valid.expected, (), (),
            ))
        for i in range(counts["unresolved_context"] - paired):
            new(_UNRESOLVED[i % len(_UNRESOLVED)])
        rng.shuffle(collected)
        out[split] = tuple(collected)
    return out


def candidates(case: SourceCase) -> tuple[CandidateCase, ...]:
    expected = case.expected
    plans = {}
    def add(plan, mutation):
        plan = tuple(plan)
        if not 1 <= len(plan) <= MAX_PLAN or any(x not in APPS for x in plan):
            return
        if expected and plan == expected and mutation != "exact":
            return
        plans.setdefault(plan, set()).add(mutation)

    if expected:
        add(expected, "exact")
        # Prioritize high-impact edits and same-bag counterfactuals.
        if case.old:
            add(case.old + expected, "revoked_prefix")
            add(case.old, "old_only")
        if case.excluded:
            add((case.excluded[0],) + expected, "excluded_insert")
        if len(expected) > 1:
            repeated_index = next((i for i, a in enumerate(expected) if expected.count(a) > 1), 0)
            add(expected[:repeated_index] + expected[repeated_index+1:], "drop")
            i = next((i for i in range(len(expected)-1) if expected[i] != expected[i+1]), None)
            if i is not None:
                add(expected[:i] + (expected[i+1], expected[i]) + expected[i+2:], "swap_same_bag")
            repeated = next((a for a in expected if expected.count(a) > 1), None)
            neighbor = next((a for a in expected if a != repeated), None)
            if repeated and neighbor:
                i = expected.index(repeated)
                add(expected[:i] + (neighbor,) + expected[i+1:], "borrow_count")
        add(expected + (expected[0],), "duplicate_insert")
        other = next((a for a in APPS if a not in expected), APPS[0])
        add((other,) + expected, "other_insert")
        add((other,) + expected[1:], "substitute")
        add(tuple(reversed(expected)), "reverse_order")
        add((expected[0],), "first_only")
    else:
        base = case.plausible
        add(base, "plausible_unresolved")
        add(base[::-1], "alternative_order")
        if base:
            add((base[0],), "partial_candidate")
            add(base + (base[0],), "extra_candidate")
            add(base[1:], "missing_candidate")
            add((base[-1],), "other_candidate")
        other = next((a for a in APPS if a not in base), APPS[0])
        add((other,), "unrelated_candidate")
        add((other,) + base, "unrelated_insert")
    # One exact plus at most eight wrong examples. Preserve original
    # mutation categories even when edits coincide.
    cap = 9 if expected else 8
    rows = []
    for plan, mutations in list(plans.items())[:cap]:
        label = "exact" if expected and plan == expected else "wrong" if expected else "unresolved"
        rows.append(CandidateCase(case.id, plan, label, tuple(sorted(mutations))))
    return tuple(rows)


def split_manifest(sources):
    all_groups = {}
    seen_context_text = set()
    out = {}
    for split, cases in sources.items():
        counts = Counter(s.semantic_label for s in cases)
        assert dict(counts) == SPLITS[split]
        pair_groups = defaultdict(list)
        families = set()
        for s in cases:
            assert s.split == split and s.realization_family.startswith(split + ":")
            assert all_groups.setdefault(s.skeleton, split) == split
            assert (s.text, s.context) not in seen_context_text
            seen_context_text.add((s.text, s.context))
            pair_groups[s.skeleton].append(s)
            families.add(s.realization_family)
        for group in pair_groups.values():
            assert len(group) in (1, 2)
            if len(group) == 2:
                a,b = sorted(group, key=lambda s: s.context != "valid")
                assert a.text == b.text and a.context == "valid" and b.context != "valid"
                assert a.expected == b.plausible and b.semantic_label == "unresolved_context"
        rows = [(s, p) for s in cases for p in candidates(s)]
        assert len({(s.text,s.context,p.plan) for s,p in rows}) == len(rows)
        out[split] = {
            "sources": len(cases), "groups": len(pair_groups), "paired_context_groups": sum(len(g)==2 for g in pair_groups.values()),
            "realization_families": len(families), "semantic_labels": dict(counts),
            "candidate_rows": len(rows), "candidate_labels": dict(Counter(p.label for _,p in rows)),
            "same_bag_wrong_candidates": sum(p.label=="wrong" and Counter(s.expected)==Counter(p.plan) for s,p in rows),
            "source_family_counts": dict(Counter(s.family for s in cases)),
            "sha256": _hash([{"source": asdict(s), "candidates": [asdict(p) for p in candidates(s)]} for s in cases]),
        }
    source_sets = {split: {s.text for s in cases} for split, cases in sources.items()}
    plan_sets = {split: {s.expected for s in cases if s.expected} for split, cases in sources.items()}
    names = list(sources)
    for i, a in enumerate(names):
        for b in names[i+1:]:
            if source_sets[a] & source_sets[b]:
                raise AssertionError("Exact source text leaked between splits")
            out[a].setdefault("shared_explicit_plan_values_with", {})[b] = len(plan_sets[a] & plan_sets[b])
            out[b].setdefault("shared_explicit_plan_values_with", {})[a] = len(plan_sets[a] & plan_sets[b])
    return out


if __name__ == "__main__":
    print(json.dumps(split_manifest(generate_sources()), indent=2))
