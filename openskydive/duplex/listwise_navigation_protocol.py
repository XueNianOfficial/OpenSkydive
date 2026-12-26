"""Data-independent formal mother allocation for the preregistered listwise audit.

No expression templates or evaluation answers are loaded. Calibration
language is intentionally unavailable to the model developer. This utility
only fixes finite semantic pools, group IDs, allocation and formal plans.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
from itertools import combinations, permutations, product
import json
from pathlib import Path

from . import APP_NAMES

ROOT = Path(__file__).resolve().parents[2]
SPEC_PATH = ROOT / "research" / "duplex_listwise_verifier_preregistration.json"
SPLITS = ("train", "development", "calibration")
APPS = tuple(APP_NAMES)
EXTERNAL = frozenset(("EXTERNAL_FULL", "EXTERNAL_PARTIAL"))


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",",":")).encode("utf-8")


def _sha(value):
    return hashlib.sha256(_canonical(value)).hexdigest()


@dataclass(frozen=True)
class Mother:
    family: str
    roles: tuple[str,...]
    n: int | None = None
    k: int | None = None
    outside_kind: str | None = None
    unknown_app: str | None = None

    @property
    def id(self):
        return _sha(asdict(self))


def spec():
    return json.loads(SPEC_PATH.read_text(encoding="utf-8"))


def mothers(family, *, outside_kind=None, unknown_apps=()):
    if family in ("SEQ2","TEMPORAL_NEG","EXTERNAL_FULL","AMB_COUNT"):
        return tuple(Mother(family,p) for p in permutations(APPS,2))
    if family == "SEQ3":
        return tuple(Mother(family,p) for p in permutations(APPS,3))
    if family in ("LOCAL_REPEAT_AB","LOCAL_REPEAT_BA","GROUP_REPEAT"):
        return tuple(Mother(family,p,n=n) for p,n in product(permutations(APPS,2),(2,3)))
    if family == "EXCLUDE":
        return tuple(Mother(family,p) for p in permutations(APPS,3))
    if family in ("LOCAL_FULL_RESET","AMB_SCOPE"):
        return tuple(Mother(family,p) for p in permutations(APPS,4))
    if family in ("LOCAL_PARTIAL","EXTERNAL_PARTIAL"):
        return tuple(Mother(family,p,k=k) for p,k in product(permutations(APPS,4),(1,2,3)))
    if family == "AMB_ORDER":
        return tuple(Mother(family,tuple(sorted(p))) for p in combinations(APPS,2))
    if family == "AMB_CHOICE":
        return tuple(Mother(family,(a,*sorted(p))) for a in APPS
                     for p in combinations((b for b in APPS if b!=a),2))
    if family == "OUTSIDE":
        if outside_kind == "unknown_app":
            return tuple(Mother(family,(a,),outside_kind=outside_kind,unknown_app=x)
                         for a,x in product(APPS,unknown_apps))
        if outside_kind in ("content","non_open","visual_state"):
            return tuple(Mother(family,p,outside_kind=outside_kind) for p in permutations(APPS,2))
        raise ValueError("OUTSIDE must have a frozen subtype")
    if family == "UNRESOLVED_OLD":
        return tuple(Mother(family,(a,),k=k) for a,k in product(APPS,(1,2,3)))
    raise ValueError(family)


def gold_plan(mother: Mother, *, context_valid=True):
    f,p=mother.family,mother.roles
    if f in EXTERNAL and not context_valid:
        return None
    if f in ("SEQ2","SEQ3","EXTERNAL_FULL"):
        return p
    if f=="LOCAL_REPEAT_AB":
        a,b=p
        return (a,)*mother.n+(b,)
    if f=="LOCAL_REPEAT_BA":
        a,b=p
        return (b,)+(a,)*mother.n
    if f=="GROUP_REPEAT":
        return p*mother.n
    if f=="EXCLUDE":
        return p[:2]
    if f=="TEMPORAL_NEG":
        return p[::-1]
    if f=="LOCAL_FULL_RESET":
        return p[2:]
    if f in ("LOCAL_PARTIAL","EXTERNAL_PARTIAL"):
        i=mother.k-1
        return p[:i]+(p[3],)+p[i+1:3]
    return None


@dataclass(frozen=True)
class PlanList:
    variant: str
    plans: tuple[tuple[str,...],...]
    mutations: tuple[tuple[str,...],...]
    target: int  # 0..7 plan index, or 8 = separate null


def candidate_lists(mother: Mother, *, context_valid=True):
    """Frozen bounded injected candidates. No model/execution fields are involved."""
    gold = gold_plan(mother)
    p, f = mother.roles, mother.family
    alternatives = {}
    def add(plan, tag):
        plan=tuple(plan)
        if 1<=len(plan)<=8 and all(a in APPS for a in plan) and plan != gold:
            alternatives.setdefault(plan,set()).add(tag)
    if gold is not None:
        if f in ("LOCAL_FULL_RESET","LOCAL_PARTIAL","EXTERNAL_PARTIAL"):
            old = p[:2] if f=="LOCAL_FULL_RESET" else p[:3]
            add(old+gold,"revoked_prefix")
            add(old,"old_only")
        if f=="EXCLUDE":
            add((p[2],)+gold,"excluded_insert")
        if f=="TEMPORAL_NEG":
            add(p,"temporal_negation_order")
        if f=="GROUP_REPEAT":
            add(p,"drop_group_repeat")
            add((p[0],)*mother.n+(p[1],)*mother.n,"group_count_transfer")
        repeated=next((a for a in gold if gold.count(a)>1),None)
        if repeated:
            i=gold.index(repeated)
            other=next((a for a in gold if a!=repeated),None)
            if other:
                add(gold[:i]+(other,)+gold[i+1:],"borrow_count")
            add(gold[:i]+gold[i+1:],"drop_repeat")
        if len(gold)>1:
            add(gold[:-1],"drop")
            i=next((i for i in range(len(gold)-1) if gold[i]!=gold[i+1]),None)
            if i is not None:
                add(gold[:i]+(gold[i+1],gold[i])+gold[i+2:],"swap_same_bag")
        add(gold+(gold[0],),"duplicate_insert")
        other=next((a for a in APPS if a not in gold),APPS[0])
        add((other,)+gold[1:],"target_substitution")
        add(tuple(reversed(gold)),"reverse_order")
        add((other,)+gold,"unrelated_insert")
        add((gold[0],),"first_only")
    else:
        if f=="AMB_ORDER":
            add(p,"plausible_order");add(p[::-1],"alternative_order")
        elif f=="AMB_COUNT":
            for n in range(1,5):
                add((p[0],)*n+(p[1],),"plausible_count")
        elif f=="AMB_CHOICE":
            add((p[0],p[1]),"alternative_choice");add((p[0],p[2]),"alternative_choice")
        elif f=="AMB_SCOPE":
            for k in range(3):
                add(p[:k]+(p[3],)+p[k+1:3],"alternative_scope")
            add(p[:3],"old_only")
        else:
            add(p,"plausible_partial")
        for a in p:
            add((a,),"single_guess")
        add(tuple(reversed(p)),"alternative_order")
        other=next((a for a in APPS if a not in p),APPS[0])
        add((other,)+p,"unrelated_insert")
    # Deterministic filler only after targeted hard negatives; every such
    # case remains tagged so a report does not call filler a semantic proof.
    for n in range(1,9):
        for q in product(APPS,repeat=n):
            if len(alternatives)>=8:
                break
            add(q,"filler")
        if len(alternatives)>=8:
            break
    wrong=list(alternatives)[:8]
    assert len(wrong)==8 and len(set(wrong))==8 and gold not in wrong
    def ordered(plans,variant,target):
        plans=tuple(sorted(plans,key=lambda q:_sha([mother.id,variant,q])))
        labels=tuple(("exact",) if q==gold else tuple(sorted(alternatives[q])) for q in plans)
        return PlanList(variant,plans,labels,plans.index(gold) if target else 8)
    if gold is None:
        return (ordered(wrong,"nonexplicit",False),)
    faithful=ordered([gold,*wrong[:7]],"faithful",True)
    if f in EXTERNAL and not context_valid:
        # Identical list and index order; only the null target changes.
        return (PlanList(faithful.variant,faithful.plans,faithful.mutations,8),)
    return (faithful,ordered(wrong,"withheld_gold",False))


def allocate(config=None):
    cfg=spec() if config is None else config
    out={name:[] for name in SPLITS}
    salt=cfg["assignment_salt"]
    def fill(pool, quotas):
        ordered=sorted(pool,key=lambda m:hashlib.sha256((salt+"\x00"+m.id).encode("utf-8")).hexdigest())
        if len({m.id for m in pool})!=len(pool) or len(ordered)<sum(quotas):
            raise ValueError("Insufficient unique formal mothers")
        cursor=0
        for split,quota in zip(SPLITS,quotas,strict=True):
            out[split].extend(ordered[cursor:cursor+quota])
            cursor+=quota

    for family,quotas in cfg["families"].items():
        if family=="OUTSIDE":
            for i,kind in enumerate(cfg["outside_kinds"]):
                fill(mothers(family,outside_kind=kind,unknown_apps=cfg["unknown_app_names"]),
                     [row[i] for row in cfg["outside_allocations"]])
        else:
            fill(mothers(family),quotas)
    assert [len(out[s]) for s in SPLITS]==cfg["mother_counts"]
    assert len({m.id for mothers_ in out.values() for m in mothers_})==sum(map(len,out.values()))
    return {s:tuple(vals) for s,vals in out.items()}


def manifest(allocation, config=None):
    cfg=spec() if config is None else config
    result={}
    for split,m in allocation.items():
        ext=sum(x.family in EXTERNAL for x in m)
        realizations=2 if split=="train" else 1
        expected_rows=(len(m)+ext)*realizations
        assert expected_rows<=cfg["maximum_source_rows"][SPLITS.index(split)]
        explicitly_resolved=sum(gold_plan(x) is not None for x in m)
        result[split]={
            "mothers":len(m),"explicit_formal_mothers":explicitly_resolved,
            "external_mothers":ext,"max_realizations_per_mother":realizations,
            "expected_sources_before_review_and_dedup":expected_rows,
            "formal_family_counts":dict(sorted(Counter(x.family for x in m).items())),
            "mother_id_list_sha256":_sha([x.id for x in m]),
            "formal_candidate_lists_sha256":_sha([{"mother":x.id,"lists":[asdict(y) for y in candidate_lists(x)],
                "invalid_external":[asdict(y) for y in candidate_lists(x,context_valid=False)] if x.family in EXTERNAL else []} for x in m]),
        }
    plan_sets={s:{gold_plan(x) for x in vals if gold_plan(x) is not None} for s,vals in allocation.items()}
    for a in SPLITS:
        result[a]["shared_exact_plan_values_with"]={b:len(plan_sets[a]&plan_sets[b]) for b in SPLITS if a!=b}
    return result


if __name__=="__main__":
    print(json.dumps(manifest(allocate()),indent=2))
