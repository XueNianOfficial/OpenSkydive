"""Render only independently reviewed expression templates into frozen mothers.

A/B/C loading is explicit. D rendering is the same function for a separate
evaluator with a separately provided reviewed manifest. No generic file
discovery or access to historical evaluation sets.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import string

from . import APP_NAMES
from .listwise_navigation_protocol import EXTERNAL, Mother, PlanList, allocate, candidate_lists, gold_plan, spec

ROOT = Path(__file__).resolve().parents[2]
REVIEW = ROOT/"research"/"duplex_listwise_author_review.json"
_NUM_CN={2:"两",3:"三"}
_K_CN={1:"一",2:"二",3:"三"}


@dataclass(frozen=True)
class Template:
    id: str
    role: str
    family: str
    text: str
    reference_intent: str
    rationale: str
    alias_hint: str
    outside_kind: str | None


@dataclass(frozen=True)
class Source:
    id: str
    split: str
    mother: str
    family: str
    author: str
    template_id: str
    text: str
    context: dict | None
    context_kind: str
    label: str
    expected: tuple[str,...] | None
    lists: tuple[PlanList,...]


def _canonical(value):
    return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(",",":")).encode("utf-8")


def _sha(value):
    return hashlib.sha256(_canonical(value)).hexdigest()


def _choose(values, *key):
    return values[int(_sha(key),16)%len(values)]


def _fields(text):
    names=set()
    for _,name,fmt,conversion in string.Formatter().parse(text):
        if name is not None:
            if not name.isidentifier() or fmt or conversion:
                raise ValueError("Nonliteral template placeholder")
            names.add(name)
    return names


def _compatible(template, mother):
    if template.family!=mother.family:
        return False
    fields=_fields(template.text)
    roles=set("ABCD"[:len(mother.roles)])
    # Reviewed purely symbolic slot alias: D identifies the one replacement
    # app in UNRESOLVED_OLD; the formal payload names that role A. No raw
    # author wording or intent is changed.
    allowed=set(roles)
    if mother.family=="UNRESOLVED_OLD":
        allowed.add("D")
        if not fields.intersection(("A","D")) or not fields.intersection(("K","K_cn")):
            return False
        roles=set()
    if mother.n is not None:
        allowed.update(("N","N_cn"))
        if not fields.intersection(("N","N_cn")):
            return False
    if mother.k is not None:
        allowed.update(("K","K_cn"))
        if not fields.intersection(("K","K_cn")):
            return False
    if mother.outside_kind=="unknown_app":
        allowed.add("X_OUT")
        if "X_OUT" not in fields:
            return False
    return roles<=fields and fields<=allowed and template.outside_kind==mother.outside_kind


def load_reviewed(path: Path, role: str, review: dict) -> tuple[Template,...]:
    raw=path.read_bytes()
    if raw.count(b"\r"):
        raw=raw.replace(b"\r\n",b"\n")
    item=review["files"][role]
    if hashlib.sha256(raw).hexdigest()!=item["sha256"]:
        raise ValueError("Reviewed template file digest mismatch")
    rows=[json.loads(line) for line in raw.decode("utf-8").splitlines()]
    if len(rows)!=item["reviewed_rows"] or len({r["id"] for r in rows})!=len(rows):
        raise ValueError("Reviewed author row count/identity mismatch")
    accepted=[]
    for r in rows:
        if r["id"] in review.get("semantic_exclusions",{}).get(role,()):
            raise ValueError("Semantic excluded template was delivered as reviewed")
        if r["id"] in review.get("renderer_exclusions",{}):
            continue
        outside=review.get("outside_subtypes",{}).get(r["id"],r.get("outside_kind"))
        t=Template(r["id"],role,r["family"],r["text_template"],r["reference_intent"],
                   r["rationale"],r["alias_hint"],outside)
        if t.alias_hint not in ("canonical","mixed") or (t.family=="OUTSIDE" and outside not in spec()["outside_kinds"]):
            raise ValueError("Unclassified reviewed template")
        _fields(t.text)
        accepted.append(t)
    return tuple(accepted)


def developer_templates():
    """Only the three approved roles. Calibration is never opened here."""
    review=json.loads(REVIEW.read_text(encoding="utf-8"))
    return {role:load_reviewed(REVIEW.parent/review["files"][role]["file"],role,review)
            for role in ("A","B","C")}


def _render(template,mother,cfg):
    values={}
    for field,app in zip("ABCD",mother.roles):
        names=[APP_NAMES[app]]
        if template.alias_hint=="mixed":
            names.extend(cfg["reviewed_aliases"].get(app,[]))
        values[field]=_choose(names,mother.id,template.id,field)
    if mother.family=="UNRESOLVED_OLD":
        values["D"]=values["A"]
    if mother.n is not None:
        values["N"]=str(mother.n);values["N_cn"]=_NUM_CN[mother.n]
    if mother.k is not None:
        values["K"]=str(mother.k);values["K_cn"]=_K_CN[mother.k]
    if mother.unknown_app is not None:
        values["X_OUT"]=mother.unknown_app
    return template.text.format_map(values)


def _valid_context(mother,role):
    session=mother.id[:16]+":"+role
    return {"current_session":session,"predecessor_session":session,
            "current_version":2,"predecessor_version":1,
            "submitted_at":10,"invalidated_at":20,"observed_at":30}


def _invalid_context(mother,role,cfg):
    kind=_choose(cfg["invalid_context_kinds"],mother.id,role,"invalid")
    if kind=="missing":
        return None,kind
    context=_valid_context(mother,role)
    if kind=="cross_session":
        context["predecessor_session"]+=":other"
    elif kind=="wrong_version":
        context["predecessor_version"]=0
    elif kind=="missing_invalidation":
        context["invalidated_at"]=None
    elif kind=="reversed_time":
        context["invalidated_at"]=40
    elif kind=="tied_time":
        context["invalidated_at"]=30
    else:
        raise ValueError(kind)
    return context,kind


def source_label(mother,valid):
    if gold_plan(mother,context_valid=valid) is not None:
        return "explicit"
    if mother.family.startswith("AMB_"):
        return "ambiguous"
    if mother.family=="OUTSIDE":
        return "outside"
    return "unresolved_context"


def instantiate(split: str, templates: dict[str,tuple[Template,...]], *, prior_texts=frozenset()):
    cfg=spec()
    mothers=allocate()[split]
    roles={"train":("A","B"),"development":("C",),"calibration":("D",)}[split]
    if set(templates)!=set(roles):
        raise ValueError("Only split-specific reviewed author roles are allowed")
    if any(t.role != role for role in roles for t in templates[role]):
        raise ValueError("Template author role does not match its group")
    result=[];missing=Counter();duplicates=0;collisions=0
    seen=set()
    eligible=set();used=set()
    for mother in mothers:
        for role in roles:
            pool=sorted((t for t in templates[role] if _compatible(t,mother)),key=lambda t:t.id)
            if not pool:
                missing[f"{role}:{mother.family}:{mother.outside_kind or '-'}"]+=1
                continue
            eligible.update(t.id for t in pool)
            chosen=_choose(pool,mother.id,role)
            text=_render(chosen,mother,cfg)
            context=_valid_context(mother,role) if mother.family in EXTERNAL or mother.family=="UNRESOLVED_OLD" else None
            kind="valid" if context else "none"
            contexts=[(context,kind,True)]
            if mother.family in EXTERNAL:
                other,other_kind=_invalid_context(mother,role,cfg)
                contexts.append((other,other_kind,False))
            if text in prior_texts:
                collisions+=len(contexts)
                continue
            # A paired context is never silently kept without its mate.
            keys=[(text,_sha(c)) for c,_,_ in contexts]
            if any(key in seen for key in keys):
                duplicates+=len(contexts)
                continue
            seen.update(keys);used.add(chosen.id)
            for c,ck,valid in contexts:
                result.append(Source(mother.id[:20]+":"+role+":"+ck,split,mother.id,
                                     mother.family,role,chosen.id,text,c,ck,source_label(mother,valid),
                                     gold_plan(mother,context_valid=valid),
                                     candidate_lists(mother,context_valid=valid)))
    if len(result)>cfg["maximum_source_rows"][("train","development","calibration").index(split)]:
        raise AssertionError("Source cap violated")
    groups=defaultdict(list)
    unique_pairs=set()
    for s in result:
        groups[s.mother].append(s)
        unique_pairs.update((s.id,p) for q in s.lists for p in q.plans)
    report={
        "split":split,"sources":len(result),"formal_mothers_used":len(groups),
        "templates_eligible":len(eligible),"templates_used":len(used),
        "unused_compatible_templates":sorted(eligible-used),
        "unrendered_template_ids":sorted({t.id for ts in templates.values() for t in ts}-eligible),
        "missing_family_role_mothers":dict(missing),
        "duplicate_rows_removed":duplicates,"cross_split_text_collision_rows_removed":collisions,
        "source_labels":dict(Counter(s.label for s in result)),
        "paired_invalid_context_rows":sum(s.family in EXTERNAL and s.label=="unresolved_context" for s in result),
        "candidate_lists":sum(len(s.lists) for s in result),
        "candidate_plan_memberships":sum(len(q.plans) for s in result for q in s.lists),
        "unique_source_plan_pairs":len(unique_pairs),
        "mother_counts_by_family":dict(Counter(v[0].family for v in groups.values())),
        "source_data_sha256":_sha([asdict(s) for s in result]),
    }
    return tuple(result),report


def developer_corpus():
    authors=developer_templates()
    train,t=instantiate("train",{r:authors[r] for r in ("A","B")})
    dev,d=instantiate("development",{"C":authors["C"]},prior_texts={s.text for s in train})
    assert {s.mother for s in train}.isdisjoint(s.mother for s in dev)
    assert {s.text for s in train}.isdisjoint(s.text for s in dev)
    return {"train":train,"development":dev},{"train":t,"development":d}


if __name__=="__main__":
    print(json.dumps(developer_corpus()[1],ensure_ascii=False,indent=2))
