"""T2. Independent tests of equal-budget causal onset retention. 'verify' is stdlib-only."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import gzip
from itertools import product
import json
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from .clock_audit_report import compare, pair_base, DRAW_SEED, DRAWS
from .score_language_fast import check, digest, read, save, tabulate, unpack


PLAN = "0be87627b3575cab155d8f93f56951bb69e4b01d452780931ddeabfb8f2a6483"
WRITER = "d6c07289aa8d3f880ea4cde9a0fd1dcfa1bcaccd97d85c0dd6c4fe90d5421e18"
ROOT = Path("openskydive/revision_memory")
JUDGE = Path("artifacts/judge")
MEM = Path("artifacts/memory/robust")
TRAIN = Path("artifacts/time/train01")
LOCK = JUDGE / "onset-lock.json"
OFFSETS = (500, 1000, 1500)
QUESTIONS = tuple(product(OFFSETS, (100, 200)))
DOMAINS = ("base", "camera")
KEYS = ("onset", "nearest", "offset", "learned", "uniform", "oracle")
GROUPS = {"opposite": (1, 2), "same": (0, 3)}
TESTS = ("offset", "nearest", "learned")
SPLITS = {"dev": (221000, 12, "dev"), "formal": (220000, 48, "regular")}
BATCH = 16
LIMIT = 23088


def manifest():
    import numpy as np
    import torch
    paths = [ROOT / f"{name}.py" for name in (
        "scenario", "memory", "memory_episode", "memory_shared", "memory_reader", "memory_robust",
        "eval_robust", "time_gate", "clock_scene", "onset_memory", "clock_audit_onset",
        "clock_audit_report", "score_language_fast")]
    paths.extend(Path("research") / f"{name}.zh-CN.md" for name in (
        "REVISION_EVAL_ONSET", "REVISION_ONSET_REGISTER"))
    paths.extend([MEM / "79501.pt", MEM / "trained.json", TRAIN / "training.json",
                  Path("artifacts/time/offset01.json"), *(TRAIN / f"{k}.pt" for k in (731351,731352,731353))])
    files = {p.as_posix(): digest(p) for p in paths}
    check(files["research/REVISION_EVAL_ONSET.zh-CN.md"] == PLAN, "Changed T2 protocol")
    check(files[(ROOT / "onset_memory.py").as_posix()] == WRITER, "Changed onset writer")
    check(files[(MEM / "79501.pt").as_posix()] == read(MEM / "trained.json")["weights"]["79501.pt"],
          "Changed M5 weight")
    check(read(Path("artifacts/time/offset01.json"))["offset_ms"] == 32, "Offset mismatch")
    return dict(files=files, queries=list(map(list, QUESTIONS)), batch=BATCH, state_bytes=LIMIT,
                numpy=np.__version__, torch=str(torch.__version__), device="cpu", threads=1,
                seed=DRAW_SEED, draws=DRAWS, primary="camera/opposite/onset-offset")


def prove_budget():
    """Enumerate schedule extrema before sampling any scenes. No rejection sampling."""
    cases = 0
    for w, v, gap in product(range(1, 5), range(1, 5), range(9)):
        for a in range(1, 24 - gap - w - v):
            c = a + w + gap
            for age, jitter, h in product(OFFSETS, (-35, 35), (80, 144)):
                mid = -age + 150 + jitter
                u, z = mid - h, mid + h
                check(u + 1900 >= 4*a and z-u >= 4*(c-a) and -35-z >= 4*(23-c), "Infeasible schedule")
                check(100-age < mid < 200-age, "Query does not switch")
                cases += 1
    return cases


def streams(split):
    import numpy as np
    from .clock_scene import _event, _intervals
    from .memory_episode import make_episode
    from .eval_robust import camera, unchanged_payload
    first, n, domain = SPLITS[split]
    order = np.random.default_rng(np.random.SeedSequence([220817, first]))
    strata = np.empty(n, dtype=np.int64)
    for turn in range(4):
        strata[turn::4] = order.permutation(np.tile(OFFSETS, n // 12))
    for k in range(n):
        seed, age = first+k, int(strata[k])
        ps = [make_episode(seed, h, domain) for h in range(4)]
        groups = ps[0].evidence
        a, b, c, d = (g[i] for g in groups for i in (0, -1))
        rng = np.random.default_rng(np.random.SeedSequence([220818, seed]))
        mid = -age + 150 + int(rng.integers(-35, 36))
        h = int(rng.integers(80, 145))
        u, z = mid-h, mid+h
        start, end = -int(rng.integers(1900, 2601)), -int(rng.integers(15, 36))
        one = _event(rng, b-a, z-u-4*(c-b))
        two = _event(rng, d-c, end-z-4*(23-d))
        gaps = np.concatenate((_intervals(rng, a, u-start), one, _intervals(rng, c-b, z-u-int(one.sum())),
                               two, _intervals(rng, 23-d, end-z-int(two.sum()))))
        pts = np.r_[start, start+gaps.cumsum()].astype(np.int64)
        check(len(pts)==24 and (pts[a], pts[c], pts[-1])==(u,z,end) and gaps.min()>=4, "Clock drift")
        for p in ps:
            check(p.evidence==groups and np.array_equal(p.current, ps[0].current), "Different scene")
            raw = np.concatenate((p.frames, p.current[None]))
            unchanged_payload(raw, seed)
            for view in DOMAINS:
                pixels = camera(raw, np.full(25, seed), view)
                record = dict(seed=seed, age=age, h=int(p.history), view=view, pts=pts.tolist(),
                              span=[a,b,c,d], steps=[])
                yield record, pixels


@contextmanager
def observe(net):
    """Capture scores at the supervisor only, with no extra model calls."""
    log = defaultdict(list)
    original = net.complement
    def observe_complement(code):
        result = original(code)
        log["complement"].append(result)
        return result
    def record(name):
        def tap(module, args, output):
            log[name].append(output)
        return tap
    hooks = [part.register_forward_hook(record(name)) for name,part in
             (("trunk",net.trunk[0]), ("fingerprint",net.fingerprint), ("quality",net.single))]
    try:
        with patch.object(net, "complement", new=observe_complement):
            yield log
    finally:
        for hook in hooks:
            hook.remove()


def paired_step(writers, log, images, elapsed, t):
    import torch
    outputs = []
    for w in writers:
        log.clear()
        w.push(images, elapsed)
        fields = {k for k,v in vars(w).items() if isinstance(v, torch.Tensor)}
        expected = {"images","stamps","clock","indices" if w is writers[0] else "onsets"}
        check(fields == expected and w.step_count==t+1 and w.state_bytes()==len(images)*LIMIT,
              "Unexpected persistent state")
        check(sum(getattr(w,k).untyped_storage().nbytes() for k in fields)==len(images)*LIMIT,
              "Backing store exceeds payload")
        check((not log) if t<2 else (len(log)==4 and all(len(x)==1 for x in log.values())),
              "Network call count changed")
        outputs.append({name:v[0] for name,v in log.items()})
    old, new = writers
    check(all(torch.equal(getattr(old,k), getattr(new,k)) for k in ("images","clock","stamps")),
          "Different memory contents")
    check(all(torch.equal(v,outputs[1][k]) for k,v in outputs[0].items()), "Different scoring inputs")
    if t<2:
        return [0]*len(images)
    q = outputs[0]["quality"].squeeze(-1).sigmoid()
    i, j = [0,0,1], [1,2,2]
    match = (q[:,i]>.5) & (q[:,j]>.5) & (outputs[0]["complement"][:,i,j].sigmoid()<.5)
    return (match.long()*torch.tensor([1,2,4])).sum(1).tolist()


def batch(memory, gate, rows):
    import numpy as np
    from .onset_memory import OnsetMemory
    data = np.stack([x for _,x in rows])
    records = [r for r,_ in rows]
    pts = np.array([x["pts"] for x in records],dtype=np.int64)
    elapsed = pts - pts[:,:1]
    n = len(rows)
    updated = OnsetMemory(memory)
    old, new = (m.new_writer(batch=n) for m in (memory,updated))
    with observe(old.net) as log:
        for t in range(24):
            bits = paired_step((old,new), log, data[:,t], elapsed[:,t], t)
            indices = old.indices.numpy()
            for k,r in enumerate(records):
                idx = indices[k,:min(t+1,2)]
                stamps = new.stamps[k,:len(idx)].numpy()
                onset = new.onsets[k,:len(idx)].numpy()
                check(np.array_equal(elapsed[k,idx], stamps) and np.array_equal(data[k,idx],new.images[k,:len(idx)].numpy()),
                      "Cache index did not reproduce the retained image")
                source = np.searchsorted(elapsed[k],onset)
                check((source<=idx).all() and np.array_equal(elapsed[k,source],onset), "Future or unseen time")
                r["steps"].append([bits[k], *idx.tolist(), *source.tolist()])
    images, stamps, idx = old.snapshot()
    saved, real, early = new.snapshot()
    latest = stamps + pts[:,:1]
    original = memory.batch_read(images,latest,data[:,-1])
    candidate = updated.batch_read(saved,real+pts[:,:1],data[:,-1])
    check(np.array_equal(original,candidate), "Reader changed")
    uniform = pts[:,:1] + idx.astype(np.float64)*(pts[:,23:] - pts[:,:1])/23
    query = np.array([arrival-age for age,arrival in QUESTIONS])
    delta = np.stack((latest,uniform))[:,:,None,:] - query[None,None,:,None]
    choices = gate.votes(delta.reshape(-1,2)).mean(1).argmax(-1).reshape(2,n,6)
    for k,r in enumerate(records):
        r.update(direction=original[k].argmax(-1).tolist(), learned=choices[0,k].tolist(),
                 uniform=choices[1,k].tolist())
    return records


def trace(r):
    """Rebuild every inheritance independently using just the three observed direct-match bits."""
    pts, span = r["pts"], r["span"]
    a,b,c,d = span
    check(1<=a<=b<c<=d<23 and b-a<=3 and d-c<=3 and c-b<=9, "Invalid event intervals")
    check(len(pts)==24 and -2600<=pts[0]<=-1900 and -35<=pts[-1]<=-15 and
          all(y-x>=4 for x,y in zip(pts,pts[1:])), "Illegal PTS")
    mid, half = (pts[a]+pts[c])/2, (pts[c]-pts[a])/2
    check(abs(mid+r["age"]-150)<=35 and 80<=half<=144, "Unexpected onset midpoint")
    check(len(r["steps"])==24, "Incomplete stream")
    def event(i):
        return 0 if a<=i<=b else (1 if c<=i<=d else -1)
    counts = Counter()
    previous = {}
    for t,step in enumerate(r["steps"]):
        length = min(t+1,2)
        bits, idx, src = step[0], step[1:length+1], step[length+1:]
        pool = dict(previous)
        pool[t] = t
        check(len(idx)==len(src)==length and idx==sorted(set(idx)) and set(idx)<=pool.keys(),
              "Bad cache transition")
        check(0<=bits<8 and (t>=2 or bits==0), "Unexpected direct matches")
        for index,source in zip(idx,src):
            target = sorted(pool).index(index)
            witnesses = [pool[index]]
            for bit,(i,j) in enumerate(((0,1),(0,2),(1,2))):
                if j==target and bits & (1<<bit):
                    witnesses.append(pool[sorted(pool)[i]])
            check(source==min(witnesses) and 0<=source<=index<=t, "Unjustified inherited timestamp")
            if source<pool[index]:
                key = ("to_background" if event(index)<0 else "from_background" if event(source)<0
                       else "cross" if event(index)!=event(source) else "same_event")
                counts[key] += 1
        previous = dict(zip(idx,src))
    errors = []
    for index,source in previous.items():
        which = event(index)
        if which<0:
            continue
        first = (a,c)[which]
        errors.append((abs(pts[index]-pts[first]), abs(pts[source]-pts[first])))
        counts["early_background"] += int(event(source)<0)
        counts["early_other"] += int(event(source)>=0 and event(source)!=which)
    ids = [event(i) for i in previous]
    counts["both"] = int(ids==[0,1])
    counts["both_directions"] = int(r["direction"]==list(divmod(r["h"],2)))
    raw = [pts[i] for i in previous]
    estimated = [pts[i] for i in previous.values()]
    counts["equal"] = int(estimated[0]==estimated[1])
    counts["reversed"] = int(estimated[0]>estimated[1])
    return ids,raw,estimated,counts,errors


def judge(r):
    ids, raw, estimated, counts, errors = trace(r)
    a,_,c,_ = r["span"]
    truth = [r["pts"][a],r["pts"][c]]
    check(len(r["direction"])==2 and set(r["direction"])<={0,1}, "Direction output invalid")
    check(all(len(r[k])==6 and set(r[k])<={0,1} for k in ("learned","uniform")), "Gate output invalid")
    result = {k:[] for k in KEYS}
    labels = defaultdict(list)
    for i,(age,arrival) in enumerate(QUESTIONS):
        query = arrival-age
        def near(when,bias=0):
            return int(abs(when[1]-query-bias) < abs(when[0]-query-bias))
        target = near(truth)
        check(2*query!=sum(truth), "Tie in ground truth")
        labels[age].append(target)
        choices = dict(onset=near(estimated),nearest=near(raw),offset=near(raw,32),
                       learned=r["learned"][i],uniform=r["uniform"][i],oracle=target)
        for method,j in choices.items():
            result[method].append((ids[j]==target, j==target,
                                   r["direction"][j]==divmod(r["h"],2)[target]))
    check([age for age,events in labels.items() if len(set(events))==2]==[r["age"]],
          "Wrong reference switches")
    return counts,errors,result


def summarize(records,split):
    first,n,_ = SPLITS[split]
    keys = set(product(range(first, first+n), range(4), DOMAINS))
    schedules = {}
    per = defaultdict(dict)
    for r in records:
        seed,h,view = r["seed"],r["h"],r["view"]
        check((seed,h,view) in keys,"Duplicate or missing trial")
        keys.remove((seed,h,view))
        clock = (r["age"],r["pts"],r["span"])
        check(schedules.setdefault(seed,clock)==clock, "Scene identity mismatch")
        group = "opposite" if h in (1,2) else "same"
        per[view,group][seed,h] = judge(r)
    check(not keys and Counter((s%4,c[0]) for s,c in schedules.items()) ==
          {(i,a):n//12 for i in range(4) for a in OFFSETS}, "Unbalanced scenes")
    diag,rates,totals = [],[],{}
    for view,group in product(DOMAINS,GROUPS):
        subset = per[view,group]
        counts = sum((c for c,_,_ in subset.values()),Counter())
        errors = [e for _,values,_ in subset.values() for e in values]
        stats = dict(view=view,group=group,histories=len(subset),covered_images=len(errors))
        for name in ("both","both_directions","same_event","from_background","cross","to_background",
                     "early_background","early_other","equal","reversed"):
            stats[name] = counts[name]
        for i,kind in enumerate(("raw","estimated")):
            value = [e[i] for e in errors]
            stats[kind+"_exact"] = value.count(0)
            stats[kind+"_mae"] = mean(value) if value else ""
            stats[kind+"_max"] = max(value,default="")
        diag.append(stats)
        for method in KEYS:
            for axis,label in enumerate(("event","ordinal","direction")):
                scene = Counter()
                hit = 0
                per_age = Counter()
                for (s,h),(_,_,answers) in subset.items():
                    success = [item[axis] for item in answers[method]]
                    hit += sum(success)
                    scene[s] += int(all(success))
                    for (age,_),x in zip(QUESTIONS,success):
                        per_age[age] += x
                rates.append(dict(view=view,group=group,method=method,axis=label,
                                  single=hit,six=sum(scene.values()),twelve=sum(k==2 for k in scene.values()),
                                  **{"age_"+str(k):per_age[k] for k in OFFSETS}))
                if (view,group,label)==("camera","opposite","event"):
                    totals[method] = dict(scene)
    return diag,rates,totals


def validate(out):
    record = read(out/"verified.json")
    check(record["protocol"]==PLAN and record["writer"]==WRITER and record["bytes_per_stream"]==LIMIT,
          "T2 registration mismatch")
    for name,value in record["files"].items():
        check(Path(name).name==name and digest(out/name)==value, "Changed evidence file")
    split = record["split"]
    with gzip.open(out/"streams.jsonl.gz","rt",encoding="utf-8") as f:
        rows = [json.loads(x) for x in f]
    check(len(rows)==record["streams"] and len(rows)*24==record["steps"] and
          record["paired_score_batches"]==22*(len(rows)//BATCH), "Incorrect cost")
    diagnostics,rates,totals = summarize(rows,split)
    for name,table in (("diagnostics",diagnostics),("rates",rates)):
        check(unpack(out/(name+".csv"))==[{k:str(v) for k,v in row.items()} for row in table],
              "Aggregates do not match")
    if split=="formal":
        tests = read(out/"paired.json")
        for baseline in TESTS:
            expected,_ = pair_base(totals["onset"],totals[baseline],2)
            check(all(v==tests[baseline][k] for k,v in expected.items()), "Paired score mismatch")
    print(f"Verified {len(rows)} streams, {24*len(rows)} cache transitions, {len(rows)*6} six-query items,"
          f" {len(rates)} method and axis totals")


def run(out,split,lock):
    from .memory_robust import load_robust
    from .time_gate import load_gate
    check(not out.exists(), "Do not replace a prior run")
    out.mkdir(parents=True)
    gate = load_gate()
    memory = load_robust(MEM / "79501.pt","full_aug")
    records,items = [],[]
    for x in streams(split):
        items.append(x)
        if len(items)==BATCH:
            records.extend(batch(memory,gate,items))
            items.clear()
    check(not items,"Ragged batch")
    data = "".join(json.dumps(x,separators=(",",":"))+"\n" for x in records)
    (out/"streams.jsonl.gz").write_bytes(gzip.compress(data.encode(),mtime=0))
    diag,rates,totals = summarize(records,split)
    tabulate(out/"diagnostics.csv",diag)
    tabulate(out/"rates.csv",rates)
    if split=="formal":
        save(out/"paired.json",{k:compare(totals["onset"],totals[k],2) for k in TESTS})
    save(out/"verified.json",dict(protocol=PLAN,writer=WRITER,source=digest(Path(__file__)),lock=lock,split=split,
                                 bytes_per_stream=LIMIT,streams=len(records),steps=len(records)*24,
                                 paired_score_batches=len(records)//BATCH*22,batch=BATCH,
                                 seed=DRAW_SEED,draws=DRAWS if split=="formal" else 0,
                                 files={p.name:digest(p) for p in sorted(out.iterdir())}))
    validate(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("dev","formal","verify"))
    parser.add_argument("--out",type=Path)
    parser.add_argument("--lock",type=Path,default=LOCK)
    args = parser.parse_args()
    development = args.mode=="dev"
    out = args.out or (JUDGE/"onset-dev" if development else Path("research/revision_evidence/clock_onset"))
    if args.mode=="verify":
        validate(out)
        return
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    signature = manifest()
    signature["extreme_layouts"] = prove_budget()
    if development:
        check(not args.lock.exists(), "Do not overwrite a prior lock")
        run(out,args.mode,None)
        signature["development"] = digest(out/"verified.json")
        save(args.lock,signature)
        print("Locked T2",digest(args.lock))
    else:
        sealed = read(args.lock)
        expected = sealed.pop("development")
        check(expected==digest(JUDGE/"onset-dev"/"verified.json") and sealed==signature,
              "Unsealed T2 run")
        run(out,args.mode,digest(args.lock))


if __name__=="__main__":
    main()
