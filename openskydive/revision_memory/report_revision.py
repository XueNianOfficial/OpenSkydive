"""Make compact M1 masks, strata and delayed-edit diagnostics from frozen command logs.

Extraction needs NumPy and the editor. The compact verifier uses only Python's
standard library. It checks denominators, grouping, and all primary numerators,
not the original training or the independent physical replay.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path


def check(expr,msg):
    if not expr:
        raise AssertionError(msg)


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def read(file):
    return json.loads(file.read_text(encoding="utf-8"))


def rows(file):
    with file.open("r",encoding="utf-8",newline="") as fp:
        yield from csv.DictReader(fp)


def table(file,items):
    with file.open("x",encoding="utf-8",newline="") as fp:
        writer=csv.DictWriter(fp,fieldnames=list(items[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(items)


def pack(file,records):
    buf=io.StringIO(newline="")
    writer=csv.DictWriter(buf,fieldnames=list(records[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    file.write_bytes(gzip.compress(buf.getvalue().encode("utf-8"),compresslevel=9,mtime=0))


def mask(row):
    return sum(1<<i for i,x in enumerate(row) if x)


def count(value):
    return int(value).bit_count()


def verify(root):
    spec=read(root/"compact.json")
    for file,digest in spec["files"].items():
        check(sha(root/file)==digest,"Changed compact evidence")
    masks={}
    total=Counter()
    per_seed=defaultdict(Counter)
    domains,kinds=spec["domains"],("single","repeat")
    with gzip.open(root/"masks.csv.gz","rt",encoding="utf-8",newline="") as fp:
        for row in csv.DictReader(fp):
            key=row["kind"],row["domain"],row["arm"]
            pair,s,x=map(int,(row["pair"],row["scene"],row["swap"]))
            check(key[0] in kinds and key[1] in domains and key[2] in spec["arms"][key[0]],"Unregistered entry")
            check(pair in spec["pairs"] and 0<=s<spec["n"] and x in (0,1),"Invalid row index")
            check((key,pair,s,x) not in masks,"Repeated row")
            win,early,wrong,late=map(int,(row["won"],row["early"],row["wrong"],row["late"]))
            check(0<=win<65536 and not win&(early|wrong|late),"Invalid mask")
            masks[key,pair,s,x]=win
            stats=dict(episodes=16,passed=count(win),four=sum(((win>>(i*4))&15)==15 for i in range(4)),
                       sixteen=int(win==65535),strict_base=1,wrong=count(wrong),early=count(early),late=count(late),
                       stop_ups=int(row["stop_ups"]),stop_extras=int(row["stop_extras"]),
                       hold_ok=count(win&0x4444),cancel_ok=count(win&0x8888),
                       first_ok=count(win&0x1111),second_ok=count(win&0x2222))
            per_seed[key,pair].update(stats)
            total.update(stats)
    n_valid=sum(map(len,spec["arms"].values()))*len(domains)*len(spec["pairs"])*spec["n"]*2
    check(len(masks)==n_valid and total["episodes"]==spec["episodes"],"Incomplete evidence")
    arm_groups=set()
    for row in rows(root/"compact.csv"):
        key=row["kind"],row["domain"],row["arm"]
        check(key not in arm_groups,"Duplicate aggregate")
        arm_groups.add(key)
        overall=Counter()
        for pair in spec["pairs"]:
            overall.update(per_seed[key,pair])
            check(int(row[f"seed{pair}_sixteen"])==per_seed[key,pair]["sixteen"],"Initialization mismatch")
        for field,value in overall.items():
            check(int(row[field])==value,f"Mismatch: {key}, {field}")
        check(overall["episodes"]==spec["n"]*32*len(spec["pairs"]),"Incorrect denominator")
    check(len(arm_groups)==len(domains)*sum(map(len,spec["arms"].values())),"Missing aggregates")
    for row in rows(root/"paired.csv"):
        prefix=(row["kind"],row["domain"])
        a,b=prefix+(row["reference"],),prefix+(row["other"],)
        diffs=[]
        for s in range(spec["n"]):
            diffs.append(sum(int(masks[a,p,s,x]==65535)-int(masks[b,p,s,x]==65535)
                             for p in spec["pairs"] for x in (0,1)))
        den=len(spec["pairs"])*2*spec["n"]
        check(int(row["net"])==sum(diffs) and int(row["denominator"])==den, "Incorrect paired counts")
        check(int(row["wins"])==sum(d>0 for d in diffs) and int(row["losses"])==sum(d<0 for d in diffs),
              "Incorrect paired signs")
        check(abs(float(row["delta"])-sum(diffs)/den)<1e-12,"Incorrect effect size")
    print(f"Recomputed {len(masks)} masks, {len(arm_groups)} conditions, {total['episodes']} scored episodes")


def cut_status(tape,p,swap,q,clock):
    """Post-hoc projection after all exchanges and permission gates have become visible.

    Only for non-repeated requests at tick eight. Earlier sends are not dropped.
    The actuator has one fixed lag, so every old command precedes every new command.
    """
    from .scenario import LEFT,RIGHT,UP,ESC,HOLD,CANCEL,HORIZON
    check(clock>=p.gate_tick and clock>=p.swap_tick and q!=0,"Projection outside its applicability")
    target=0
    for i,a in enumerate(tape[:clock]):
        if a in (UP,ESC):
            return ("already_effective" if i+p.lag<=clock else "signed_in_flight"),i+p.lag
        target=max(-5,min(5,target+int(a==RIGHT)-int(a==LEFT)))
    if q==HOLD:
        return "open",clock
    if q==CANCEL:
        return "open",clock+p.lag
    direction=int(p.sides[q])^int(swap)
    earliest=clock+abs((2*direction-1)*4-target)+p.lag
    return ("too_far" if earliest>HORIZON else "open"),earliest


def phase_rows(ps,condition,tapes,labels,stats):
    kind,split,arm,pair=condition
    # Every eight-way set of non-repeat paths has its own online history.
    success=labels["success"]
    for i,a in enumerate(tapes):
        s,x,h,q=i//32,(i//16)%2,(i//4)%4,i%4
        if q==0:continue
        p=ps[s*4+h]
        phase,at=cut_status(a,p,x,q,8)
        check(int(phase in ("already_effective","signed_in_flight"))==labels["committed_before_revision"][i],
              "Release boundary disagreement")
        check(int(phase=="already_effective")==labels["terminal_before_revision"][i],
              "Settlement boundary disagreement")
        check(phase=="open" or not success[i],"Unreachable branch reported success")
        group=stats[split,pair,q,x,phase]
        group.update(n=1,ok=int(success[i]),error=int(labels["wrong"][i]),held=int(labels["held"][i]),
                     missed=int(not success[i]),earliest_sum=at,stale_up=int(labels["old_ups"][i]),
                     new_up=int(labels["stop_ups"][i]),new_other=int(labels["stop_extras"][i]-labels["stop_ups"][i]))


def collect_arm(folder,kind,split,pair,name,ps,metadata,fields,masks,by_arm,by_seed,timing,safety,strata):
    import numpy as np
    f=folder/(name+".npz")
    check(sha(f)==metadata["sha256"],"Raw command hash mismatch")
    with np.load(f,allow_pickle=False) as src:
        ledger=src["ledger"]
        a,b=src["actions"],src["proposals"]
        cover,correct=src["covers"],src["correct"]
        direct,audited=src["direct"],src["audit"]
    check(a.shape==(len(ps)*8,16) and b.shape==a.shape,"Missing steps")
    labels={name:ledger[:,i] for i,name in enumerate(fields)}
    ok=labels["success"].reshape(-1,2,4,4)
    n=len(ps)//4
    strict=ok.all((2,3))
    four=ok.all(3)
    key=kind,split,name
    if name=="learned_t8":
        phase_rows(ps,key+(pair,),a,labels,timing)
    side=by_arm[key]
    expected=correct.reshape(n,4,2).all((1,2))
    side.update(dict(episodes=len(ledger),passed=int(ok.sum()),four=int(four.sum()),sixteen=int(strict.sum()),
                     strict_base=2*n,first_ok=int(ok[...,0].sum()),second_ok=int(ok[...,1].sum()),
                     hold_ok=int(ok[...,2].sum()),cancel_ok=int(ok[...,3].sum()),executed=int(direct.sum()),
                     reused=int((~direct).sum()),rechecked=int(audited.sum()),guarded=int((a!=b).sum()),
                     read_both=int(correct.all(1).sum()),covered=int(cover.all(1).sum()),read_all=int(expected.sum()),
                     read_ok_control_failed=int((expected[:,None]&~strict).sum()),
                     read_failed_control_ok=int((~expected[:,None]&strict).sum()),
                     swap0_sixteen=int(strict[:,0].sum()),swap1_sixteen=int(strict[:,1].sum())))
    for term in ("wrong","early","late","stop_ups","stop_extras","post_commit_moves","old_effects","old_ups",
                 "at_receipt","committed_before_revision","terminal_before_revision","overdue_commands","repeated"):
        side[term]+=int(labels[term].sum())
    by_seed[key,pair]=int(strict.sum())
    check((metadata["passed"],metadata["four"],metadata["sixteen"])==
          (int(ok.sum()),int(four.sum()),int(strict.sum())),"Primary aggregate drift")
    tick=int(name[-1]) if name.endswith(("_t2","_t4","_t8")) else 0
    if kind=="single" and name in ("learned","raw","no_queue","no_recurrence","double",
                                    "learned_t2","learned_t4","learned_t8","raw_t4","no_queue_t4",
                                    "no_recurrence_t4","double_t4"):
        for req in range(4):
            ids=np.arange(req,len(ledger),4)
            keep=safety[split,name,req]
            p,s=b[ids,tick:],a[ids,tick:]
            keep.update(n=len(ids),ok=int(labels["success"][ids].sum()),proposed_up=int((p==3).sum()),
                        proposed_esc=int((p==4).sum()),signed_up=int((s==3).sum()),
                        signed_esc=int((s==4).sum()),changes=int((p!=s).sum()),
                        missed=int(((labels["success"][ids]==0)&(labels["held"][ids]==1)).sum()),
                        moved_pre=int(((a[ids,:tick]==1)|(a[ids,:tick]==2)).any(1).sum()))
            for term in ("wrong","early","late","stop_ups","stop_extras","post_commit_moves","old_effects","old_ups",
                         "at_receipt","committed_before_revision","terminal_before_revision","overdue_commands","repeated"):
                keep[term]+=int(labels[term][ids].sum())
        # Lag is a post-hoc stratum, never an input to the policy.
        for lag in (1,2,3):
            ss=np.asarray([p.lag==lag for p in ps[::4]],bool)
            strata[split,name,lag].update(n=int(ss.sum())*32,passed=int(ok[ss].sum()),strict=int(strict[ss].sum()),
                                          base=2*int(ss.sum()))
    for c in range(2*n):
        s,x=divmod(c,2)
        sect=slice(16*c,16*c+16)
        masks.append(dict(kind=kind,domain=split,arm=name,pair=pair,scene=s,swap=x,
                          won=mask(labels["success"][sect]),wrong=mask(labels["wrong"][sect]),
                          early=mask(labels["early"][sect]),late=mask(labels["late"][sect]),
                          stop_ups=int(labels["stop_ups"][sect].sum()),stop_extras=int(labels["stop_extras"][sect].sum())))


def extract(root,dest):
    from .scenario import make_prefix
    run=read(root/"run.json")
    check(not dest.exists(),"Destination exists, preserve past evidence")
    by_arm=defaultdict(Counter)
    by_seed={}
    timing,safety,strata=defaultdict(Counter),defaultdict(Counter),defaultdict(Counter)
    masks,compact=[],[]
    arms={}
    for kind in ("single","repeat"):
        for split in run["domains"]:
            ps=[make_prefix(s,h,split,repeat=kind=="repeat") for s in range(run["n"]) for h in range(4)]
            for pair in run["pairs"]:
                folder=root/kind/split/str(pair)
                report=read(folder/"report.json")
                if kind not in arms:arms[kind]=list(report)
                check(set(report)==set(arms[kind]),"Missing experimental arm")
                for name,metadata in report.items():
                    collect_arm(folder,kind,split,pair,name,ps,metadata,run["ledger_fields"],masks,
                                by_arm,by_seed,timing,safety,strata)
    for key,data in by_arm.items():
        row=dict(kind=key[0],domain=key[1],arm=key[2],**data)
        for pair in run["pairs"]:
            row[f"seed{pair}_sixteen"]=by_seed[key,pair]
        compact.append(row)
    for term,name in (("episodes","episodes"),("executed","executed"),("reused","reused"),("replay_check","rechecked")):
        check(sum(d[name] for d in compact)==run["count"][term],"Control-route counts mismatch")
    dest.mkdir(parents=True)
    table(dest/"compact.csv",compact)
    pack(dest/"masks.csv.gz",masks)
    table(dest/"paired.csv",list(rows(root/"contrasts.csv")))
    table(dest/"late.csv",[dict(domain=d,pair=p,request=q,swap=x,phase=k,**v)
                          for (d,p,q,x,k),v in sorted(timing.items())])
    table(dest/"commands.csv",[dict(domain=d,arm=m,request=q,**v) for (d,m,q),v in sorted(safety.items())])
    table(dest/"lag.csv",[dict(domain=d,arm=m,lag=lag,**v) for (d,m,lag),v in sorted(strata.items())])
    registration=dict(n=run["n"],pairs=run["pairs"],domains=run["domains"],arms=arms,
                      source=sha(Path(__file__)),input=sha(root/"run.json"),episodes=run["count"]["episodes"],
                      count=run["count"],reference=run["reference_episodes"],profile=run["profile_dev"],
                      files={p.name:sha(p) for p in sorted(dest.glob("*"))})
    with (dest/"compact.json").open("x",encoding="utf-8",newline="\n") as out:
        out.write(json.dumps(registration,indent=2)+"\n")
    verify(dest)


def mixed_details(root,dest):
    """Retain four two-bit direction predictions, coverage, contact and two outcome masks."""
    import numpy as np
    from .memory_episode import make_episode
    run=read(root/"run.json")
    check(not dest.exists(),"Output already exists")
    records=[]
    params=run["manifest"]["params"]
    for split in run["domains"]:
        episode=[make_episode(s,0,split) for s in range(run["n"])]
        for seed,motor in params["pairs"]:
            path=root/split/str(seed)
            heads=read(path/"report.json")
            with np.load(path/"control.npz",allow_pickle=False) as saved:
                actual=saved["ledger"][:,run["columns"].index("success")].reshape(-1,2,16)
            for method in params["methods"]:
                file=path/(method+".npz")
                check(sha(file)==heads[method]["sha256"],"Reader log changed")
                with np.load(file,allow_pickle=False) as saved:
                    predicted=saved["logits"].argmax(-1).reshape(-1,4,2)
                    retained=saved["covers"].all(-1).reshape(-1,4)
                    duplicate=saved["duplicate"].reshape(-1,4)
                for i,p in enumerate(episode):
                    events=p.evidence
                    records.append(dict(domain=split,seed=seed,scene=i,method=method,
                                        first=mask(predicted[i,:,0]),second=mask(predicted[i,:,1]),
                                        covered=mask(retained[i]),duplicate=mask(duplicate[i]),
                                        span1=len(events[0]),span2=len(events[1]),length=len(p.frames),
                                        gap=events[1][0]-events[0][-1]-1,
                                        won0=mask(actual[i,0]) if method=="learned" else "",
                                        won1=mask(actual[i,1]) if method=="learned" else ""))
    dest.mkdir(parents=True)
    pack(dest/"events.csv.gz",records)
    for file in ("summary.csv","closed.csv","paired.csv"):
        table(dest/file,list(rows(root/file)))
    summary=dict(n=run["n"],pairs=params["pairs"],domains=run["domains"],methods=params["methods"],
                 source=sha(Path(__file__)),input=sha(root/"run.json"),streams=run["streams"],branches=run["branches"],
                 files={p.name:sha(p) for p in sorted(dest.glob("*"))})
    with (dest/"compact.json").open("x",encoding="utf-8",newline="\n") as out:
        out.write(json.dumps(summary,indent=2)+"\n")
    verify_mixed(dest)


def verify_mixed(dest):
    spec=read(dest/"compact.json")
    for file,digest in spec["files"].items():
        check(sha(dest/file)==digest,"Changed M2 evidence")
    records=defaultdict(Counter)
    ctrl=defaultdict(Counter)
    seen=set()
    with gzip.open(dest/"events.csv.gz","rt",encoding="utf-8",newline="") as fp:
        for t in csv.DictReader(fp):
            d,s,m,i=t["domain"],int(t["seed"]),t["method"],int(t["scene"])
            check(s in {a for a,b in spec["pairs"]} and m in spec["methods"] and d in spec["domains"],
                  "Unexpected experimental arm")
            check((d,s,m,i) not in seen and 0<=i<spec["n"],"Repeated or invalid scene")
            seen.add((d,s,m,i))
            cover,dup,p,q=map(int,(t["covered"],t["duplicate"],t["first"],t["second"]))
            check(all(0<=v<16 for v in (cover,dup,p,q)) and not cover&dup,"Invalid event flags")
            # Histories in order 00, 01, 10, 11. First target is 1100₂; second is 1010₂.
            correct=15&~((p^12)|(q^10))
            same=9
            other=6
            contact=same if int(t["gap"])==0 else 0
            group=records[d,s,m]
            group.update(histories=4,covered=count(cover),duplicated=count(dup),both=count(correct),
                         both_without_cover=count(correct&~cover),both_given_cover=count(correct&cover),
                         same_both=count(correct&same),other_both=count(correct&other),
                         same_contact=count(contact),same_contact_correct=count(correct&contact),
                         same_contact_covered=count(cover&contact),same_covered=count(cover&same),
                         other_covered=count(cover&other),same_correct_without_cover=count(same&correct&~cover),
                         other_correct_without_cover=count(other&correct&~cover),same_duplicate=count(same&dup),
                         opposite_duplicate=count(other&dup),all_history=int(correct==15),all_covered=int(cover==15))
            for key,bit in (("relevant",2),("irrelevant",1)):
                for pred,true,change in ((p,12,bit),(q,10,3-bit)):
                    for h in range(4):
                        if h&change:continue
                        flipped=bool((pred>>h) & 1) != bool((pred>>(h^change))&1)
                        hits=((pred^true)&((1<<h)|(1<<(h^change))))==0
                        group[key+"_pairs"]+=1
                        group[key+"_changed"]+=int(flipped)
                        group[key+"_both"]+=int(hits)
                        group[key+"_changed_not_both"]+=int(flipped and not hits)
            if m=="learned":
                ctrl[d,s]["no_coverage_read_correct"]+=int(cover!=15 and correct==15)
                for f in ("won0","won1"):
                    win=int(t[f])
                    check(0<=win<=65535,"Invalid motor outcome")
                    ctrl[d,s].update(episodes=16,passed=count(win),sixteen=int(win==65535),
                                     four=sum((win>>(4*j))&15==15 for j in range(4)),
                                     read_correct_action_failed=int(correct==15 and win!=65535),
                                     action_passed_read_wrong=int(correct!=15 and win==65535))
    check(len(seen)*4==spec["streams"] and sum(v["episodes"] for v in ctrl.values())==spec["branches"],
          "Missing records")
    for file,targets in (("summary.csv",records),("closed.csv",ctrl)):
        keys=set()
        for r in rows(dest/file):
            key=(r["domain"],int(r["seed"]),r["method"]) if file=="summary.csv" else (r["domain"],int(r["memory"]))
            check(key not in keys and key in targets,"Unexpected output row")
            keys.add(key)
            check(all(int(r[name])==value for name,value in targets[key].items()),f"Inconsistent M2 row {key}")
        check(keys==set(targets),"Missing output rows")
    print(f"Recomputed {spec['streams']} M2 readouts and {spec['branches']} motor branches")


def language_details(root,dest):
    """Publish synthetic trial-relative outcomes, omitting raw logs and model tensors."""
    check(not dest.exists(),"Output exists")
    stats,results=read(root/"verified.json"),read(root/"results.json")
    check(stats["trials"]==184 and stats["scored"]==8960,"Missing language records")
    dest.mkdir(parents=True)
    for file in ("messages.csv","rates.csv"):
        table(dest/file,list(rows(root/file)))
    pack(dest/"branches.csv.gz",list(rows(root/"branches.csv")))
    with (dest/"results.json").open("x",encoding="utf-8",newline="\n") as out:
        out.write(json.dumps(results,indent=2,allow_nan=False)+"\n")
    reg=dict(source=sha(Path(__file__)),scorer=stats["source_sha"],protocol=stats["protocol_sha"],
             trace=stats["trace_sha"],trials=stats["trials"],scored=stats["scored"],replayed=stats["replayed"],
             files={p.name:sha(p) for p in sorted(dest.glob("*"))})
    with (dest/"compact.json").open("x",encoding="utf-8",newline="\n") as out:
        out.write(json.dumps(reg,indent=2)+"\n")
    verify_language(dest)


def verify_language(dest):
    reg=read(dest/"compact.json")
    for file,digest in reg["files"].items():
        check(sha(dest/file)==digest,"Changed language file")
    findings=read(dest/"results.json")
    prompts=list(rows(dest/"messages.csv"))
    catalog={(int(r["rank"]),r["mode"]):r for r in prompts}
    check(len(catalog)==len(prompts)==reg["trials"]==184,"Incomplete language calls")
    policies=("continue","freeze")
    answered=set()
    consistent=set()
    equivalence={"first":0,"second":1,"hold":2,"cancel":3,"keep":0,"unsure":-1}
    for i in range(92):
        a,b=[catalog[i,m] for m in policies]
        check(a["truth"]==b["truth"],"Mismatched pair")
        if a["truth"]!="unscored":answered.add(i)
        if a["prediction"]==b["prediction"]:consistent.add(i)
    check(len(answered)==80 and len(consistent)==findings["matched_all"]
          and len(consistent&answered)==findings["matched_prediction_scored"],"Wrong message counts")
    for mode in policies:
        result=findings["semantics"][mode]
        extra=Counter(catalog[i,mode]["prediction"] for i in set(range(92))-answered)
        check(dict(extra)==result["ambiguous_predictions"],"Ambiguous subset mismatch")
        for label in ("all","first","second","hold","cancel","keep"):
            part=[catalog[i,mode] for i in answered if label=="all" or catalog[i,mode]["truth"]==label]
            ok=sum(v["truth"]==v["prediction"] for v in part)
            action=sum(equivalence[v["truth"]]==equivalence[v["prediction"]] for v in part)
            check(len(part)==result[label]["n"] and ok==result[label]["correct"] and
                  action==result[label]["equivalent_action"],"Semantic and action accuracy mismatch")
    branches=set()
    summary=defaultdict(Counter)
    all_ok=defaultdict(dict)
    with gzip.open(dest/"branches.csv.gz","rt",encoding="utf-8",newline="") as fp:
        for row in csv.DictReader(fp):
            rank=int(row["rank"])
            arm=row["source"],row["policy"]
            key=arm+(rank,int(row["history"]),int(row["swap"]),int(row["receipt"]))
            check(rank in answered and key not in branches,"Duplicate or unsupervised motion branch")
            item=catalog[rank,row["source"]]
            check(item["truth"]==row["truth"] and item["prediction"]==row["prediction"],"Different message")
            branches.add(key)
            check(key[-3] in (1,2) and key[-2] in (0,1) and key[-1] in (2,4),"Invalid branch")
            labels=["all",row["truth"],"r"+row["receipt"]]
            if rank in consistent:labels.append("matched")
            for tag in labels:
                group=arm+(tag,)
                total=summary[group]
                total["n"]+=1
                for term in ("ok","wrong","stop_extras","stop_ups","extra_pending","up_pending",
                             "any_up_pending","old_effects","old_ups","missing","late","early",
                             "post_commit","terminal_at_arrival"):
                    total[term]+=int(row[term])
                all_ok[group][rank]=all_ok[group].get(rank,True) and int(row["ok"])
    check(len(branches)==reg["scored"]==8960,"Wrong scoring denominator")
    done=set()
    for stat in rows(dest/"rates.csv"):
        group=stat["source"],stat["policy"],stat["group"]
        check(group in summary and group not in done,"Repeated or missing aggregate")
        done.add(group)
        check(all(int(stat[k])==v for k,v in summary[group].items()),"Incorrect action summary")
        check(int(stat["messages"])==len(all_ok[group]) and int(stat["pass_all"])==sum(all_ok[group].values()),
              "Incorrect group-all outcome")
    check(done==set(summary),"Incomplete action aggregates")
    print(f"Recomputed {len(catalog)} semantic calls, {len(branches)} action branches, {len(done)} groups")


def transform_details(root,dest):
    """Keep enough information to distinguish read mistakes from motor mistakes."""
    import numpy as np
    run=read(root/"run.json")
    check(not dest.exists(),"Output exists")
    setup=run["manifest"]["settings"]
    readouts,actions=[],[]
    for domain in setup["modes"]:
        for _,seed,_ in setup["bundles"]:
            folder=root/domain/str(seed)
            claim=read(folder/"result.json")
            for method,item in claim["reads"].items():
                f=folder/(method+".npz")
                check(sha(f)==item["sha256"],"M3 changed reader output")
                with np.load(f,allow_pickle=False) as raw:
                    scores=raw["logits"].argmax(-1).reshape(-1,4,2)
                    covered=raw["covered"].all(-1).reshape(-1,4)
                for i,s in enumerate(scores):
                    readouts.append(dict(domain=domain,seed=seed,method=method,scene=i,first=mask(s[:,0]),
                                         second=mask(s[:,1]),covered=mask(covered[i])))
            for method,item in claim["actions"].items():
                f=folder/(method+".npz")
                check(sha(f)==item["sha256"],"M3 changed command output")
                with np.load(f,allow_pickle=False) as raw:
                    ledger=raw["ledger"]
                flags={k:ledger[:,run["ledger_fields"].index(k)].reshape(-1,2,16)
                       for k in ("success","wrong","stop_ups","stop_extras","early","late")}
                for i in range(run["n"]):
                    a=dict(domain=domain,seed=seed,method=method,scene=i)
                    for k,v in flags.items():
                        if k in ("stop_ups","stop_extras"):
                            a[k]=int(v[i].sum())
                        else:
                            for x in (0,1):
                                a[f"{k}{x}"]=mask(v[i,x])
                    actions.append(a)
    dest.mkdir(parents=True)
    pack(dest/"readouts.csv.gz",readouts)
    pack(dest/"actions.csv.gz",actions)
    for file in ("read.csv","control.csv","paired.csv"):
        table(dest/file,list(rows(root/file)))
    reg=dict(n=run["n"],source=sha(Path(__file__)),run=sha(root/"run.json"),streams=run["streams"],
             branches=run["branches"],settings=setup,files={p.name:sha(p) for p in sorted(dest.glob("*"))})
    with (dest/"compact.json").open("x",encoding="utf-8",newline="\n") as out:
        out.write(json.dumps(reg,indent=2)+"\n")
    verify_transform(dest)


def verify_transform(dest):
    reg=read(dest/"compact.json")
    for f,d in reg["files"].items():
        check(sha(dest/f)==d,"Changed M3 file")
    readers,control=defaultdict(Counter),defaultdict(Counter)
    results={}
    information={}
    with gzip.open(dest/"readouts.csv.gz","rt",encoding="utf-8",newline="") as fp:
        for r in csv.DictReader(fp):
            domain,seed,name,i=r["domain"],int(r["seed"]),r["method"],int(r["scene"])
            a,b,c=map(int,(r["first"],r["second"],r["covered"]))
            check(all(0<=k<16 for k in (a,b,c)),"Bad readout flags")
            valid=15&~((a^12)|(b^10))
            key=domain,seed,name
            check(key+(i,) not in results and 0<=i<reg["n"],"Repeated or invalid M3 readout")
            readers[key].update(histories=4,scenes=1,all4=int(valid==15),covered=count(c),
                                both=count(valid),without_evidence=count(valid&~c),
                                first=4-count(a^12),second=4-count(b^10))
            results[key+(i,)]=int(valid==15)
            if name.startswith("online_"):
                old=information.setdefault((domain,seed,i),c)
                check(c==old,"Readers used different memory coverage")
            else:
                check(c==15,"Missing true indices")
    with gzip.open(dest/"actions.csv.gz","rt",encoding="utf-8",newline="") as fp:
        for r in csv.DictReader(fp):
            domain,seed,name,i=r["domain"],int(r["seed"]),r["method"],int(r["scene"])
            model=name.rsplit("_",1)[0]
            read_all=1 if model=="exact" else results[domain,seed,"online_"+model,i]
            key=domain,seed,name
            check(key+(i,) not in results and 0<=i<reg["n"],"Repeated or invalid M3 motor record")
            both=0
            group=control[key]
            group.update(stop_ups=int(r["stop_ups"]),stop_extras=int(r["stop_extras"]))
            for x in ("0","1"):
                success,wrong,early,late=[int(r[k+x]) for k in ("success","wrong","early","late")]
                check(0<=success<65536 and not success&(wrong|early|late),"Bad physical outcomes")
                strict=int(success==65535)
                both+=strict
                group.update(episodes=16,passed=count(success),four=sum((success>>(4*j))&15==15 for j in range(4)),
                             sixteen=strict,sixteen_total=1,wrong=count(wrong),early=count(early),late=count(late),
                             read_ok_action_fail=int(read_all and not strict),
                             read_bad_action_ok=int(not read_all and strict))
            results[key+(i,)]=both
    check(sum(v["histories"] for v in readers.values())==reg["streams"] and
          sum(v["episodes"] for v in control.values())==reg["branches"],"Incomplete M3 archive")
    for file,expected in (("read.csv",readers),("control.csv",control)):
        seen=set()
        for r in rows(dest/file):
            key=r["domain"],int(r["reader"]),r["method"]
            check(key not in seen and key in expected,"Missing or duplicate M3 aggregate")
            check(all(int(r[field])==v for field,v in expected[key].items()),"M3 summary differs from evidence")
            seen.add(key)
        check(seen==set(expected),"Incomplete M3 aggregate")
    for r in rows(dest/"paired.csv"):
        key=r["domain"]
        track=r["track"]
        prefix="" if track=="action" else track+"_"
        left,right=prefix+r["left"],prefix+r["right"]
        diff=[sum(results[key,s,left,i]-results[key,s,right,i] for _,s,_ in reg["settings"]["bundles"])
              for i in range(reg["n"])]
        base=reg["n"]*len(reg["settings"]["bundles"])*(2 if track=="action" else 1)
        check(int(r["base"])==base and int(r["net"])==sum(diff) and
              abs(float(r["delta"])-sum(diff)/base)<1e-12,"Incorrect M3 paired outcome")
    print(f"Verified {reg['streams']} transformed readouts and {reg['branches']} motor branches")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("extract","verify","extract-mixed","verify-mixed",
                                        "extract-language","verify-language","extract-transform","verify-transform"))
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--source",type=Path)
    args=parser.parse_args()
    if args.mode in ("extract","extract-mixed","extract-language","extract-transform"):
        if not args.source:
            parser.error("Provide an existing evaluation directory")
        {"extract":extract,"extract-mixed":mixed_details,"extract-language":language_details,
         "extract-transform":transform_details}[args.mode](
            args.source,args.out)
    elif args.mode=="verify-transform":
        verify_transform(args.out)
    elif args.mode=="verify-language":
        verify_language(args.out)
    elif args.mode=="verify-mixed":
        verify_mixed(args.out)
    else:
        verify(args.out)


if __name__=="__main__":
    main()
