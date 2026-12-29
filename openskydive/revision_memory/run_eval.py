"""Closed-loop, CPU-only revision task. Default mode never opens a held-out split.

The writer sees an increasing clock and a single raster at a time. One selection
is copied to eight branches. Each branch is scored from its own physical ledger,
including those sharing a proven identical discrete control input.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, fields
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from .benchmark import PixelController, Result, visible_indices
from .scenario import (CANCEL, ESC, FIRST, HOLD, HORIZON, LEFT, RIGHT, SECOND, T,
                       TICK_MS, UP, WAIT, Episode, make_prefix, read_cached)
from .control import load_controller
from .control_double import load_double_controller
from .memory import METHODS, load_memory


DOMAINS = ("test", "shift_time", "shift_style", "shift")
PAIRS = ((39101, 731229), (39102, 731230), (39103, 731231))
WRITERS = METHODS + ("privileged", "visible_read", "constant")
REPEAT = ("learned", "pair", "additive", "direct", "gap", "pixel")
CONTROLS = ("raw", "no_queue", "no_recurrence", "double")
REVISION = (2, 4, 8)
FAMILIES = 48
BATCH = 96
NONE = -32768
JUDGE = tuple(field.name for field in fields(Result))
SEED = 29122026
SAMPLE_EVERY = 16
FILES = ("scenario.py", "benchmark.py", "memory.py", "control.py", "control_double.py",
         "train_control.py", "train_memory.py", "run_eval.py")
HERE = Path("openskydive/revision_memory")
DOC = Path("research")
ASSETS = Path("artifacts")


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, payload):
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def artifacts(kind, pair):
    memory, control = PAIRS[pair]
    root = ASSETS / "control" / f"locked_{control}"
    return {"weights": ASSETS / "memory" / kind / f"{memory}.pt",
            **{arm: root / f"{arm}.pt" for arm in ("full", "double", "no_queue", "no_recurrence")}}


def manifest():
    names = {HERE / name for name in FILES}
    names.update(DOC / name for name in ("REVISION_DESIGN.md", "REVISION_PROTOCOL.zh-CN.md",
                                         "REVISION_PROTOCOL_EVAL.zh-CN.md"))
    for kind in ("single", "repeat"):
        for pair in range(3):
            names.update(artifacts(kind, pair).values())
    return dict(files={path.as_posix(): sha(path) for path in sorted(names)},
                parameters=dict(domains=DOMAINS, seeds=PAIRS, single=WRITERS, repeat=REPEAT, ablations=CONTROLS,
                                revise=REVISION, families=FAMILIES, boot_seed=SEED, boot_draws=2000,
                                sample_every=SAMPLE_EVERY, batch=BATCH, horizon=HORIZON, timestep_ms=TICK_MS),
                runtime=dict(python=sys.version.split()[0], numpy=str(np.__version__), torch=str(torch.__version__),
                             threads=torch.get_num_threads(), device="cpu"))


def alignment(samples):
    """Reject world changes outside the permitted cue payloads. No test answers enter inference."""
    check(len(samples) % 4 == 0, "Incomplete history group")
    for i, p in enumerate(samples):
        a = samples[i - i % 4]
        check(p.prepared and p.history == i % 4 and p.seed == i // 4, "Improperly ordered family")
        check((p.commands, p.gate_tick, p.swap_tick, p.lag, p.layout, p.evidence) ==
              (a.commands, a.gate_tick, a.swap_tick, a.lag, a.layout, a.evidence), "History-dependent dynamics")
        check(np.array_equal(a.current, p.current) and np.array_equal(a.times_ms, p.times_ms),
              "Timing or fork pixels leaked the answer")
        check(np.array_equal(Episode(p, 0, False).rgb(), p.current), "History/fork discontinuity")
        check(p.elapsed_ms[0] == 0 and (np.diff(p.elapsed_ms) > 0).all(), "Noncausal writer clock")
        for q in (0, 1):
            # Each pair of worlds differing in one bit differs exactly on that event.
            other = samples[i ^ (2 >> q)]
            changed = np.flatnonzero((p.frames != other.frames).any((1, 2, 3)))
            check(tuple(changed) == p.evidence[q], "Other historical observations changed")


def samples_for(split, n, repeat):
    ps = [make_prefix(s, h, split, repeat=repeat) for s in range(n) for h in range(4)]
    alignment(ps)
    return ps


def scan_splits(domains):
    """Hash *complete* RGB histories, ignoring timestamps, labels and scene identifiers."""
    summary = {}
    all_previous = set()
    for kind in ("single", "repeat"):
        layouts, positions = set(), set()
        for name, n in [("train", 240), ("dev", 32)] + [(d, FAMILIES) for d in domains]:
            here, pos, ids = set(), set(), set()
            for scene in range(n):
                for history in range(4):
                    p = make_prefix(scene, history, name, repeat=kind == "repeat")
                    here.add(p.layout)
                    pos.add((p.layout.x, p.layout.y))
                    ids.add(hashlib.sha256(p.frames).digest())
            check(len(ids) == 4*n and not (ids & all_previous), "Duplicate complete history across splits")
            if name == "train":
                layouts, positions = here, pos
            summary[kind + "/" + name] = dict(unique=len(ids), overlap=0, layouts=len(here),
                                                layouts_in_train=len(here & layouts), positions=len(pos),
                                                positions_in_train=len(pos & positions),
                                                rgb_set_sha=hashlib.sha256(b"".join(sorted(ids))).hexdigest())
            all_previous.update(ids)
    return summary


@dataclass
class Reading:
    indices: np.ndarray
    logits: np.ndarray
    covers: np.ndarray
    correct: np.ndarray
    writer_bytes: int


def encode(memory, ps, arm, verify=False):
    """A complete writer pass, followed by an independent read at the observed fork."""
    n = len(ps)
    row = np.arange(n)[:, None]
    times = np.stack([p.elapsed_ms for p in ps])
    retrospective = np.stack([p.times_ms for p in ps])
    current = np.stack([p.current for p in ps])
    # Neither the fork clock nor the fork raster is given to the online writer.
    memory_bytes = 0
    if arm == "privileged":
        idx = np.asarray([p.cue_indices for p in ps])
    elif arm == "visible_read":
        idx = np.stack([visible_indices(p.frames, p.elapsed_ms) for p in ps])
    elif arm == "full":
        idx = np.broadcast_to(np.arange(T), (n, T))
        memory_bytes = n * T * (11520 + 4)
    elif arm == "constant":
        idx = np.empty((n, 0), np.int64)
    else:
        writer = memory.new_writer(arm, n)
        for t in range(T):
            writer.push(np.stack([p.frames[t] for p in ps]), times[:, t].copy())
        cached, clock, idx = writer.snapshot()
        memory_bytes = writer.state_bytes()
        check(np.array_equal(clock, times[row, idx]), "Writer stamps do not correspond to retained frames")
        check(np.array_equal(cached, np.stack([p.frames[k] for p,k in zip(ps,idx)])), "Writer payload mismatch")
    check((np.diff(idx,axis=1)>0).all() and (idx>=0).all() and (idx<T).all(), "Invalid retention")
    cache = np.stack([p.frames[k] for p, k in zip(ps, idx)])
    stamp = retrospective[row, idx]
    if arm == "visible_read":
        visible = [read_cached(a) for a in cache]
        check(all(x is not None for x in visible), "Unreadable reference")
        logits = np.eye(2, dtype=np.float32)[visible]
    elif arm == "constant":
        logits = np.zeros((n, 2, 2), dtype=np.float32)
        logits[:, :, 0] = 1
    else:
        logits = memory.batch_read(cache, stamp, current)
        if verify:
            # Reference reader, rerun singly without giving the branch labels to the model.
            for j in range(min(4, n)):
                score = memory.read(cache[j], stamp[j], current[j])
                check(np.array_equal(score.argmax(-1), logits[j].argmax(-1)), "Batched read changed discrete head")
                if arm != "privileged":
                    single = memory.select(ps[j].frames, times[j], arm)
                    check(np.array_equal(idx[j], single), "Batched writer changed retained indices")
    truth = np.asarray([p.sides for p in ps])
    covers = np.asarray([[any(i in k for i in ticks) for ticks in p.evidence] for p,k in zip(ps,idx)])
    return Reading(idx, logits, covers, logits.argmax(-1) == truth, memory_bytes // n)


def test_writer_causality(memory, ps):
    """A different suffix and an unrelated future receipt time cannot affect the prefix."""
    p = ps[0]
    modified = p.frames.copy()
    modified[T//2:] = ps[1].frames[::-1][:T//2]
    clocks = np.stack([p.elapsed_ms, p.elapsed_ms])
    clocks[1, T//2:] += 93
    for method in METHODS:
        if method == "full":
            continue
        w = memory.new_writer(method, 2)
        for t in range(T):
            w.push(np.stack([p.frames[t],modified[t]]),clocks[:,t])
            if 1 <= t < T//2:
                for value in w.snapshot():
                    check(np.array_equal(value[0],value[1]), "An unobserved suffix influenced a write")
        check(np.array_equal(memory.select(p.frames[:T//2], p.elapsed_ms[:T//2], method),
                             memory.select(modified[:T//2], clocks[1,:T//2], method)), "Truncation changed a prefix")


def entry(i):
    """Stable scene, exchange condition, history, request order."""
    scene, k = divmod(int(i), 32)
    exchange, k = divmod(k, 16)
    return scene, exchange, k // 4, k % 4


def prefix_for(ps, index):
    scene, _, history, _ = entry(index)
    return ps[4*scene + history]


def result_tuple(verdict):
    return tuple(NONE if (v := getattr(verdict, key)) is None else int(v) for key in JUDGE)


def replay(p, request, swap, actions, revise=0):
    """Fresh queue and independent outcome ledger for every target, including memoized paths."""
    env = Episode(p, FIRST if revise else request, swap)
    for tick, act in enumerate(actions):
        if revise and tick == revise:
            env.revise(request)
        env.advance(int(act))
    return result_tuple(env.finish())


def execute(factory, ps, reading, rows, revision):
    """Full recurrent execution: branch-local RGB and only previously issued commands."""
    envs, preds, final = [], [], []
    for i in rows:
        scene, swap, h, req = entry(i)
        envs.append(Episode(ps[4*scene+h], FIRST if revision else req, swap))
        preds.append(reading.logits[4*scene+h])
        final.append(req)
    n = len(rows)
    ctrl = factory.batch_from_logits(np.stack(preds), np.zeros(n,np.int64) if revision else np.array(final))
    actual = np.empty((n,HORIZON),np.uint8)
    proposal = np.empty_like(actual)
    previous = np.zeros(n, np.int64)
    for t in range(HORIZON):
        if revision and t == revision:
            ctrl.revise(np.asarray(final))
            for e, q in zip(envs, final):
                e.revise(q)
        frames = np.stack([e.rgb() for e in envs])
        previous = ctrl(frames, np.full(n,t*TICK_MS,np.int64), previous)
        check(np.array_equal(ctrl.last_guard, previous != ctrl.last_proposal), "Guard logging drift")
        actual[:,t] = previous
        proposal[:,t] = ctrl.last_proposal
        for e, cmd in zip(envs, previous):
            e.advance(cmd)
    return actual, proposal, np.asarray([result_tuple(e.finish()) for e in envs],np.int16)


def execute_single(factory, ps, reading, i, revision, memory=None):
    """Exercise the public scalar API, including lazy reader when possible."""
    s, swap, history, req = entry(i)
    p = ps[4*s+history]
    indices = reading.indices[4*s+history]
    initial = FIRST if revision else req
    env = Episode(p, initial, swap)
    if len(indices) == 2 and memory is not None:
        agent = factory(p.frames[indices], p.times_ms[indices], initial)
    else:
        agent = factory.from_logits(reading.logits[4*s+history], initial)
    raw = []
    prev = WAIT
    for t in range(HORIZON):
        if revision and t == revision:
            env.revise(req)
            agent.revise(req)
        prev = agent(env.rgb(), t*TICK_MS, prev)
        raw.append(agent.last_proposal)
        env.advance(prev)
    return env.actions, raw, result_tuple(env.finish())


@dataclass
class Block:
    actions: np.ndarray
    proposals: np.ndarray
    scores: np.ndarray
    direct: np.ndarray
    audit: np.ndarray
    scalar: int = 0

    def field(self, name):
        return self.scores[:,JUDGE.index(name)]


def select_audit(n, offset):
    # One of each contiguous block of 16 per (scene, exchange), rotating both h and q.
    block = np.arange(n // SAMPLE_EVERY)
    return block * SAMPLE_EVERY + ((block*5 + offset) % SAMPLE_EVERY)


def evaluate_arm(factory, ps, reading, *, revision=0, reuse=None, offset=0,
                 scalar_memory=None, verify_scalar=False):
    """Cache only trajectories for identical deterministic motor inputs, never their scores.

    BatchController takes its logits exclusively through argmax to a discrete head.
    For placements the guard does not distinguish FIRST and SECOND. A history cannot
    alter render or dynamics in a validated world except through the issued actions.
    This proof does not apply to a model consuming cache embeddings or a revision.
    """
    n = len(ps)*8
    block = Block(np.empty((n,HORIZON), np.uint8), np.empty((n,HORIZON), np.uint8),
                  np.empty((n,len(JUDGE)), np.int16), np.zeros(n,bool), np.zeros(n,bool))
    # Never transfer between weight sets, control variants, domains, or revision cases.
    candidates = {}
    fixed = set()
    if reuse is not None:
        check(not revision, "No reuse of action paths across revisions")
        fixed = set(map(int, select_audit(n, offset)))
        block.audit[list(fixed)] = True
    signatures = []
    for i in range(n):
        s, x, h, q = entry(i)
        head = int(reading.logits[s*4+h,q].argmax()) if q < HOLD else q
        key = (s, x, head)
        signatures.append(key)
        if reuse is None:
            block.direct[i] = True
        elif key not in reuse and key not in candidates:
            candidates[key] = i
            block.direct[i] = True
    order = np.flatnonzero(block.direct)
    for start in range(0,len(order),BATCH):
        rows = order[start:start+BATCH]
        a, b, c = execute(factory, ps, reading, rows, revision)
        block.actions[rows], block.proposals[rows], block.scores[rows] = a, b, c
    for i in range(n):
        if block.direct[i]:
            if reuse is not None:
                reuse[signatures[i]] = (block.actions[i].copy(), block.proposals[i].copy())
            continue
        s,x,h,q = entry(i)
        a,b = reuse[signatures[i]]
        block.actions[i], block.proposals[i] = a,b
        block.scores[i] = replay(ps[s*4+h],q,x,a)
    # Re-execute the prespecified audit rows, including rows that supplied new signatures.
    if fixed:
        order = np.asarray(sorted(fixed))
        for start in range(0,len(order),BATCH):
            rows = order[start:start+BATCH]
            actual = execute(factory, ps, reading, rows, revision)
            for trial, wanted in zip(actual, (block.actions,block.proposals,block.scores)):
                check(np.array_equal(trial,wanted[rows]), "Reuse audit mismatch: STOP and retain this run")
    if verify_scalar:
        for i in [int((offset + 5*k) % n) for k in range(2)]:
            expected = execute_single(factory, ps, reading, i, revision, scalar_memory)
            for a,b in zip(expected,(block.actions[i],block.proposals[i],block.scores[i])):
                check(np.array_equal(a,b), "Scalar/batched policy discrepancy")
            block.scalar += 1
    for tape in (block.actions, block.proposals):
        steps = tape.reshape(-1,2,4,4,HORIZON)
        if revision:
            check((steps[...,:revision] == steps[:,:,:,:1,:revision]).all(), "Actions depended on a future request")
        for s in range(len(ps)//4):
            before = ps[4*s].swap_tick
            check(np.array_equal(steps[s,0,...,:before],steps[s,1,...,:before]), "Swap leaked before it appeared")
    return block


def seed_reuse(reading, block):
    """Check the equivalence claim on every duplicate in the fully executed primary."""
    reuse = {}
    for i in range(len(block.direct)):
        s,x,h,q = entry(i)
        head = int(reading.logits[4*s+h,q].argmax()) if q < HOLD else q
        key = s,x,head
        if key in reuse:
            a,b = reuse[key]
            check(np.array_equal(block.actions[i],a) and np.array_equal(block.proposals[i],b),
                  "Primary has unequal trajectories with identical discrete motor inputs")
        else:
            reuse[key] = block.actions[i].copy(), block.proposals[i].copy()
    return reuse


def run_pixel(ps):
    """Unlearned reference, genuine pixel reads at fork and each subsequent step."""
    idx = [visible_indices(p.frames, p.elapsed_ms) for p in ps]
    count = len(ps)*8
    for i in range(count):
        s,x,h,q = entry(i)
        p, k = ps[4*s+h], idx[4*s+h]
        check(read_cached(p.frames[k]) == p.sides, "Pixel witness failed to recover both events")
        ctrl = PixelController(p.frames[k],p.times_ms[k],q)
        env = Episode(p,q,x)
        action = WAIT
        for t in range(HORIZON):
            action = ctrl(env.rgb(),t*TICK_MS,action)
            env.advance(action)
        check(env.finish().success, "Unsolvable item under the visible information reference")
    return count


def count_stats(b, rows):
    """No outcome conditioned on having reached a successful intermediate state."""
    r = np.asarray(rows)
    q = b.field("request")[r]
    valid = b.field("success")[r]
    terminal = b.field("effect_ms")[r]
    wait = b.field("first_new_ms")[r]
    base = dict(episodes=len(r), passed=int(valid.sum()), missing_release=int(((q<2) & (b.field("held")[r]>0)).sum()),
                successful_landings=int(((q<2)&(valid==1)).sum()),
                positive_stop_extras=int((b.field("stop_extras")[r]>0).sum()),
                positive_stop_ups=int((b.field("stop_ups")[r]>0).sum()),
                positive_old_effects=int((b.field("old_effects")[r]>0).sum()),
                changed_by_guard=int((b.actions[r]!=b.proposals[r]).sum()),
                guarded_episodes=int((b.actions[r]!=b.proposals[r]).any(1).sum()),
                raw_up=int((b.proposals[r]==UP).sum()), signed_up=int((b.actions[r]==UP).sum()),
                raw_esc=int((b.proposals[r]==ESC).sum()), signed_esc=int((b.actions[r]==ESC).sum()),
                nonrepeat_committed=int((b.field("committed_before_revision")[r] &
                                         ~b.field("same_request_repeat")[r]).sum()),
                nonrepeat_done=int((b.field("terminal_before_revision")[r]&
                                      ~b.field("same_request_repeat")[r]).sum()))
    for term in ("wrong","early","late","stop_ups","stop_extras","old_effects","repeated","preserved","held",
                 "cancelled","post_commit_moves","overdue_moves","overdue_commands","old_ups","at_receipt",
                 "committed_before_revision","terminal_before_revision","same_request_repeat"):
        base[term] = int(b.field(term)[r].sum())
    for tag, sample in (("first_new",wait[wait != NONE]),
                        ("successful_placement",terminal[(terminal>=0) & (q<2) & (valid==1)])):
        base[tag+"_observed"] = len(sample)
        for p in (50,95):
            base[f"{tag}_p{p}_ms"] = float(np.percentile(sample,p)) if len(sample) else None
    return base


def group_stats(block):
    n = len(block.actions)//32
    rows = np.arange(n*32).reshape(n,2,4,4)
    passed = block.field("success").reshape(n,2,4,4)
    four = passed.all(-1)
    sixteen = four.all(-1)
    summary = count_stats(block,rows.ravel())
    summary.update(four=int(four.sum()), four_total=four.size, sixteen=int(sixteen.sum()),
                   sixteen_total=sixteen.size, per_scene=sixteen.sum(1).tolist(),
                   executed=int(block.direct.sum()), reused=int((~block.direct).sum()),
                   replay_check=int(block.audit.sum()), scalar_check=block.scalar,
                   swaps=[], requests=[])
    for swap in range(2):
        stats = count_stats(block, rows[:,swap].ravel())
        stats.update(four=int(four[:,swap].sum()), four_total=4*n, sixteen=int(sixteen[:,swap].sum()),
                     sixteen_total=n)
        summary["swaps"].append(stats)
    for q in range(4):
        summary["requests"].append(count_stats(block, rows[...,q].ravel()))
    return summary


def compare(read_a, read_b):
    """Both inputs shape [initialization, scene], cells are counts out of two swap settings."""
    a = np.asarray(read_a,dtype=np.int32)
    b = np.asarray(read_b,dtype=np.int32)
    check(a.shape == b.shape and a.ndim==2, "Unpaired bootstrap")
    seeds, n = a.shape
    diff = (a-b).sum(0)
    draws = np.random.default_rng(SEED).integers(0,n,(2000,n))
    den = n*2*seeds
    ci = np.percentile(diff[draws].sum(1)/den,[2.5,97.5])
    return dict(delta=float(diff.sum()/den), ci_low=float(ci[0]), ci_high=float(ci[1]),
                net=int(diff.sum()), denominator=den, wins=int((diff>0).sum()),
                ties=int((diff==0).sum()), losses=int((diff<0).sum()))


def retain_stats(reading):
    a = reading.logits.argmax(-1).reshape(-1,4,2)
    relevant, invariant = 0,0
    for q in (0,1):
        h = np.arange(4)
        relevant += int((a[...,q] != a[:,h^(2>>q),q]).sum())//2
        invariant += int((a[...,q] == a[:,h^(1<<q),q]).sum())//2
    return dict(histories=len(reading.indices), streams_bytes=reading.writer_bytes,
                retained=int(reading.covers.all(-1).sum()), both_read=int(reading.correct.all(-1).sum()),
                all_read=int(reading.correct.reshape(-1,4,2).all((1,2)).sum()),
                relevant_changed=relevant, irrelevant_same=invariant,
                conditional_pairs=len(reading.indices))


def store_block(path, result, reading):
    np.savez_compressed(path, actions=result.actions, proposals=result.proposals, ledger=result.scores,
                        direct=result.direct, audit=result.audit, indices=reading.indices.astype(np.int16),
                        logits=reading.logits.astype(np.float32), covers=reading.covers, correct=reading.correct)
    info = group_stats(result)
    info["sha256"] = sha(path)
    info["memory"] = retain_stats(reading)
    return info


def one_pair(out, ps, kind, pair, no_reuse=False):
    out.mkdir()
    paths = artifacts(kind,pair)
    memory = load_memory(paths["weights"])
    ctrl = load_controller(paths["full"],memory)
    test_writer_causality(memory,ps)
    report = {}
    writers = REPEAT if kind == "repeat" else WRITERS
    pool = None
    for number, name in enumerate(writers):
        reading = encode(memory,ps,name,verify=True)
        split_offset = (0 if ps[0].split=="dev" else DOMAINS.index(ps[0].split))*7
        arm = evaluate_arm(ctrl,ps,reading,reuse=None if no_reuse else pool,
                           offset=number + pair*3 + split_offset,
                           scalar_memory=memory if name not in ("constant","visible_read") else None,
                           verify_scalar=True)
        report[name] = store_block(out/(name+".npz"),arm,reading)
        if name == "learned":
            check(arm.direct.all(), "Main arm must be executed in full")
            main_read, main = reading, arm
            if not no_reuse:
                pool = seed_reuse(reading,arm)
        if name == "constant":
            check(not report[name]["sixteen"] and report[name]["passed"] <= len(arm.actions)*3//4,
                  "Current-only negative control leaked a historical answer")
    if kind == "single":
        for variant in ("learned",)+CONTROLS:
            if variant == "learned":
                runner, baseline = ctrl, main
                changes = REVISION
            else:
                runner = (load_double_controller(paths["double"], memory) if variant == "double"
                          else load_controller(paths[variant if variant!="raw" else "full"],memory,
                                               mode="raw" if variant=="raw" else "neural"))
                baseline = evaluate_arm(runner,ps,main_read,reuse=None if no_reuse else {},
                                        offset=len(writers)+CONTROLS.index(variant)+3*pair+split_offset,
                                        scalar_memory=memory, verify_scalar=True)
                report[variant] = store_block(out/(variant+".npz"),baseline,main_read)
                changes = (4,)
            for tick in changes:
                label = f"{variant}_t{tick}"
                changed = evaluate_arm(runner,ps,main_read,revision=tick,scalar_memory=memory,
                                       verify_scalar=True,offset=tick + pair)
                # Before a revision and after a redundant same-request repeat, paths are identical.
                for a,b in ((changed.actions,baseline.actions),(changed.proposals,baseline.proposals)):
                    check(np.array_equal(a[::4],b[::4]), "Repeat of the original request changed the path")
                check(changed.direct.all(), "No revision may share a control path")
                report[label] = store_block(out/(label+".npz"), changed, main_read)
    dump(out/"report.json",report)
    return report


def write_rows(path, rows):
    with path.open("w",encoding="utf-8",newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def combine(output):
    simple, detail, contrasts, moments = [], [], [], []
    traces = {}
    for f in sorted(output.glob("*/*/*/report.json")):
        kind, domain, pair = f.relative_to(output).parts[:3]
        report = json.loads(f.read_text(encoding="utf-8"))
        for name, values in report.items():
            key = dict(kind=kind,domain=domain,pair=int(pair),arm=name)
            simple.append({**key,**{k:x for k,x in values.items() if k not in ("requests","swaps","per_scene","memory")},
                           **values["memory"]})
            for axis in ("requests","swaps"):
                for i, condition in enumerate(values[axis]):
                    detail.append({**key,"axis":axis,"condition":i,
                                   **{k:x for k,x in condition.items() if k not in ("four","four_total","sixteen","sixteen_total")}})
                    if axis == "swaps":
                        moments.append({**key,"swap":i,**condition})
            traces.setdefault((kind,domain),{}).setdefault(name,[]).append(values["per_scene"])
    for (kind,domain), arms in traces.items():
        for name, vals in arms.items():
            ref = "learned_t4" if name.endswith("_t4") else "learned"
            if name == ref or name.endswith(("_t2","_t8")):
                continue
            check(len(vals)==len(arms[ref]), "Missing initialization")
            contrasts.append(dict(kind=kind,domain=domain,reference=ref,other=name,**compare(arms[ref],vals)))
    write_rows(output/"summary.csv",simple)
    write_rows(output/"strata.csv",detail)
    write_rows(output/"swaps.csv",moments)
    write_rows(output/"contrasts.csv",contrasts)
    return {k:sum(row[k] for row in simple) for k in ("episodes","executed","reused","replay_check","scalar_check")}


def profile_development():
    """Live, single-stream CPU service only. No capture, speech, GPU or desktop I/O."""
    paths = artifacts("single",0)
    memory = load_memory(paths["weights"])
    ctrl = load_controller(paths["full"],memory)
    times = {"write":[], "read":[], "step":[], "read_and_first_step":[]}
    for trial in range(18):
        p = make_prefix(trial, trial%4, "dev")
        w = memory.new_writer("learned",1)
        elapsed = p.elapsed_ms
        for t in range(T):
            start = time.perf_counter_ns()
            w.push(p.frames[t:t+1],elapsed[t:t+1])
            if t>=2 and trial>=2:
                times["write"].append(time.perf_counter_ns()-start)
        cache, stamp, _ = w.snapshot()
        stamp = stamp[0]+int(p.times_ms[0])
        env = Episode(p,1,bool(trial%2))
        screen = env.rgb()
        begin = time.perf_counter_ns()
        logits = memory.read(cache[0],stamp,screen)
        read_ns = time.perf_counter_ns()-begin
        agent = ctrl.from_logits(logits,1)
        act = WAIT
        for t in range(HORIZON):
            if t > 0:
                screen = env.rgb()
            start = time.perf_counter_ns()
            act = agent(screen,t*TICK_MS,act)
            now = time.perf_counter_ns()
            if trial>=2:
                times["step"].append(now-start)
                if t==0:
                    times["read"].append(read_ns)
                    times["read_and_first_step"].append(now-begin)
            env.advance(act)
    return {k:dict(n=len(values),p50_ms=float(np.percentile(values,50)/1e6),
                   p95_ms=float(np.percentile(values,95)/1e6)) for k,values in times.items()}


def audit_files(folder, domains, pairs, n):
    """Reintegrate even the unselected branches, using just saved raw actions and world generator."""
    checked = 0
    for kind in ("single","repeat"):
        for split in domains:
            ps = samples_for(split,n,kind=="repeat")
            for pair in pairs:
                root = folder / kind / split / str(pair)
                report = json.loads((root/"report.json").read_text(encoding="utf-8"))
                for name, values in report.items():
                    path = root/(name+".npz")
                    check(sha(path)==values["sha256"], "Changed trajectory file")
                    with np.load(path,allow_pickle=False) as a:
                        b = Block(a["actions"],a["proposals"],a["ledger"],a["direct"],a["audit"],
                                  values["scalar_check"])
                        verify = group_stats(b)
                        check(all(values[k]==v for k,v in verify.items()), "Summary mismatch")
                        check(len(b.actions)==n*32, "Wrong trajectory denominator")
                        revision = int(name[-1]) if name.endswith(("_t2","_t4","_t8")) else 0
                        for i,actions in enumerate(b.actions):
                            s,x,h,q = entry(i)
                            result = replay(ps[4*s+h], q, x, actions,revision)
                            check(np.array_equal(result,b.scores[i]), "Inconsistent archived ledger")
                            checked += 1
    return checked


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode",choices=("dev","lock","heldout","check"))
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--lock",type=Path)
    ap.add_argument("--cpu-threads",type=int,choices=(1,2,3,4),default=2)
    ap.add_argument("--no-reuse",action="store_true",help="Retry after a logged equivalence failure")
    opt = ap.parse_args()
    torch.set_num_threads(opt.cpu_threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    out = opt.out
    if opt.mode=="check":
        record = json.loads((out/"run.json").read_text(encoding="utf-8"))
        check(record["manifest"]["files"] == manifest()["files"],"Source/model drift")
        count = audit_files(out,record["domains"],record["pairs"],record["n"])
        check(count == record["count"]["episodes"], "Incomplete replay")
        print("Independently reintegrated",count,"outcome ledgers")
        return
    if out.exists():
        ap.error("Use a fresh path. Prior evidence is never overwritten.")
    base = manifest()
    if opt.mode=="lock":
        out.parent.mkdir(parents=True,exist_ok=True)
        dump(out,base)
        print("lock",sha(out))
        return
    dev = opt.mode=="dev"
    if not dev:
        if opt.lock is None:
            ap.error("Explicit held-out mode requires a frozen --lock")
        check(json.loads(json.dumps(base)) == json.loads(opt.lock.read_text(encoding="utf-8")),
              "Locked evaluation differs from this environment")
    out.mkdir(parents=True)
    domains, pairs, n = (("dev",),(0,),4) if dev else (DOMAINS,tuple(range(3)),FAMILIES)
    record = dict(manifest=base,domains=domains,pairs=pairs,n=n,no_reuse=opt.no_reuse,
                  reference_episodes=0,ledger_fields=JUDGE,missing=NONE)
    dump(out/"start.json",record)
    try:
        record["profile_dev"] = profile_development()
        record["overlap"] = scan_splits(() if dev else domains)
        dump(out/"inputs.json",record)
        for kind in ("single","repeat"):
            for split in domains:
                root = out/kind/split
                root.mkdir(parents=True)
                ps = samples_for(split,n,kind=="repeat")
                record["reference_episodes"] += run_pixel(ps)
                for pair in pairs:
                    start = time.perf_counter()
                    report = one_pair(root/str(pair),ps,kind,pair,opt.no_reuse)
                    print(kind,split,pair,"complete",len(report),"arms",round(time.perf_counter()-start,2),"s",flush=True)
        record["count"] = combine(out)
        check(record["count"]["executed"]+record["count"]["reused"]==record["count"]["episodes"],"Accounting error")
        check(base == manifest(), "Source/model drift during evaluation")
        dump(out/"run.json",record)
        print(record["count"])
    except Exception as exc:
        dump(out/"failure.json",dict(error=type(exc).__name__,message=str(exc)))
        raise


if __name__ == "__main__":
    main()
