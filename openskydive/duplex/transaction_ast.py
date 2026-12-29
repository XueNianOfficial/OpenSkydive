"""Bounded, shadow-only compositional transaction proposal compiler.

The input tree is model-supplied semantics, not proof of natural-language
intent. Source spans are exact references only. This module never dispatches,
undoes, schedules, or authorizes any action.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import hashlib
import json
import re

SCHEMA = "openskydive.transaction-ast.shadow.v1"
APPS = frozenset(("notepad", "notes", "calc", "settings", "files", "calendar", "mail", "terminal"))
MAX_SOURCE = 512
MAX_PROPOSAL = 16_384
MAX_OPENS = 8
MAX_NODES = 32
MAX_SCOPES = MAX_NODES * MAX_OPENS
MAX_DEPTH = 6
MAX_EDITS = 8
MAX_CONSTRAINTS = 8
_ID = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,31}\Z")
_HASH = re.compile(r"[0-9a-f]{64}\Z")
REASONS = frozenset(("ambiguous_target", "ambiguous_order", "ambiguous_count",
                     "unknown_scope", "missing_history", "effect_unknown",
                     "unsupported", "external_condition"))


class _Reject(ValueError):
    pass


class _Clarify(ValueError):
    pass


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def _keys(obj, wanted):
    if type(obj) is not dict or set(obj) != set(wanted):
        raise _Reject("unexpected object shape")


def _pairs(items):
    out = {}
    for key, value in items:
        if key in out:
            raise _Reject("duplicate JSON key")
        out[key] = value
    return out


def _constant(_):
    raise _Reject("nonfinite JSON constant")


def _integer(value, lo, hi=2**53):
    return type(value) is int and lo <= value <= hi


def _name(value):
    return type(value) is str and bool(value.strip()) and len(value) <= 80 and "\x00" not in value


def _node_id(value):
    return type(value) is str and _ID.fullmatch(value) is not None


def _sha(value):
    return type(value) is str and _HASH.fullmatch(value) is not None


@dataclass(frozen=True)
class RequestIdentity:
    caller_id: str
    session_id: str
    epoch: int
    source_sha256: str

    def wire(self):
        return {"caller_id": self.caller_id, "session_id": self.session_id,
                "epoch": self.epoch, "source_sha256": self.source_sha256}


@dataclass(frozen=True)
class CurrentStamp:
    identity: RequestIdentity
    cancelled: bool = False


@dataclass(frozen=True, order=True)
class ScopeRef:
    origin_epoch: int
    node_id: str
    rounds: tuple[tuple[str, int], ...] = ()

    def wire(self):
        return {"origin_epoch": self.origin_epoch, "node_id": self.node_id,
                "rounds": [{"repeat_id": key, "round": number} for key, number in self.rounds]}


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    text: str

    def wire(self):
        return {"start": self.start, "end": self.end, "text": self.text}


@dataclass(frozen=True)
class OpenOccurrence:
    ref: ScopeRef
    app: str
    origin_source_sha256: str
    span: Span

    def wire(self):
        return {"ref": self.ref.wire(), "app": self.app,
                "origin_source_sha256": self.origin_source_sha256, "span": self.span.wire()}


@dataclass(frozen=True)
class Scope:
    ref: ScopeRef
    members: tuple[ScopeRef, ...]

    def wire(self):
        return {"ref": self.ref.wire(), "members": [r.wire() for r in self.members]}


@dataclass(frozen=True)
class EditRecord:
    op: str
    scopes: tuple[ScopeRef, ...]
    inserted: tuple[ScopeRef, ...]
    origin_source_sha256: str
    span: Span

    def wire(self):
        return {"op": self.op, "scopes": [x.wire() for x in self.scopes],
                "inserted": [x.wire() for x in self.inserted],
                "origin_source_sha256": self.origin_source_sha256, "span": self.span.wire()}


@dataclass(frozen=True)
class ConstraintRecord:
    kind: str
    first: ScopeRef | None
    second: ScopeRef | None
    apps: tuple[str, ...]
    origin_source_sha256: str
    span: Span

    def wire(self):
        return {"kind": self.kind, "first": None if self.first is None else self.first.wire(),
                "second": None if self.second is None else self.second.wire(), "apps": list(self.apps),
                "origin_source_sha256": self.origin_source_sha256, "span": self.span.wire()}


@dataclass(frozen=True)
class CompiledPlan:
    identity: RequestIdentity
    proposal_sha256: str
    predecessor_sha256: str | None
    occurrences: tuple[OpenOccurrence, ...]
    scopes: tuple[Scope, ...]
    constraints: tuple[ConstraintRecord, ...]
    edits: tuple[EditRecord, ...]
    complete: bool = True

    @property
    def plan_sha256(self) -> str:
        return _digest({"identity": self.identity.wire(), "proposal_sha256": self.proposal_sha256,
                        "predecessor_sha256": self.predecessor_sha256, "complete": self.complete,
                        "occurrences": [o.wire() for o in self.occurrences],
                        "scopes": [s.wire() for s in self.scopes],
                        "constraints": [c.wire() for c in self.constraints],
                        "edits": [e.wire() for e in self.edits]})

    @property
    def commit_authorized(self) -> bool:
        return False


@dataclass(frozen=True)
class Receipt:
    occurrence: ScopeRef
    caller_id: str
    session_id: str
    epoch: int
    plan_sha256: str
    state: str


@dataclass(frozen=True)
class TrustedPredecessor:
    plan: CompiledPlan | None
    plan_sha256: str
    complete: bool
    receipts: tuple[Receipt, ...]
    submitted_at: int
    invalidated_at: int
    observed_at: int


@dataclass(frozen=True)
class CompileDecision:
    status: str
    reason: str
    plan: CompiledPlan | None = None

    @property
    def commit_authorized(self) -> bool:
        return False


@dataclass(frozen=True)
class _Node:
    kind: str
    node_id: str
    span: Span
    app: str = ""
    rounds: int = 1
    children: tuple[_Node, ...] = ()


def _valid_identity(identity):
    return (type(identity) is RequestIdentity
            and _name(identity.caller_id) and _name(identity.session_id)
            and _integer(identity.epoch, 1) and _sha(identity.source_sha256))


def _same_current(current, expected):
    try:
        stamp = current()
        return (type(stamp) is CurrentStamp and type(stamp.cancelled) is bool
                and not stamp.cancelled and _valid_identity(stamp.identity)
                and stamp.identity == expected)
    except Exception:
        return False


def _span(obj, source):
    _keys(obj, {"start", "end", "text"})
    start, end, text = obj["start"], obj["end"], obj["text"]
    if (not _integer(start, 0, len(source)) or not _integer(end, 1, len(source))
            or start >= end or type(text) is not str or text != source[start:end]):
        raise _Reject("invalid exact source span")
    return Span(start, end, text)


def _valid_span_record(span):
    return (type(span) is Span and _integer(span.start, 0, MAX_SOURCE)
            and _integer(span.end, 1, MAX_SOURCE) and span.start < span.end
            and type(span.text) is str and len(span.text) == span.end - span.start)


def _valid_ref(ref, epoch):
    if (type(ref) is not ScopeRef or not _integer(ref.origin_epoch, 1, epoch)
            or not _node_id(ref.node_id) or type(ref.rounds) is not tuple
            or len(ref.rounds) >= MAX_DEPTH):
        return False
    seen = {ref.node_id}
    for entry in ref.rounds:
        if (type(entry) is not tuple or len(entry) != 2 or not _node_id(entry[0])
                or entry[0] in seen or not _integer(entry[1], 1, MAX_OPENS)):
            return False
        seen.add(entry[0])
    return True


def _ref(obj, epoch):
    _keys(obj, {"origin_epoch", "node_id", "rounds"})
    if type(obj["rounds"]) is not list:
        raise _Reject("invalid repeat path")
    parts = []
    for part in obj["rounds"]:
        _keys(part, {"repeat_id", "round"})
        parts.append((part["repeat_id"], part["round"]))
    ref = ScopeRef(obj["origin_epoch"], obj["node_id"], tuple(parts))
    if not _valid_ref(ref, epoch):
        raise _Reject("invalid scope reference")
    return ref


class _Budget:
    def __init__(self, source):
        self.source = source
        self.ids = set()

    def node(self, obj, depth=1):
        if depth > MAX_DEPTH or type(obj) is not dict:
            raise _Reject("tree depth or node shape")
        kind = obj.get("kind")
        common = {"kind", "id", "span"}
        if kind == "open":
            _keys(obj, common | {"app"})
        elif kind == "seq":
            _keys(obj, common | {"items"})
        elif kind == "repeat":
            _keys(obj, common | {"rounds", "body"})
        elif kind == "unresolved":
            _keys(obj, common | {"reason"})
        else:
            raise _Reject("unknown AST node")
        key = obj["id"]
        if not _node_id(key) or key in self.ids or len(self.ids) >= MAX_NODES:
            raise _Reject("invalid, duplicate or excessive node ID")
        self.ids.add(key)
        span = _span(obj["span"], self.source)
        if kind == "unresolved":
            if type(obj["reason"]) is not str or obj["reason"] not in REASONS:
                raise _Reject("unknown unresolved reason")
            raise _Clarify("unresolved node")
        if kind == "open":
            if type(obj["app"]) is not str or obj["app"] not in APPS:
                raise _Reject("unknown OPEN target")
            return _Node(kind, key, span, app=obj["app"])
        if kind == "seq":
            items = obj["items"]
            if type(items) is not list or not 1 <= len(items) <= MAX_OPENS:
                raise _Reject("invalid sequence size")
            return _Node(kind, key, span, children=tuple(self.node(x, depth + 1) for x in items))
        if not _integer(obj["rounds"], 2, MAX_OPENS):
            raise _Reject("invalid repeat count")
        return _Node(kind, key, span, rounds=obj["rounds"],
                     children=(self.node(obj["body"], depth + 1),))


class _State:
    def __init__(self, occurrences=(), scopes=()):
        self.occurrences = list(occurrences)
        self.scopes = dict(scopes)

    def refs(self):
        return [o.ref for o in self.occurrences]

    def bounded(self):
        if not 1 <= len(self.occurrences) <= MAX_OPENS:
            if not self.occurrences:
                raise _Clarify("empty complete OPEN plan")
            raise _Reject("expanded OPEN bound exceeded")
        if len(set(self.refs())) != len(self.occurrences):
            raise _Reject("duplicate expanded occurrence")

    def resolve(self, ref):
        members = self.scopes.get(ref)
        if not members:
            raise _Clarify("unknown, revoked or fragmented scope")
        active = self.refs()
        try:
            start = active.index(members[0])
        except ValueError:
            raise _Clarify("inactive scope") from None
        stop = start + len(members)
        if tuple(active[start:stop]) != members:
            raise _Clarify("fragmented active scope")
        return start, stop, members

    def prune(self):
        for ref in tuple(self.scopes):
            try:
                self.resolve(ref)
            except _Clarify:
                del self.scopes[ref]

    def remove(self, members):
        members = set(members)
        self.occurrences = [o for o in self.occurrences if o.ref not in members]
        self.scopes = {ref: refs for ref, refs in self.scopes.items() if not members.intersection(refs)}

    def insert(self, index, new):
        if (set(self.refs()).intersection(new.refs()) or set(self.scopes).intersection(new.scopes)):
            raise _Reject("re-entry or duplicate inserted scope")
        self.occurrences[index:index] = new.occurrences
        self.scopes.update(new.scopes)
        self.prune()


def _expand(root, identity):
    state = _State()

    def walk(node, path):
        ref = ScopeRef(identity.epoch, node.node_id, path)
        start = len(state.occurrences)
        if node.kind == "open":
            state.occurrences.append(OpenOccurrence(ref, node.app, identity.source_sha256, node.span))
            if len(state.occurrences) > MAX_OPENS:
                raise _Reject("expanded OPEN bound exceeded")
        elif node.kind == "seq":
            for child in node.children:
                walk(child, path)
        elif node.kind == "repeat":
            for number in range(1, node.rounds + 1):
                walk(node.children[0], path + ((node.node_id, number),))
        else:
            raise _Reject("unexpanded AST node")
        if ref in state.scopes:
            raise _Reject("duplicate expanded scope")
        state.scopes[ref] = tuple(o.ref for o in state.occurrences[start:])

    walk(root, ())
    state.bounded()
    return state


def _constraint_record(obj, source, identity):
    if type(obj) is not dict:
        raise _Reject("constraint object required")
    kind = obj.get("kind")
    common = {"kind", "span"}
    if kind == "before":
        _keys(obj, common | {"first", "second"})
        span = _span(obj["span"], source)
        return ConstraintRecord(kind, _ref(obj["first"], identity.epoch),
                                _ref(obj["second"], identity.epoch), (), identity.source_sha256, span)
    if kind == "exclude":
        _keys(obj, common | {"scope", "apps"})
        apps = obj["apps"]
        if (type(apps) is not list or not 1 <= len(apps) <= len(APPS)
                or any(type(x) is not str or x not in APPS for x in apps)
                or len(set(apps)) != len(apps)):
            raise _Reject("invalid exclusion targets")
        span = _span(obj["span"], source)
        scope = None if obj["scope"] is None else _ref(obj["scope"], identity.epoch)
        return ConstraintRecord(kind, scope, None, tuple(apps), identity.source_sha256, span)
    if kind == "defer":
        _keys(obj, common | {"scope", "until"})
        span = _span(obj["span"], source)
        scope = _ref(obj["scope"], identity.epoch)
        until = obj["until"]
        if type(until) is not dict:
            raise _Reject("invalid defer condition")
        if until.get("kind") == "external":
            _keys(until, {"kind", "span"})
            _span(until["span"], source)
            raise _Clarify("unresolved external defer condition")
        _keys(until, {"kind", "ref"})
        if until["kind"] != "occurrence":
            raise _Reject("unknown defer condition")
        return ConstraintRecord("defer", scope, _ref(until["ref"], identity.epoch),
                                (), identity.source_sha256, span)
    raise _Reject("unknown constraint")


def _check_constraint(record, state):
    if record.kind == "exclude":
        members = set(state.refs() if record.first is None else state.resolve(record.first)[2])
        if any(o.ref in members and o.app in record.apps for o in state.occurrences):
            raise _Clarify("exclusion contradicts proposed sequence")
        return
    a = state.resolve(record.first)
    b = state.resolve(record.second)
    if record.kind == "before":
        if a[1] > b[0]:
            raise _Clarify("before constraint contradicts proposed order")
        return
    if record.kind == "defer":
        if len(b[2]) != 1 or b[1] > a[0]:
            raise _Clarify("defer needs one earlier explicit occurrence")
        return
    raise _Reject("unknown constraint record")


def _valid_constraint(record, epoch):
    if (type(record) is not ConstraintRecord or not _valid_span_record(record.span)
            or not _sha(record.origin_source_sha256) or type(record.apps) is not tuple):
        return False
    if record.kind == "exclude":
        return ((record.first is None or _valid_ref(record.first, epoch)) and record.second is None
                and bool(record.apps) and all(type(x) is str and x in APPS for x in record.apps)
                and len(set(record.apps)) == len(record.apps))
    return (record.kind in ("before", "defer") and _valid_ref(record.first, epoch)
            and _valid_ref(record.second, epoch) and not record.apps)


def _valid_edit_record(record, epoch):
    return (type(record) is EditRecord and record.op in ("drop", "replace", "retain_only", "insert_after")
            and _valid_span_record(record.span) and _sha(record.origin_source_sha256)
            and type(record.scopes) is tuple and 1 <= len(record.scopes) <= MAX_OPENS
            and type(record.inserted) is tuple and len(record.inserted) <= MAX_OPENS
            and all(_valid_ref(x, epoch) for x in record.scopes + record.inserted))


def _trusted_history(history, identity, digest):
    """History is independently provided by the caller, never from the model's JSON."""
    if (type(history) is not TrustedPredecessor or history.complete is not True
            or type(history.plan) is not CompiledPlan or history.plan.complete is not True
            or not _sha(history.plan_sha256) or history.plan_sha256 != digest):
        raise _Clarify("missing or incomplete predecessor plan/digest")
    old = history.plan
    oi = old.identity
    if (not _valid_identity(oi) or oi.caller_id != identity.caller_id
            or oi.session_id != identity.session_id or oi.epoch + 1 != identity.epoch
            or not all(_integer(v, 0) for v in (history.submitted_at, history.invalidated_at, history.observed_at))
            or not history.submitted_at < history.invalidated_at < history.observed_at):
        raise _Clarify("untrusted predecessor identity or clock")
    if (not _sha(old.proposal_sha256)
            or (old.predecessor_sha256 is not None and not _sha(old.predecessor_sha256))
            or type(old.occurrences) is not tuple or not 1 <= len(old.occurrences) <= MAX_OPENS
            or type(old.scopes) is not tuple or not 1 <= len(old.scopes) <= MAX_SCOPES
            or type(old.constraints) is not tuple or len(old.constraints) > MAX_CONSTRAINTS
            or type(old.edits) is not tuple or len(old.edits) > MAX_EDITS):
        raise _Clarify("incomplete trusted predecessor structure")
    if any(type(o) is not OpenOccurrence or not _valid_ref(o.ref, oi.epoch)
           or type(o.app) is not str or o.app not in APPS
           or not _sha(o.origin_source_sha256) or not _valid_span_record(o.span)
           for o in old.occurrences):
        raise _Clarify("invalid predecessor occurrence")
    if any(type(s) is not Scope or not _valid_ref(s.ref, oi.epoch) or type(s.members) is not tuple
           or not 1 <= len(s.members) <= MAX_OPENS or any(not _valid_ref(x, oi.epoch) for x in s.members) for s in old.scopes):
        raise _Clarify("invalid predecessor scope")
    if (len({o.ref for o in old.occurrences}) != len(old.occurrences)
            or len({s.ref for s in old.scopes}) != len(old.scopes)
            or any(not _valid_constraint(c, oi.epoch) for c in old.constraints)
            or any(not _valid_edit_record(e, oi.epoch) for e in old.edits)
            or old.plan_sha256 != digest):
        raise _Clarify("predecessor scope, provenance or digest mismatch")
    # A self-consistent digest/receipt is not sufficient for a structurally
    # impossible old scope. Retained leaves keep their origin epoch and
    # repeat-path prefix; new inserts never become members of an old scope.
    for scope in old.scopes:
        if any(member.origin_epoch != scope.ref.origin_epoch
               or member.rounds[:len(scope.ref.rounds)] != scope.ref.rounds
               for member in scope.members):
            raise _Clarify("predecessor scope member origin/round mismatch")
    origins = {}
    for occurrence in old.occurrences:
        epoch, digest_at_origin = occurrence.ref.origin_epoch, occurrence.origin_source_sha256
        if (origins.setdefault(epoch, digest_at_origin) != digest_at_origin
                or (epoch == oi.epoch and digest_at_origin != oi.source_sha256)):
            raise _Clarify("predecessor source provenance mismatch")
    # A node definition is shared across its repeat occurrences. Round
    # numbers can differ or be absent after edits; ancestor repeat IDs,
    # leaf definition and leaf-vs-container role cannot change.
    node_paths, leaf_definitions = {}, {}
    leaf_refs = {occurrence.ref for occurrence in old.occurrences}
    for occurrence in old.occurrences:
        ref = occurrence.ref
        key = (ref.origin_epoch, ref.node_id)
        path_ids = tuple(repeat_id for repeat_id, _ in ref.rounds)
        definition = (occurrence.app, occurrence.span, occurrence.origin_source_sha256, path_ids)
        if leaf_definitions.setdefault(key, definition) != definition:
            raise _Clarify("predecessor repeated leaf definition mismatch")
        node_paths[key] = path_ids
    for scope in old.scopes:
        ref = scope.ref
        key = (ref.origin_epoch, ref.node_id)
        path_ids = tuple(repeat_id for repeat_id, _ in ref.rounds)
        if node_paths.setdefault(key, path_ids) != path_ids:
            raise _Clarify("predecessor node ancestor repeat identity mismatch")
        if key in leaf_definitions and (ref not in leaf_refs or scope.members != (ref,)):
            raise _Clarify("predecessor leaf node cannot be a container scope")
    # Ref paths also prove the role and ancestor IDs of their Repeat
    # nodes, even if the corresponding old scope has been revoked.
    repeat_paths, repeat_round_lower = {}, {}
    for ref in (*leaf_refs, *(scope.ref for scope in old.scopes)):
        for depth, (repeat_id, number) in enumerate(ref.rounds):
            key = (ref.origin_epoch, repeat_id)
            path_ids = tuple(ancestor_id for ancestor_id, _ in ref.rounds[:depth])
            if (key in leaf_definitions or node_paths.get(key, path_ids) != path_ids
                    or repeat_paths.setdefault(key, path_ids) != path_ids):
                raise _Clarify("predecessor inferred repeat role/path mismatch")
            repeat_round_lower[key] = max(2, number, repeat_round_lower.get(key, 2))
    # Each surviving leaf definition was expanded once in every round of
    # each ancestor Repeat. Across known leaves of one Repeat definition,
    # the sum of suffix products is a lower bound on its original OPENs.
    # Do not add separate definitions globally: distinct edit subtrees
    # can each have expanded within the cap after earlier deletions.
    repeat_min_opens = {}
    for (origin, _), (_, _, _, path_ids) in leaf_definitions.items():
        product = 1
        for repeat_id in reversed(path_ids):
            key = (origin, repeat_id)
            product *= repeat_round_lower[key]
            repeat_min_opens[key] = repeat_min_opens.get(key, 0) + product
            if repeat_min_opens[key] > MAX_OPENS:
                raise _Clarify("predecessor minimum repeat expansion exceeds OPEN bound")
    for scope in old.scopes:
        ref = scope.ref
        if (ref.origin_epoch, ref.node_id) in repeat_paths:
            depth = len(ref.rounds)
            descendants = tuple(o.ref for o in old.occurrences
                                if o.ref.origin_epoch == ref.origin_epoch
                                and o.ref.rounds[:depth] == ref.rounds
                                and len(o.ref.rounds) > depth
                                and o.ref.rounds[depth][0] == ref.node_id)
            if scope.members != descendants:
                raise _Clarify("predecessor repeat scope descendants mismatch")
    # Edits may delete rounds or interpose newer origin leaves. They
    # cannot reverse the retained rounds of the same Repeat instance.
    latest_rounds, body_rounds, definition_blocks, repeat_intervals = {}, {}, {}, {}
    for position, occurrence in enumerate(old.occurrences):
        ref = occurrence.ref
        for depth, (repeat_id, number) in enumerate(ref.rounds):
            instance = (ref.origin_epoch, ref.rounds[:depth], repeat_id)
            if number < latest_rounds.get(instance, 0):
                raise _Clarify("predecessor repeat round order mismatch")
            latest_rounds[instance] = number
            first, _ = repeat_intervals.get(instance, (position, position))
            repeat_intervals[instance] = (first, position)
            # Compare surviving leaves of the same fixed Repeat body across
            # rounds after removing invocation/round prefix. Preserve inner
            # relative Repeat paths; new-origin insertions cannot enter it.
            relative = (ref.node_id, ref.rounds[depth + 1:])
            body_rounds.setdefault(instance, {}).setdefault(number, []).append(relative)
            # A Repeat definition is also shared across its different outer
            # invocations. Forget the inner round number at this level:
            # each nearest nested Repeat is one contiguous body block,
            # while a leaf not under a nested Repeat is its own block.
            # Seq wrappers do not change this ordered projection.
            definition = (ref.origin_epoch, repeat_id)
            invocation_round = ref.rounds[:depth + 1]
            projected = definition_blocks.setdefault(definition, {}).setdefault(invocation_round, [])
            block = (("repeat", ref.rounds[depth + 1][0]) if len(ref.rounds) > depth + 1
                     else ("open", ref.node_id))
            # New-origin insertions and leaves outside this Repeat do not
            # enter the projection. Surviving members of one source block
            # may be adjacent after filtering, but cannot straddle another
            # block from the same fixed body round.
            if not projected or projected[-1] != block:
                if block in projected:
                    raise _Clarify("predecessor repeat body block is not contiguous")
                projected.append(block)
    # An originally contiguous Repeat subtree can be split by later
    # inserts, never by a strictly older retained leaf: edits do not move
    # old leaves. Equal-origin outside leaves may be inserted by a later
    # local edit in that same version, so do not reject them here.
    for (origin, _, _), (first, last) in repeat_intervals.items():
        if any(o.ref.origin_epoch < origin for o in old.occurrences[first:last + 1]):
            raise _Clarify("predecessor older leaf interposes newer repeat")
    for rounds in (*body_rounds.values(), *definition_blocks.values()):
        # Surviving per-round orders must be compatible subsequences of one
        # fixed body order, both for relative leaf occurrences within an
        # invocation and for direct blocks across all invocations. Deletion
        # may conceal comparisons but cannot make their union cyclic.
        earlier = {}
        for members in rounds.values():
            for member in members:
                earlier.setdefault(member, set())
            for left, right in zip(members, members[1:]):
                earlier[right].add(left)
        while earlier:
            ready = {member for member, incoming in earlier.items() if not incoming}
            if not ready:
                raise _Clarify("predecessor repeat body relative order mismatch")
            earlier = {member: incoming - ready for member, incoming in earlier.items()
                       if member not in ready}
    # True tree scopes are disjoint or nested/equal. Valid retained scopes
    # never grow to include a different newly inserted subtree.
    memberships = [frozenset(scope.members) for scope in old.scopes]
    for i, left in enumerate(memberships):
        if any(left & right and not (left <= right or right <= left) for right in memberships[i + 1:]):
            raise _Clarify("predecessor scope membership is not laminar")

    # The plan's edits are only from its own version. Inherited constraints
    # may reference older scopes or be global, so only current-origin scope
    # references reliably imply the current source for a constraint.
    if any(edit.origin_source_sha256 != oi.source_sha256
           or any(ref.origin_epoch != oi.epoch for ref in edit.inserted)
           for edit in old.edits):
        raise _Clarify("predecessor edit provenance mismatch")
    if any(any(ref is not None and ref.origin_epoch == oi.epoch for ref in (c.first, c.second))
           and c.origin_source_sha256 != oi.source_sha256 for c in old.constraints):
        raise _Clarify("predecessor current-scope constraint provenance mismatch")

    state = _State(old.occurrences, ((s.ref, s.members) for s in old.scopes))
    for ref in state.scopes:
        state.resolve(ref)
    for ref in state.refs():
        if state.scopes.get(ref) != (ref,):
            raise _Clarify("incomplete predecessor occurrence scope")
    for c in old.constraints:
        _check_constraint(c, state)
    if type(history.receipts) is not tuple or len(history.receipts) != len(old.occurrences):
        raise _Clarify("missing predecessor receipt")
    refs = set(state.refs())
    seen = set()
    for r in history.receipts:
        if (type(r) is not Receipt or not _valid_ref(r.occurrence, oi.epoch)
                or r.occurrence not in refs or r.occurrence in seen
                or r.caller_id != oi.caller_id or r.session_id != oi.session_id
                or not _integer(r.epoch, 1) or r.epoch != oi.epoch
                or not _sha(r.plan_sha256) or r.plan_sha256 != digest or type(r.state) is not str or r.state != "pending"):
            raise _Clarify("predecessor receipt not uniquely bound and pending")
        seen.add(r.occurrence)
    if seen != refs:
        raise _Clarify("incomplete pending predecessor receipt evidence")
    return state, list(old.constraints)


def _apply_edit(obj, state, budget, identity, seen, seen_members):
    if type(obj) is not dict:
        raise _Reject("edit object required")
    op = obj.get("op")
    if op == "retain_only":
        _keys(obj, {"op", "scopes", "span"})
        if type(obj["scopes"]) is not list or not 1 <= len(obj["scopes"]) <= MAX_OPENS:
            raise _Reject("retain_only needs scopes")
        refs = tuple(_ref(x, identity.epoch) for x in obj["scopes"])
    elif op == "drop":
        _keys(obj, {"op", "scope", "span"})
        refs = (_ref(obj["scope"], identity.epoch),)
    elif op in ("replace", "insert_after"):
        _keys(obj, {"op", "scope", "tree", "span"})
        refs = (_ref(obj["scope"], identity.epoch),)
    else:
        raise _Reject("unknown edit")
    if len(set(refs)) != len(refs) or any(ref in seen for ref in refs):
        raise _Reject("repeated patch scope")
    seen.update(refs)
    span = _span(obj["span"], budget.source)
    resolved = [state.resolve(ref) for ref in refs]
    member_sets = [members for _, _, members in resolved]
    if len(set(member_sets)) != len(member_sets) or any(m in seen_members for m in member_sets):
        raise _Reject("repeated patch membership through scope aliases")
    seen_members.update(member_sets)
    inserted = ()
    if op == "retain_only":
        keep = set()
        for _, _, members in resolved:
            if keep.intersection(members):
                raise _Clarify("overlapping retain scopes")
            keep.update(members)
        state.remove(set(state.refs()) - keep)
    else:
        start, stop, members = resolved[0]
        if op in ("replace", "insert_after"):
            new = _expand(budget.node(obj["tree"]), identity)
            inserted = tuple(new.refs())
            if op == "replace":
                state.remove(members)
            state.insert(start if op == "replace" else stop, new)
        else:
            state.remove(members)
    state.prune()
    state.bounded()
    return EditRecord(op, refs, inserted, identity.source_sha256, span)


def _program(program, source, identity, history, proposal_digest):
    if type(program) is not dict:
        raise _Reject("program object required")
    budget = _Budget(source)
    edits = []
    constraints = []
    predecessor_sha = None
    kind = program.get("kind")
    if history is not None and (kind != "revise" or type(program.get("base")) is not dict
                                or program["base"].get("kind") != "predecessor"):
        # Supplying history means the trusted caller marked this request as linked.
        # A proposal cannot evade the pending-receipt gate by choosing a fresh/local base.
        raise _Clarify("caller-linked history requires explicit predecessor revision")
    if kind == "new":
        _keys(program, {"kind", "tree", "constraints"})
        state = _expand(budget.node(program["tree"]), identity)
    elif kind == "revise":
        _keys(program, {"kind", "base", "edits", "constraints"})
        base = program["base"]
        if type(base) is not dict:
            raise _Reject("revision base object")
        if base.get("kind") == "local":
            _keys(base, {"kind", "tree"})
            state = _expand(budget.node(base["tree"]), identity)
        elif base.get("kind") == "predecessor":
            _keys(base, {"kind", "plan_sha256"})
            if not _sha(base["plan_sha256"]):
                raise _Reject("malformed predecessor digest")
            predecessor_sha = base["plan_sha256"]
            state, constraints = _trusted_history(history, identity, predecessor_sha)
        else:
            raise _Reject("unknown revision base")
        if type(program["edits"]) is not list or not 1 <= len(program["edits"]) <= MAX_EDITS:
            raise _Reject("nonempty bounded revision edits required")
        seen, seen_members = set(), set()
        for edit in program["edits"]:
            edits.append(_apply_edit(edit, state, budget, identity, seen, seen_members))
    else:
        raise _Reject("unknown program")
    raw = program["constraints"]
    if type(raw) is not list or len(raw) + len(constraints) > MAX_CONSTRAINTS:
        raise _Reject("constraint bound")
    constraints.extend(_constraint_record(c, source, identity) for c in raw)
    for c in constraints:
        _check_constraint(c, state)
    state.bounded()
    state.prune()
    if len(state.scopes) > MAX_SCOPES:
        raise _Reject("expanded scope bound exceeded")
    scopes = tuple(Scope(ref, members) for ref, members in sorted(state.scopes.items()))
    return CompiledPlan(identity, proposal_digest, predecessor_sha, tuple(state.occurrences), scopes,
                        tuple(constraints), tuple(edits))


def compile_shadow(source: str, raw: str, *, identity: RequestIdentity,
                   current: Callable[[], CurrentStamp],
                   predecessor: TrustedPredecessor | None = None) -> CompileDecision:
    """Compile only an explicitly bound proposal. Never infer semantics or authorize execution."""
    try:
        valid_source = (type(source) is str and bool(source.strip()) and len(source) <= MAX_SOURCE
                        and "\x00" not in source and _valid_identity(identity)
                        and identity.source_sha256 == _hash_text(source))
    except (UnicodeError, ValueError):
        valid_source = False
    if not valid_source:
        return CompileDecision("rejected", "invalid trusted request source/identity")
    if not _same_current(current, identity):
        return CompileDecision("cancelled", "request is stale or cancelled")
    try:
        if type(raw) is not str or not raw.strip() or len(raw) > MAX_PROPOSAL:
            raise _Reject("invalid complete proposal envelope")
        obj = json.loads(raw, object_pairs_hook=_pairs, parse_constant=_constant)
        _keys(obj, {"schema", "identity", "status", "program", "unresolved"})
        if obj["schema"] != SCHEMA or obj["identity"] != identity.wire():
            raise _Reject("proposal/request identity mismatch")
        # Python bool compares equal to 1; an echoed epoch must still be a strict int.
        _keys(obj["identity"], {"caller_id", "session_id", "epoch", "source_sha256"})
        if not _integer(obj["identity"]["epoch"], 1):
            raise _Reject("invalid echoed epoch")
        if obj["status"] == "clarify":
            unresolved = obj["unresolved"]
            if obj["program"] is not None or type(unresolved) is not list or not 1 <= len(unresolved) <= MAX_EDITS:
                raise _Reject("invalid clarification envelope")
            for reason in unresolved:
                _keys(reason, {"reason", "span"})
                if type(reason["reason"]) is not str or reason["reason"] not in REASONS:
                    raise _Reject("unknown clarification reason")
                _span(reason["span"], source)
            raise _Clarify("model reported unresolved intent")
        if obj["status"] != "proposal" or obj["unresolved"] != []:
            raise _Reject("invalid proposal status")
        plan = _program(obj["program"], source, identity, predecessor, _digest(obj))
        result = CompileDecision("proposed", "structural compilation only; no semantic or action authorization", plan)
    except _Clarify as exc:
        result = CompileDecision("clarify", str(exc))
    except (_Reject, ValueError, TypeError, RecursionError, OverflowError):
        result = CompileDecision("rejected", "malformed or out-of-bounds transaction proposal")
    if not _same_current(current, identity):
        return CompileDecision("cancelled", "request changed during compilation")
    return result
