"""CWP1 opt-in compact representation of the frozen verbose AST wire.

Pure structural codec. It never repairs evidence, compiles an action, calls a
model, or authorizes execution. See research/DUPLEX_COMPACT_AST_WIRE_PROTOCOL.md.
The existing verbose compiler and host seal remain the semantic authorities.
"""
from __future__ import annotations

import hashlib
import json
import re

from . import transaction_ast as ast
from . import matched_transaction_shadow as matched

MODE = "openskydive.transaction-ast.compact-wire.cwp1"
ARM = "compact_ast_cwp1"
MAX_BODY = ast.MAX_PROPOSAL
MAX_BODY_BYTES = 4 * MAX_BODY
MAX_JSON_NESTING = 64
MAX_INT = 2**53
_NODE = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,31}\Z")
_HASH = re.compile(r"[0-9a-f]{64}\Z")


class WireError(ValueError):
    """Malformed or out-of-bound CWP1 data; no repaired candidate."""


def canonical(value) -> str:
    """Same canonical JSON data encoding as the old seal; not text coercion."""
    try:
        text = json.dumps(value, ensure_ascii=False, sort_keys=True,
                          separators=(",", ":"), allow_nan=False)
        text.encode("utf-8")
        return text
    except (ValueError, TypeError, RecursionError, UnicodeError, OverflowError) as exc:
        raise WireError("invalid canonical wire data") from exc


def _need(ok, reason):
    if not ok:
        raise WireError(reason)


def _text(value, reason="invalid Unicode string"):
    _need(type(value) is str, reason)
    try:
        value.encode("utf-8")
    except UnicodeError as exc:
        raise WireError(reason) from exc
    return value


def _int(value, lo, hi=MAX_INT):
    _need(type(value) is int and lo <= value <= hi, "invalid exact integer")
    return value


def _nodeid(value):
    _need(type(value) is str and _NODE.fullmatch(value) is not None, "invalid node ID")
    return value


def _app(value):
    _need(type(value) is str and value in ast.APPS, "unknown OPEN target")
    return value


def _reason(value):
    _need(type(value) is str and value in ast.REASONS, "unknown unresolved reason")
    return value


def _name(value):
    _text(value, "invalid identity name")
    _need(bool(value.strip()) and len(value) <= 80 and "\x00" not in value,
          "invalid identity name")
    return value


def _source(value):
    _text(value, "invalid source Unicode")
    _need(bool(value.strip()) and len(value) <= ast.MAX_SOURCE and "\x00" not in value,
          "invalid trusted source")
    return value


def _list(value, lo, hi, reason="invalid bounded list"):
    _need(type(value) is list and lo <= len(value) <= hi, reason)
    return value


def _shape(value, names):
    _need(type(value) is dict and set(value) == set(names), "unexpected exact object shape")
    return [value[k] for k in names]


def _array(value, arity):
    _need(type(value) is list and len(value) == arity, "unexpected exact array arity")
    return value


def _raw_body_bound(raw):
    _need(type(raw) is str and bool(raw.strip()) and len(raw) <= MAX_BODY,
          "invalid complete body size")
    try:
        _need(len(raw.encode("utf-8")) <= MAX_BODY_BYTES, "body UTF-8 bound")
    except UnicodeError as exc:
        raise WireError("invalid body Unicode") from exc


def _nesting(raw):
    # Defensive pre-parse ceiling, not a parser or repair operation. Quoted
    # structural characters and escapes are not counted as nesting.
    stack = []
    quoted = escaped = False
    for ch in raw:
        if quoted:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                quoted = False
        elif ch == '"':
            quoted = True
        elif ch in "[{":
            stack.append(ch)
            _need(len(stack) <= MAX_JSON_NESTING, "JSON nesting bound")
        elif ch in "]}":
            _need(bool(stack) and stack.pop() == ("[" if ch == "]" else "{"),
                  "malformed JSON structure")
    _need(not quoted and not stack, "incomplete JSON structure")


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        _need(key not in result, "duplicate JSON key")
        result[key] = value
    return result


def _noninteger(_):
    raise WireError("noninteger/nonfinite JSON number")


def parse_body(raw):
    """Parse exact one bounded raw body in either wire, before typed mapping."""
    _raw_body_bound(raw)
    _nesting(raw)
    try:
        return json.loads(raw, object_pairs_hook=_pairs, parse_float=_noninteger,
                          parse_constant=_noninteger)
    except (ValueError, TypeError, RecursionError, OverflowError) as exc:
        if isinstance(exc, WireError):
            raise
        raise WireError("malformed complete JSON body") from exc


# Fixed constructor tables; no aliases, implicit defaults, or tag inference.
_TOP = {"proposal": ("P", ("program", "unresolved")),
        "clarify": ("C", ("program", "unresolved"))}
_PROGRAM = {"new": ("N", ("tree", "constraints")),
            "revise": ("V", ("base", "edits", "constraints"))}
_BASE = {"local": ("L", ("tree",)), "predecessor": ("H", ())}
_NODE_SHAPES = {"open": ("O", ("id", "span", "app")),
                "seq": ("S", ("id", "span", "items")),
                "repeat": ("R", ("id", "span", "rounds", "body")),
                "unresolved": ("U", ("id", "span", "reason"))}
_EDIT = {"drop": ("D", ("scope", "span")),
         "replace": ("X", ("scope", "tree", "span")),
         "insert_after": ("I", ("scope", "tree", "span")),
         "retain_only": ("K", ("scopes", "span"))}
_CONSTRAINT = {"before": ("B", ("first", "second", "span")),
               "exclude": ("E", ("scope", "apps", "span")),
               "defer": ("F", ("scope", "until", "span"))}
_UNTIL = {"occurrence": ("Q", ("ref",)), "external": ("Z", ("span",))}
_CONTEXT = ("current_text", "identity", "caller_link", "prior")
_IDENTITY = ("caller_id", "session_id", "epoch", "source_sha256")
_LINK = ("previous_turn_id", "predecessor_caller_id", "predecessor_session_id",
         "predecessor_epoch", "submitted_at", "invalidated_at", "observed_at",
         "complete", "receipt_policy")
_PRIOR = ("text", "identity", "occurrences", "scopes", "constraints")


class _Mapping:
    def __init__(self, pack):
        self.pack = pack

    def fields(self, value, names):
        return _shape(value, names) if self.pack else _array(value, len(names))

    def out(self, names, values):
        return list(values) if self.pack else dict(zip(names, values, strict=True))

    def variant(self, value, disc, choices):
        if self.pack:
            _need(type(value) is dict, "unexpected verbose object")
            kind = value.get(disc)
            _need(type(kind) is str and kind in choices, "unknown verbose constructor")
            tag, names = choices[kind]
            _shape(value, (disc, *names))
            values = [value[k] for k in names]
        else:
            _need(type(value) is list and bool(value) and type(value[0]) is str,
                  "missing compact tag")
            bytag = {tag: (kind, names) for kind, (tag, names) in choices.items()}
            tag = value[0]
            _need(tag in bytag, "unknown compact constructor")
            kind, names = bytag[tag]
            _array(value, 1 + len(names))
            values = value[1:]
        return kind, tag, names, values

    def emit(self, disc, kind, tag, names, values):
        if self.pack:
            return [tag, *values]
        return {disc: kind, **dict(zip(names, values, strict=True))}

    def tagged_fields(self, value, tag, names):
        if self.pack:
            return _shape(value, names)
        _array(value, 1 + len(names))
        _need(type(value[0]) is str and value[0] == tag, "unexpected compact context tag")
        return value[1:]

    def tagged_out(self, tag, names, values):
        return [tag, *values] if self.pack else dict(zip(names, values, strict=True))

    def ref(self, value, epoch):
        names = ("origin_epoch", "node_id", "rounds")
        old_epoch, node, rounds = self.fields(value, names)
        _int(old_epoch, 1, epoch)
        _nodeid(node)
        seen = {node}
        mapped = []
        for entry in _list(rounds, 0, ast.MAX_DEPTH - 1, "round path bound"):
            sub = ("repeat_id", "round")
            rid, number = self.fields(entry, sub)
            _nodeid(rid)
            _int(number, 1, ast.MAX_OPENS)
            _need(rid not in seen, "duplicate ID in stable reference path")
            seen.add(rid)
            mapped.append(self.out(sub, (rid, number)))
        return self.out(names, (old_epoch, node, mapped))

    def ref_or_null(self, value, epoch):
        return None if value is None else self.ref(value, epoch)

    def apps(self, value, minimum):
        result = [_app(x) for x in _list(value, minimum, len(ast.APPS), "exclusion target bound")]
        _need(len(result) == len(set(result)), "duplicate exclusion target")
        return result


class _BodyMapping(_Mapping):
    def __init__(self, pack, source, epoch):
        super().__init__(pack)
        self.source = _source(source)
        self.epoch = _int(epoch, 1)
        self.ids = set()

    def span(self, value):
        names = ("start", "end", "text")
        start, end, text = self.fields(value, names)
        _int(start, 0, len(self.source))
        _int(end, 1, len(self.source))
        _need(start < end and type(text) is str and text == self.source[start:end],
              "invalid exact source span echo")
        return self.out(names, (start, end, text))

    def reason(self, value):
        names = ("reason", "span")
        reason, span = self.fields(value, names)
        return self.out(names, (_reason(reason), self.span(span)))

    def node(self, value, depth=1):
        _need(depth <= ast.MAX_DEPTH, "tree depth bound")
        kind, tag, names, values = self.variant(value, "kind", _NODE_SHAPES)
        node, span = values[:2]
        _nodeid(node)
        _need(node not in self.ids and len(self.ids) < ast.MAX_NODES,
              "invalid duplicate or excessive node ID")
        self.ids.add(node)
        base = [node, self.span(span)]
        if kind == "open":
            base.append(_app(values[2]))
        elif kind == "seq":
            base.append([self.node(x, depth + 1) for x in
                         _list(values[2], 1, ast.MAX_OPENS, "sequence item bound")])
        elif kind == "repeat":
            base.extend((_int(values[2], 2, ast.MAX_OPENS), self.node(values[3], depth + 1)))
        else:
            # U is explicitly preserved; never return early before validating
            # later siblings and other spans. The original compiler clarifies.
            base.append(_reason(values[2]))
        return self.emit("kind", kind, tag, names, base)

    def base(self, value):
        kind, tag, names, values = self.variant(value, "kind", _BASE)
        return self.emit("kind", kind, tag, names,
                         [self.node(values[0])] if kind == "local" else [])

    def edit(self, value):
        kind, tag, names, values = self.variant(value, "op", _EDIT)
        if kind == "retain_only":
            vals = [[self.ref(x, self.epoch) for x in
                     _list(values[0], 1, ast.MAX_OPENS, "retain scope bound")], self.span(values[1])]
        elif kind == "drop":
            vals = [self.ref(values[0], self.epoch), self.span(values[1])]
        else:
            vals = [self.ref(values[0], self.epoch), self.node(values[1]), self.span(values[2])]
        return self.emit("op", kind, tag, names, vals)

    def until(self, value):
        kind, tag, names, values = self.variant(value, "kind", _UNTIL)
        vals = [self.ref(values[0], self.epoch) if kind == "occurrence" else self.span(values[0])]
        return self.emit("kind", kind, tag, names, vals)

    def constraint(self, value):
        kind, tag, names, values = self.variant(value, "kind", _CONSTRAINT)
        if kind == "before":
            vals = [self.ref(values[0], self.epoch), self.ref(values[1], self.epoch), self.span(values[2])]
        elif kind == "exclude":
            vals = [self.ref_or_null(values[0], self.epoch), self.apps(values[1], 1), self.span(values[2])]
        else:
            vals = [self.ref(values[0], self.epoch), self.until(values[1]), self.span(values[2])]
        return self.emit("kind", kind, tag, names, vals)

    def program(self, value):
        kind, tag, names, values = self.variant(value, "kind", _PROGRAM)
        if kind == "new":
            vals = [self.node(values[0]), [self.constraint(x) for x in
                    _list(values[1], 0, ast.MAX_CONSTRAINTS, "constraint bound")]]
        else:
            vals = [self.base(values[0]), [self.edit(x) for x in
                    _list(values[1], 1, ast.MAX_EDITS, "edit bound")],
                    [self.constraint(x) for x in _list(values[2], 0, ast.MAX_CONSTRAINTS,
                                                      "constraint bound")]]
        return self.emit("kind", kind, tag, names, vals)

    def body(self, value):
        kind, tag, names, values = self.variant(value, "status", _TOP)
        program, unresolved = values
        if kind == "proposal":
            _list(unresolved, 0, 0, "proposal unresolved must be explicit empty list")
            vals = [self.program(program), []]
        else:
            _need(program is None, "clarification program must be explicit null")
            vals = [None, [self.reason(x) for x in
                          _list(unresolved, 1, ast.MAX_EDITS, "clarification reason bound")]]
        return self.emit("status", kind, tag, names, vals)


def pack_body(value, *, source, epoch):
    """Canonical typed verbose data -> compact arrays. No semantic compilation."""
    compact = _BodyMapping(True, source, epoch).body(value)
    _raw_body_bound(canonical(value))
    _raw_body_bound(canonical(compact))
    return compact


def expand_body(value, *, source, epoch):
    """Compact arrays -> canonical typed verbose data. Validate all explicit echoes."""
    verbose = _BodyMapping(False, source, epoch).body(value)
    _raw_body_bound(canonical(value))
    _raw_body_bound(canonical(verbose))
    return verbose


def encode_verbose(raw, *, source, epoch) -> str:
    """Strict original raw text -> canonical compact raw text (not a fallback)."""
    return canonical(pack_body(parse_body(raw), source=source, epoch=epoch))


def decode_compact(raw, *, source, epoch) -> str:
    """Strict compact raw text -> canonical verbose unsealed body bytes."""
    return canonical(expand_body(parse_body(raw), source=source, epoch=epoch))


class _ContextMapping(_Mapping):
    """Host-produced prior information only; full private history is untouched."""

    def identity(self, value, source):
        caller, session, epoch, digest = self.fields(value, _IDENTITY)
        _name(caller)
        _name(session)
        _int(epoch, 1)
        _need(type(digest) is str and _HASH.fullmatch(digest) is not None and
              digest == hashlib.sha256(source.encode("utf-8")).hexdigest(), "source identity mismatch")
        return self.out(_IDENTITY, (caller, session, epoch, digest)), epoch

    def link(self, value):
        vals = self.fields(value, _LINK)
        for k in vals[:3]:
            _name(k)
        _int(vals[3], 1)
        for clock in vals[4:7]:
            _int(clock, 0)
        _need(type(vals[7]) is bool, "caller link complete flag type")
        _need(type(vals[8]) is str and vals[8] in matched.RECEIPTS, "caller receipt policy")
        # Do not repair or enforce relationship here; the original source gate
        # independently decides whether the caller actually has usable history.
        return self.out(_LINK, vals)

    def prior(self, value):
        old_text, identity, occurrences, scopes, constraints = self.tagged_fields(value, "H", _PRIOR)
        _source(old_text)
        ident, epoch = self.identity(identity, old_text)
        occ = []
        fields = ("ordinal", "app", "ref")
        for i, row in enumerate(_list(occurrences, 1, ast.MAX_OPENS, "prior occurrence bound"), 1):
            ordinal, app, ref = self.fields(row, fields)
            _need(_int(ordinal, 1, ast.MAX_OPENS) == i, "prior occurrence ordinal order")
            occ.append(self.out(fields, (ordinal, _app(app), self.ref(ref, epoch))))
        sc = []
        fields = ("ref", "member_ordinals")
        for row in _list(scopes, 1, ast.MAX_SCOPES, "prior scope bound"):
            ref, members = self.fields(row, fields)
            ints = [_int(i, 1, len(occ)) for i in
                    _list(members, 1, len(occ), "prior member bound")]
            _need(len(ints) == len(set(ints)), "duplicate prior member ordinal")
            sc.append(self.out(fields, (self.ref(ref, epoch), ints)))
        cs = []
        fields = ("kind", "first", "second", "apps")
        for row in _list(constraints, 0, ast.MAX_CONSTRAINTS, "prior constraint bound"):
            k, first, second, apps = self.fields(row, fields)
            _need(type(k) is str and k in _CONSTRAINT, "invalid prior constraint kind")
            vals = (k, self.ref_or_null(first, epoch), self.ref_or_null(second, epoch), self.apps(apps, 0))
            cs.append(self.out(fields, vals))
        return self.tagged_out("H", _PRIOR, (old_text, ident, occ, sc, cs))

    def context(self, value):
        text, identity, link, prior = self.tagged_fields(value, "Q", _CONTEXT)
        _source(text)
        identity, _ = self.identity(identity, text)
        # No model-body character cap on the host context. Prompt-token budget
        # remains the existing runner's gate, without view truncation.
        vals = (text, identity, None if link is None else self.link(link),
                None if prior is None else self.prior(prior))
        return self.tagged_out("Q", _CONTEXT, vals)


def pack_context(value):
    return _ContextMapping(True).context(value)


def expand_context(value):
    return _ContextMapping(False).context(value)
