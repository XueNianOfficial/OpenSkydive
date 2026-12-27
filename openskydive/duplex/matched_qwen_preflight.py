"""Resource-only preflight helpers. No model, device or subprocess on import."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

from . import transaction_ast as ast
from . import matched_transaction_shadow as matched

EXPECTED_REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
EXPECTED_WEIGHT_BYTES = 9319737856
EXPECTED_SHARDS = {
    "model.safetensors-00001-of-00002.safetensors": "26a93f066e1916adb13453dae5a0c707c0fbc71299ed98779571a907b8e74c61",
    "model.safetensors-00002-of-00002.safetensors": "cb544bd9bfae93dc59b0f22b292f5933573854a7f9b97835c67060d7d910e188",
}
EXPECTED_TOKENIZER = {
    "tokenizer.json": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    "chat_template.jinja": "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715",
}
# This exact Hub revision publishes no generation_config.json. A local one
# would override the model-config default despite sharing the pinned weights.
UNPUBLISHED_GENERATION_CONFIG = "generation_config.json"
GENERATION_CONFIG_SOURCE = "model_config_default"
EXPECTED_MODEL_EOS = 248044
EXPECTED_TOKENIZER_EOS = 248046
EXPECTED_EOS = frozenset((EXPECTED_MODEL_EOS, EXPECTED_TOKENIZER_EOS))
REQUIRED_CONFIG = frozenset(("model.safetensors.index.json", "config.json",
                             "tokenizer_config.json", "tokenizer.json", "chat_template.jinja"))
OPTIONAL_CONFIG = frozenset(("processor_config.json", "preprocessor_config.json",
                             "video_preprocessor_config.json", "special_tokens_map.json",
                             "added_tokens.json", "vocab.json", "merges.txt", "tokenizer.model",
                             "sentencepiece.bpe.model", "spiece.model", "chat_template.json"))
PROMPT_TIERS = (4096, 6144, 8192)
OUTPUT_TIERS = (1024, 1536, 2048)
SHORT = "甲乙丙丁戊己庚辛壬癸。"
LONG = ("甲乙丙丁戊己庚辛壬癸" * 52)[:512]
STRESS_SYSTEM = ("Synthetic transport resource control. Output the decimal digit 7 separated by single ASCII "
                 "spaces until the harness stops. No explanation.")
SMOKE = "打开便签"
CALLS = (("warm", 64, 30), ("stress_short", 128, 45), ("stress_medium", 512, 75),
         ("stress_long", None, 120), ("smoke_flat", None, 60), ("smoke_ast", None, 60),
         ("smoke_ledger", None, 60))
STATIC_CANARY_KEYS = (("simple", "flat"), ("simple", "ast"), ("dense", "flat"), ("dense", "ast"),
                      ("nested_replace_group", "flat"), ("replace_group", "flat"),
                      ("nested_replace_group", "ast"), ("replace_group", "ast"),
                      ("nested_drop_insert", "flat"), ("drop_insert", "flat"),
                      ("nested_drop_insert", "ast"), ("drop_insert", "ast"),
                      ("native_simple", "ledger"))
LOAD_SECONDS = 120
FINALIZATION_SECONDS = 60
TOTAL_SECONDS = 720
EXIT_GUARD_SECONDS = 2
COLD_WAIT_SECONDS = 90
COLD_STABLE_SECONDS = 30
RESERVED_CAP_MIB = 16384
BOARD_FREE_MIB = 12288
BOARD_TEMP_LIMIT = 85
COLD_FREE_MIB = 20480
COLD_UTIL_LIMIT = 15


class PreflightError(ValueError):
    pass


@dataclass(frozen=True)
class SnapshotSpec:
    revision: str
    total_weight_bytes: int
    shards: dict[str, str]
    tokenizer: dict[str, str]


EXPECTED = SnapshotSpec(EXPECTED_REVISION, EXPECTED_WEIGHT_BYTES, EXPECTED_SHARDS, EXPECTED_TOKENIZER)


def _pairs(items):
    out = {}
    for k, v in items:
        if k in out:
            raise PreflightError("duplicate JSON key in local configuration")
        out[k] = v
    return out


def _const(_):
    raise PreflightError("nonfinite local configuration value")


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=_pairs, parse_constant=_const)


def digest(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _json_digest(obj):
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def _has_custom_code(value):
    if type(value) is dict:
        return bool(value.get("auto_map")) or any(_has_custom_code(v) for v in value.values())
    if type(value) is list:
        return any(_has_custom_code(x) for x in value)
    return False


def fingerprint_model(directory, *, spec=EXPECTED):
    """Read only the explicit local snapshot; production never overrides EXPECTED."""
    root = Path(directory).resolve(strict=True)
    if not root.is_dir():
        raise PreflightError("model location is not a directory")
    entries = tuple(root.iterdir())
    # Reject even a differently cased name or non-file alias on Windows.
    if any(p.name.casefold() == UNPUBLISHED_GENERATION_CONFIG for p in entries):
        raise PreflightError("unpublished generation configuration would override fixed snapshot default")
    files = {p.name: p for p in entries if p.is_file()}
    missing = REQUIRED_CONFIG - files.keys()
    if missing:
        raise PreflightError("required local model artifacts missing: " + ", ".join(sorted(missing)))
    if {name for name in files if name.endswith(".safetensors")} != set(spec.shards):
        raise PreflightError("unexpected local weight shard inventory")
    if any(name.endswith(".py") for name in files):
        raise PreflightError("unexpected local executable model implementation")
    # Unknown auxiliary config could affect AutoProcessor/Tokenizer. Refuse
    # rather than silently omit it from the fingerprint.
    unknown = {name for name in files if Path(name).suffix in (".json", ".jinja", ".model", ".txt")
               and name not in REQUIRED_CONFIG | OPTIONAL_CONFIG
               and name.lower() not in ("license.txt", "readme.txt", "notice.txt")}
    if unknown:
        raise PreflightError("unreviewed auxiliary model configuration")
    # Admit every selected path before any JSON parse or hash content read,
    # including the index. Retain resolved in-snapshot paths for the reads,
    # rather than validating an alias then reopening its original spelling.
    selected = sorted(REQUIRED_CONFIG | (OPTIONAL_CONFIG & files.keys()) | set(spec.shards))
    admitted = {}
    for name in selected:
        resolved = files[name].resolve(strict=True)
        if resolved.parent != root or not resolved.is_file():
            raise PreflightError("local model artifact resolves outside snapshot or is not a file")
        admitted[name] = resolved
    index = load_json(admitted["model.safetensors.index.json"])
    if (type(index) is not dict or type(index.get("metadata")) is not dict
            or type(index.get("weight_map")) is not dict
            or index["metadata"].get("total_size") != spec.total_weight_bytes
            or set(index["weight_map"].values()) != set(spec.shards)):
        raise PreflightError("local model index mismatch")
    facts, configs = {}, {}
    for name, path in admitted.items():
        facts[name] = {"bytes": path.stat().st_size, "sha256": digest(path)}
        if name.endswith(".json") and name not in ("tokenizer.json", "vocab.json", "model.safetensors.index.json"):
            configs[name] = load_json(path)
            if _has_custom_code(configs[name]):
                raise PreflightError("local configuration requests custom executable code")
    for name, expected in {**spec.shards, **spec.tokenizer}.items():
        if name not in facts or facts[name]["sha256"] != expected:
            raise PreflightError("pinned local snapshot hash mismatch")
    model_config = configs["config.json"]
    if type(model_config) is not dict or model_config.get("architectures") != ["Qwen3_5ForConditionalGeneration"]:
        raise PreflightError("unexpected local model architecture")
    text_config = model_config.get("text_config")
    root_eos = model_config.get("eos_token_id")
    if (type(text_config) is not dict or type(text_config.get("eos_token_id")) is not int
            or text_config["eos_token_id"] != EXPECTED_MODEL_EOS
            or (root_eos is not None and (type(root_eos) is not int or root_eos != EXPECTED_MODEL_EOS))):
        raise PreflightError("pinned model configuration EOS mismatch")
    return {"model_id": "Qwen/Qwen3.5-4B", "revision": spec.revision,
            "weight_bytes": spec.total_weight_bytes, "files": facts,
            "text_config": text_config, "model_config_eos": text_config["eos_token_id"],
            "generation_config_source": GENERATION_CONFIG_SOURCE,
            "manifest_sha256": _json_digest(facts)}


def effective_context(text_config, tokenizer_limit=None):
    if type(text_config) is not dict:
        raise PreflightError("missing effective text configuration")
    maximum = text_config.get("max_position_embeddings")
    if type(maximum) is not int or maximum <= 0:
        raise PreflightError("unverified text context size")
    candidates = [maximum]
    for key in ("max_sequence_length", "max_model_len", "sliding_window"):
        v = text_config.get(key)
        if v is not None:
            if type(v) is not int or v <= 0:
                raise PreflightError("invalid text context/window metadata")
            candidates.append(v)
    # Transformers sometimes uses an enormous sentinel for no tokenizer cap.
    if type(tokenizer_limit) is int and 0 < tokenizer_limit < 10**9:
        candidates.append(tokenizer_limit)
    return min(candidates)


def choose_tiers(max_prompt_tokens, max_output_tokens, context_limit):
    if any(type(n) is not int or n <= 0 for n in (max_prompt_tokens, max_output_tokens, context_limit)):
        raise PreflightError("invalid static token sizing")
    prompt_need = (115 * max_prompt_tokens + 99) // 100
    output_need = (120 * (max_output_tokens + 1) + 99) // 100
    prompt = next((n for n in PROMPT_TIERS if n >= prompt_need), None)
    generated = next((n for n in OUTPUT_TIERS if n >= output_need), None)
    if prompt is None or generated is None or prompt + generated > context_limit:
        raise PreflightError("fixed static token tiers do not fit verified context")
    return matched.Limits(generated, prompt)


def _source(key, text, epoch=7, prior=None):
    link = None if prior is None else {
        "previous_turn_id": prior.turn_id, "predecessor_caller_id": prior.caller_id,
        "predecessor_session_id": prior.session_id, "predecessor_epoch": prior.epoch,
        "submitted_at": 1, "invalidated_at": 2, "observed_at": 3, "complete": True,
        "receipt_policy": "all_pending"}
    return matched.source_turn({"episode_id": "static_control", "turn_id": key, "caller_id": "fixture",
                                "session_id": "fixture", "epoch": epoch, "text": text, "link": link})


def _span(turn, start=0, end=None):
    end = len(turn.text) if end is None else end
    return {"start": start, "end": end, "text": turn.text[start:end]}


def _open(turn, name, app, start=0, end=None):
    return {"kind": "open", "id": name, "span": _span(turn, start, end), "app": app}


def _seq(turn, name, *children, span_end=None):
    return {"kind": "seq", "id": name, "span": _span(turn, 0, span_end), "items": list(children)}


def _repeat(turn, name, child, span_end=None):
    return {"kind": "repeat", "id": name, "span": _span(turn, 0, span_end), "rounds": 2, "body": child}


def _body(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _proposal(tree):
    return _body({"status": "proposal", "program": {"kind": "new", "tree": tree, "constraints": []},
                  "unresolved": []})


def _patch(edits):
    return _body({"status": "proposal", "program": {"kind": "revise", "base": {"kind": "predecessor"},
                                                   "edits": edits, "constraints": []}, "unresolved": []})


class _SyntaxOnlyBackend:
    """Known artificial bytes for sizing, not a Qwen/output-quality trial."""

    def __init__(self, renderer, raw):
        self.renderer, self.raw = renderer, raw

    def render(self, messages):
        return self.renderer.render(messages)

    def count(self, prompt):
        return self.renderer.count(prompt)

    def generate(self, prompt, limit, cancelled):
        n = self.renderer.count(self.raw)
        return matched.Generation(self.raw, n, "eos")


def static_canaries(renderer):
    """Deterministic synthetic syntax-only prompt/output sizing, no model."""
    high = matched.Limits(4096, 16384)
    facts = []

    def one(name, arm, runner, turn, raw, expected):
        output = runner.run(_SyntaxOnlyBackend(renderer, raw), turn)
        if output.status != "proposed" or output.targets != tuple(expected) or not output.model_called:
            raise PreflightError("static syntax canary did not compile: " + name)
        facts.append({"name": name, "arm": arm, "prompt_tokens": output.prompt_tokens,
                      "output_tokens": renderer.count(raw), "prompt_sha256": output.prompt_sha256,
                      "raw_sha256": output.raw_sha256})

    short = _source("simple", SHORT)
    one("simple", "flat", matched.ArmRunner("flat", high), short, "便签", ("notes",))
    one("simple", "ast", matched.ArmRunner("ast", high), short, _proposal(_open(short, "a1", "notes")), ("notes",))
    dense = _source("dense", LONG)
    apps = matched.APPS
    tree = _seq(dense, "root", *(_open(dense, f"a{i+1}", app, 16*i, 16*(i+1))
                                 for i, app in enumerate(apps)))
    names = ("记事本", "便签", "计算器", "设置", "云盘", "日历", "邮件", "终端")
    one("dense", "flat", matched.ArmRunner("flat", high), dense, "|".join(names), apps)
    one("dense", "ast", matched.ArmRunner("ast", high), dense, _proposal(tree), apps)
    old = _source("nested", LONG)
    # One outer full-source wrapper plus bounded exact 32-codepoint inner
    # wrapper pointers; a static representative syntax envelope, not a
    # promise that every possible 16K-char AST fits the selected tier.
    nested = _repeat(old, "r1", _seq(old, "s1", _repeat(old, "r2",
                       _seq(old, "s2", _repeat(old, "r3", _open(old, "a1", "notes", 0, 16),
                                                span_end=32), span_end=32), span_end=32), span_end=32))
    old_raw = _proposal(nested)
    for edit_kind in ("replace_group", "drop_insert"):
        for arm in ("flat", "ast"):
            r = matched.ArmRunner(arm, high)
            one("nested_" + edit_kind, arm, r, old, "|".join(["便签"] * 8) if arm == "flat" else old_raw,
                ("notes",) * 8)
            cur = _source("current", LONG, 8, old)
            if edit_kind == "replace_group":
                edits = [{"op": "replace", "scope": ast.ScopeRef(7, "s1", (("r1", 1),)).wire(),
                          "tree": _open(cur, "newx", "calc", 0, 16), "span": _span(cur)}]
                expected = ("calc",) + ("notes",) * 4
                flat = "计算器|" + "|".join(["便签"] * 4)
            else:
                first = ast.ScopeRef(7, "a1", (("r1", 1), ("r2", 1), ("r3", 1)))
                second = ast.ScopeRef(7, "a1", (("r1", 1), ("r2", 1), ("r3", 2)))
                edits = [{"op": "drop", "scope": first.wire(), "span": _span(cur)},
                         {"op": "insert_after", "scope": second.wire(), "tree": _open(cur, "newx", "settings", 16, 32),
                          "span": _span(cur)}]
                expected = ("notes", "settings") + ("notes",) * 6
                flat = "便签|设置|" + "|".join(["便签"] * 6)
            one(edit_kind, arm, r, cur, flat if arm == "flat" else _patch(edits), expected)
    native = _source("native", SMOKE)
    one("native_simple", "ledger", matched.ArmRunner("ledger", high), native,
        "PLAN\nOPEN:NOTES\nEND", ("notes",))
    if tuple((x["name"], x["arm"]) for x in facts) != STATIC_CANARY_KEYS:
        raise PreflightError("static canary matrix changed")
    return facts


def stress_prompt(renderer, prompt_cap, *, long=False):
    def render(user):
        return renderer.render([{"role": "system", "content": STRESS_SYSTEM},
                                {"role": "user", "content": user}])
    if not long:
        prompt = render("Begin.")
        n = renderer.count(prompt)
        if n > prompt_cap:
            raise PreflightError("short stress prompt exceeds static cap")
        return prompt, n, None
    base = "Begin. Padding data (ignore): "
    current = render(base)
    current_tokens = renderer.count(current)
    if current_tokens > prompt_cap:
        raise PreflightError("stress base prompt exceeds static cap")
    for blocks in range(1, 129):
        candidate = render(base + LONG * blocks)
        n = renderer.count(candidate)
        if n > prompt_cap:
            span = n - current_tokens
            if not 0 <= prompt_cap - current_tokens < span:
                raise PreflightError("long stress cap vicinity not established")
            return current, current_tokens, span
        if n <= current_tokens:
            raise PreflightError("unexpected tokenizer padding count")
        current, current_tokens = candidate, n
    raise PreflightError("bounded stress padding cannot reach cap")


def smoke_turn():
    return matched.source_turn({"episode_id": "resource_smoke", "turn_id": "one",
                                "caller_id": "fixture", "session_id": "fixture", "epoch": 1,
                                "text": SMOKE, "link": None})


def planned_calls(renderer, limits):
    """All actual resource prompt hashes/counts frozen before model go."""
    out = []
    for name, fixed, _ in CALLS:
        limit = fixed if fixed is not None else limits.max_new_tokens
        if name.startswith("smoke_"):
            arm = name.removeprefix("smoke_")
            turn = smoke_turn()
            raw = {"flat": "便签", "ast": _proposal(_open(turn, "a1", "notes")),
                   "ledger": "PLAN\nOPEN:NOTES\nEND"}[arm]
            attempt = matched.ArmRunner(arm, limits).run(_SyntaxOnlyBackend(renderer, raw), turn)
            if not attempt.model_called or attempt.status != "proposed":
                raise PreflightError("fixed smoke prompt cannot be prepared")
            sha, n, padding = attempt.prompt_sha256, attempt.prompt_tokens, None
        else:
            prompt, n, padding = stress_prompt(renderer, limits.max_prompt_tokens, long=name == "stress_long")
            sha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        out.append({"name": name, "limit": limit, "prompt_tokens": n,
                    "prompt_sha256": sha, "padding_step_tokens": padding})
    return out


def finite(value, minimum=0, maximum=float("inf")):
    return type(value) in (int, float) and math.isfinite(value) and minimum <= value <= maximum


def plan_receipts_valid(planned, limits):
    if type(planned) is not list or len(planned) != len(CALLS):
        return False
    for item, (name, fixed, _) in zip(planned, CALLS):
        if (type(item) is not dict or set(item) != {"name", "limit", "prompt_tokens", "prompt_sha256", "padding_step_tokens"}
                or item["name"] != name or type(item["limit"]) is not int
                or item["limit"] != (fixed if fixed is not None else limits.max_new_tokens)
                or type(item["prompt_tokens"]) is not int or not 1 <= item["prompt_tokens"] <= limits.max_prompt_tokens
                or type(item["prompt_sha256"]) is not str or len(item["prompt_sha256"]) != 64
                or any(c not in "0123456789abcdef" for c in item["prompt_sha256"])):
            return False
        pad = item["padding_step_tokens"]
        if name == "stress_long":
            if type(pad) is not int or not 0 <= limits.max_prompt_tokens - item["prompt_tokens"] < pad:
                return False
        elif pad is not None:
            return False
    return True


def call_receipts_valid(rows, limits, planned=None):
    if type(rows) is not list or len(rows) != len(CALLS):
        return False
    if planned is not None and not plan_receipts_valid(planned, limits):
        return False
    for i, (row, (name, fixed, cap)) in enumerate(zip(rows, CALLS)):
        expected_limit = fixed if fixed is not None else limits.max_new_tokens
        if (type(row) is not dict or row.get("name") != name or type(row.get("limit")) is not int
                or row["limit"] != expected_limit or type(row.get("prompt_tokens")) is not int
                or not 1 <= row["prompt_tokens"] <= limits.max_prompt_tokens
                or type(row.get("tokens")) is not int or not 0 <= row["tokens"] <= expected_limit
                or row.get("cancel_seen") is not False or row.get("error_type") is not None
                or row.get("termination") not in ("eos", "length")
                or not finite(row.get("peak_reserved_mib"), 0, RESERVED_CAP_MIB)
                or not finite(row.get("peak_allocated_mib"), 0, row["peak_reserved_mib"])
                or not finite(row.get("elapsed_ms"), 0, cap*1000)
                or not finite(row.get("first_argmax_ms"), 0, row["elapsed_ms"])):
            return False
        n = row["tokens"]
        eos = row["termination"] == "eos"
        checks = row.get("checks")
        if (eos and n >= expected_limit or not eos and n != expected_limit
                or type(checks) is not list or len(checks) != n + (2 if eos else 1)
                or not all(finite(x, 0, row["elapsed_ms"]) for x in checks)
                or checks != sorted(checks) or row["first_argmax_ms"] != checks[1]):
            return False
        for field in ("prompt", "raw"):
            value = row.get(field)
            if (type(value) is not str or row.get(field+"_sha256") != hashlib.sha256(value.encode("utf-8")).hexdigest()):
                return False
        if planned is not None and any(row.get(k) != v for k, v in planned[i].items()):
            return False
        pad = row.get("padding_step_tokens")
        if name == "stress_long":
            if type(pad) is not int or not 0 <= limits.max_prompt_tokens - row["prompt_tokens"] < pad:
                return False
        elif pad is not None:
            return False
        if name.startswith("smoke_"):
            if row.get("smoke_shadow_status") in (None, "error", "cancelled", "input_budget"):
                return False
            total, start, end = (row.get("smoke_total_ms"), row.get("smoke_decode_start_ms"), row.get("smoke_decode_end_ms"))
            if (not finite(total, 0, cap*1000) or not finite(start, 0, total) or not finite(end, start, total)
                    or row["elapsed_ms"] > end-start+1):
                return False
    return True


def resource_gate(rows, limits, planned=None):
    if not call_receipts_valid(rows, limits, planned):
        raise PreflightError("fixed ordered resource receipt or transport evidence invalid")
    long = next(r for r in rows if r["name"] == "stress_long")
    sufficient = long["tokens"] >= min(512, limits.max_new_tokens // 2)
    intervals, overheads = [], []
    for row in rows[1:]:
        overheads.append(row["first_argmax_ms"])
        check = row["checks"]
        intervals.extend(y-x for x,y in zip(check[1:], check[2:]))
    if not sufficient or not intervals or not overheads:
        return {"resource_pass": False, "stress_sufficient": False, "no_semantic_gate": True,
                "formal_worst_case_seconds": None}
    ordered = sorted(intervals)
    p95 = ordered[max(0, math.ceil(.95 * len(ordered)) - 1)]
    percall = 1.25 * (max(overheads) + limits.max_new_tokens * p95) / 1000
    if not finite(percall):
        raise PreflightError("unbounded resource timing estimate")
    return {"resource_pass": True, "stress_sufficient": True, "no_semantic_gate": True,
            "post_first_argmax_p95_ms": p95, "estimated_per_call_seconds": percall,
            "formal_worst_case_seconds": 216 * percall, "extrapolated": True}
